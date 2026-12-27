"""CUDA graph capture and replay for the landmark network.
Adapted from gnm_live/trt_backend.py (Apache-2.0).
"""

import ctypes as ct
import logging

import numpy as np
from gnm_live import trt_backend
from polygraphy import cuda
from polygraphy.exception import PolygraphyException


class _GraphExecution:
    """Capture input copies, one fixed TensorRT inference and output copies."""

    def __init__(self, engine, runtime):
        self.engine = engine
        self.runtime = runtime
        self.stream = ct.c_void_p(engine.stream.ptr)
        self.handle = ct.c_void_p()
        self.done = ct.c_void_p()
        self.mapped_image = False
        self.pinned = []
        self.inputs, self.outputs = {}, {}

    def _allocate(self, specs):
        # Page-locked CPU buffers give the graph stable host addresses and
        # allow these transfers to overlap work in the other model's stream.
        arrays = {}
        for name, spec in specs.items():
            size = int(np.prod(spec.shape)) * np.dtype(spec.dtype).itemsize
            ptr = ct.c_void_p()
            if self.runtime.cudaMallocHost(ct.byref(ptr), ct.c_size_t(size)):
                raise MemoryError("No pinned memory for TensorRT")
            self.pinned.append(ptr)
            storage = (ct.c_ubyte * size).from_address(ptr.value)
            arrays[name] = np.frombuffer(storage, dtype=spec.dtype).reshape(spec.shape)
        return arrays

    def _bind_landmark_input(self):
        # Only map the small, read-once Edge input. Keep working tensors on the GPU.
        image = self.inputs.get("image")
        if (
            len(self.inputs) != 1
            or image is None
            or image.shape != (1, 448, 448, 3)
            or image.dtype != np.uint8
        ):
            return
        address = ct.c_void_p()
        lookup = getattr(self.runtime, "cudaHostGetDevicePointer", None)
        if lookup is None or lookup(ct.byref(address), ct.c_void_p(image.ctypes.data), 0):
            return
        if address.value and address.value % 256 == 0:
            self.mapped_image = self.engine.context.set_tensor_address("image", address.value)

    def capture(self):
        # Warm-up is complete. Keep shapes, context and weight budget immutable.
        engine, runtime = self.engine, self.runtime
        self.inputs = self._allocate(engine.inputs)
        self.outputs = self._allocate(engine.outputs)
        self._bind_landmark_input()
        graph = ct.c_void_p()
        if runtime.cudaStreamBeginCapture(self.stream, 1):  # thread-local
            raise RuntimeError("CUDA stream capture unavailable")
        try:
            try:
                if not self.mapped_image:
                    for name, array in self.inputs.items():
                        engine.device[name].copy_from(array, stream=engine.stream)
                if not engine.context.execute_async_v3(engine.stream.ptr):
                    raise RuntimeError("TensorRT capture failed")
                for name, array in self.outputs.items():
                    engine.device[name].copy_to(array, stream=engine.stream)
            finally:
                status = runtime.cudaStreamEndCapture(self.stream, ct.byref(graph))
            if status or not graph:
                raise RuntimeError("CUDA graph recording failed")
            if runtime.cudaGraphInstantiate(ct.byref(self.handle), graph, ct.c_ulonglong(0)):
                raise RuntimeError("CUDA graph instantiation failed")
        finally:
            if graph:
                runtime.cudaGraphDestroy(graph)
        # Avoid spinning an entire CPU core while waiting for the device.
        # The event is recorded after the graph's device-to-host copies.
        create = getattr(runtime, "cudaEventCreateWithFlags", None)
        if create is not None:
            flags = 0x01 | 0x02  # cudaEventBlockingSync | cudaEventDisableTiming
            if create(ct.byref(self.done), flags):
                self.done = ct.c_void_p()

    def __call__(self, inputs):
        for name, host in self.inputs.items():
            data = np.asarray(inputs[name], dtype=host.dtype)
            if data.shape != host.shape:
                raise ValueError(f"Input {name}: shape {data.shape}, expected {host.shape}")
            np.copyto(host, data)
        if self.runtime.cudaGraphLaunch(self.handle, self.stream):
            raise RuntimeError("CUDA graph launch failed")
        if self.done:
            if self.runtime.cudaEventRecord(
                self.done, self.stream
            ) or self.runtime.cudaEventSynchronize(self.done):
                self.engine.stream.synchronize()
                raise RuntimeError("CUDA graph completion failed")
        else:
            self.engine.stream.synchronize()
        # A later replay can overlap fitting this observation on another thread.
        return {k: a.copy() for k, a in self.outputs.items()}

    def close(self):
        if self.done:
            self.runtime.cudaEventDestroy(self.done)
            self.done = ct.c_void_p()
        if self.handle:
            self.runtime.cudaGraphExecDestroy(self.handle)
            self.handle = ct.c_void_p()
        if self.mapped_image:
            # Capture can fail after binding. Restore the ordinary enqueue
            # path before releasing any host memory or reusing the context.
            self.mapped_image = False
            if not self.engine.context.set_tensor_address("image", self.engine.device["image"].ptr):
                raise RuntimeError("Could not restore TensorRT image buffer")
        self.inputs.clear()
        self.outputs.clear()
        while self.pinned:
            self.runtime.cudaFreeHost(self.pinned.pop())

    def __del__(self):
        self.close()


class ReplayBackend(trt_backend.TensorRTBackend):
    """Replay static engines, retaining the regular path if capture is unsupported."""

    def __init__(self, engines):
        super().__init__(engines)
        self.runners = {}

    def prime(self, signature):
        """Create the runner and launch its first graph before capture starts."""
        if signature in self.runners:
            return
        specs = self._get(signature).inputs
        inputs = {k: np.zeros(spec.shape, dtype=spec.dtype) for k, spec in specs.items()}
        self(inputs, signature=signature)
        if isinstance(self.runners[signature], _GraphExecution):
            self(inputs, signature=signature)

    def __call__(self, inputs, *, signature):
        with self._lock:
            if signature in self.runners:
                return self.runners[signature](inputs)
            engine = self._get(signature)
            outputs = engine(inputs)
            replay = _GraphExecution(engine, cuda.wrapper().handle)
            try:
                replay.capture()
            except (AttributeError, OSError, RuntimeError, MemoryError, PolygraphyException) as exc:
                replay.close()
                logging.warning(
                    "CUDA graph unavailable for %s, using TensorRT enqueue: %s", signature, exc
                )
                self.runners[signature] = engine
            else:
                self.runners[signature] = replay
            return outputs

    def close(self):
        with self._lock:
            for runner in self.runners.values():
                if isinstance(runner, _GraphExecution):
                    runner.close()
            self.runners.clear()
            for engine in self._engines.values():
                engine.context = None
                for buffer in engine.device.values():
                    buffer.free()
                engine.stream.free()
            self._engines.clear()
