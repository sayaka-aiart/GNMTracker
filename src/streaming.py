"""TensorRT weight streaming for the large GMR stage, using GNM Live's I/O.
Adapted from gnm_live/trt_backend.py (Apache-2.0).
Changes: weight streaming, input buffers, memory allocation, CUDA graph capture and
a residency budget chosen from the free GPU memory.
"""

from __future__ import annotations

import ctypes as ct
import logging
from pathlib import Path

import numpy as np
import tensorrt as trt
from gnm.prediction.predictors.backends import base
from gnm_live import trt_backend
from polygraphy import cuda
from polygraphy.exception import PolygraphyException

MIB = 1024**2
GMR_SIGNATURE = "inference_with_camera_to_image"
RESIDENT_MIB = 480
# (free GPU memory, weights kept resident). Transferring the remaining weights
# dominates each 3D pass. Leave about 3 GiB for VTube Studio, games and OBS.
ROOMY = ((4096, 800), (3072, 650))


class _PlanReader(trt.IStreamReaderV2):
    """Read plan chunks directly from disk without an extra ~900 MiB Python copy."""

    def __init__(self, file):
        trt.IStreamReaderV2.__init__(self)
        self.file = file

    def read(self, num_bytes, stream):
        return self.file.read(min(num_bytes, 16 * MIB))

    def seek(self, offset, where):
        self.file.seek(offset, int(where))
        return True


def free_vram_mib():
    """Free memory on the CUDA device across all processes, or None if unknown.

    On Windows cudaMemGetInfo ignores the memory other applications occupy.
    NVML ships with the driver and reports the same usage as nvidia-smi.
    """
    try:
        nvml = ct.WinDLL("nvml.dll")
        runtime = cuda.wrapper().handle
        device, bus = ct.c_int(), ct.create_string_buffer(32)
        if runtime.cudaGetDevice(ct.byref(device)) or runtime.cudaDeviceGetPCIBusId(
            bus, ct.c_int(len(bus)), device
        ):
            return None
        if nvml.nvmlInit_v2():
            return None
        try:
            handle, memory = ct.c_void_p(), (ct.c_ulonglong * 3)()  # total, free, used
            if nvml.nvmlDeviceGetHandleByPciBusId_v2(
                bus, ct.byref(handle)
            ) or nvml.nvmlDeviceGetMemoryInfo(handle, memory):
                return None
            return memory[1] // MIB
        finally:
            nvml.nvmlShutdown()
    except (AttributeError, OSError, PolygraphyException):
        return None


def resident_levels(free):
    """Budgets to try in order. The base budget always remains as the fallback."""
    extra = [mib for need, mib in ROOMY if free is not None and free >= need]
    return (*extra, RESIDENT_MIB)


def configure_budget(engine, mib):
    """This budget covers only streamable weights, not CUDA, scratch or GLR."""
    streamable = engine.streamable_weights_size
    if not 0 < mib * MIB < streamable:
        raise RuntimeError("省メモリ用の3Dモデルが一致しません。速度優先のEdgeを選択してください。")
    engine.weight_streaming_budget_v2 = mib * MIB
    if engine.weight_streaming_budget_v2 > mib * MIB:
        raise RuntimeError("GPUメモリ上限を設定できません。")


class _BudgetedEngine(trt_backend._Engine):
    # Allocate context and device buffers only AFTER configuring residency.
    # Setting a budget on an already-initialized standard _Engine is too late.
    def __init__(self, path, levels):
        runtime = trt.Runtime(trt_backend._LOGGER)
        with path.open("rb") as file:
            self.engine = runtime.deserialize_cuda_engine(_PlanReader(file))
        if self.engine is None:
            raise RuntimeError("省メモリ用の3Dモデルを読み込めません。")
        self.context = None
        for mib in levels:
            # Another GPU can produce an engine with fewer streamable weights.
            if mib != levels[-1] and mib * MIB >= self.engine.streamable_weights_size:
                continue
            configure_budget(self.engine, mib)
            self.context = self.engine.create_execution_context()
            if self.context is not None:
                self.resident_mib = mib
                break
        if self.context is None:
            raise RuntimeError(
                "省メモリ用の3D推論を開始できません。メインメモリとGPUの空きを確認してください。"
            )
        self.stream = cuda.Stream()
        self.inputs, self.outputs, self.device, self.host_out = {}, {}, {}, {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            if any(d < 0 for d in shape):
                raise ValueError(f"Static GMR shape required for {name}")
            self.device[name] = cuda.DeviceArray(shape=shape, dtype=dtype)
            if not self.context.set_tensor_address(name, self.device[name].ptr):
                raise RuntimeError(f"TensorRT buffer allocation failed for {name}")
            spec = base.ArraySpec(shape=shape, dtype=dtype)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs[name] = spec
            else:
                self.outputs[name] = spec
                self.host_out[name] = np.empty(shape, dtype=dtype)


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
        # The Edge input is read once. A normal H2D copy can wait behind an
        # entire GMR weight transfer, even on an independent CUDA stream.
        # Let GLR read its small, fixed, pinned input directly instead. Never
        # map GMR or the recurrent, repeatedly accessed working tensors.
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
        # Avoid spinning an entire CPU core while streaming the GMR weights.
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
        camera = inputs.get("camera_to_image")
        if camera is not None:
            # The camera model is inverted by GMR even for a blank frame.
            camera[...] = ((252, 0, 126), (0, 252, 126), (0, 0, 1))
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


class StreamedGMR(ReplayBackend):
    @staticmethod
    def levels():
        return resident_levels(free_vram_mib())

    @classmethod
    def from_path(cls, path, *, options=None):
        file = Path(path) / (GMR_SIGNATURE + ".engine")
        if not file.is_file():
            raise FileNotFoundError(
                "省メモリ用の3Dモデルが見つかりません。速度優先のEdgeを選択してください。"
            )
        return cls({GMR_SIGNATURE: _BudgetedEngine(file, cls.levels())})


class CompactGMR(StreamedGMR):
    @staticmethod
    def levels():
        return (256,)
