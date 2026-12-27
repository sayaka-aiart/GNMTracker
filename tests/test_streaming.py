"""Landmark graph replay and tracking deadlines."""

import pytest

from src.paths import modules

modules()

import tensorrt as trt

from src import streaming
from src.runtime import next_deadline


@pytest.mark.parametrize("fps", [20, 30, 60])
def test_small_overruns_do_not_accumulate_or_trigger_unbounded_catch_up(fps):
    period = 1 / fps
    due = next_deadline(0, 10.0, period)
    for i in range(1, 200):
        due = next_deadline(due, 10 + i * period + 0.002, period)
        assert due == pytest.approx(10 + (i + 1) * period)
    late = due + period * 0.9
    assert next_deadline(due, late, period) >= late + period / 2
    assert next_deadline(due, late + 1, period) == pytest.approx(late + 1 + period)


@pytest.mark.parametrize("fail", ["", "allocation", "execute", "instantiate", "event"])
def test_static_replay_or_regular_engine_preserves_fresh_io(monkeypatch, fail):
    import ctypes as ct
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np

    from src import streaming

    allocated = {}

    def allocate(out, nbytes):
        if fail == "allocation" and allocated:
            return 1
        buf = ct.create_string_buffer(nbytes.value)
        out._obj.value = ct.addressof(buf)
        allocated[ct.addressof(buf)] = buf
        return 0

    def finish(stream, graph):
        graph._obj.value = 32
        return 0

    def instantiate(out, graph, flags):
        if fail == "instantiate":
            return 1
        out._obj.value = 45
        return 0

    def launch(handle, stream):
        source = engine.device["x"].copy_from.call_args.args[0]
        host = engine.device["y"].copy_to.call_args.args[0]
        host[:] = source * 2
        return 0

    def create_event(out, flags):
        assert flags == 3
        if fail == "event":
            return 1
        out._obj.value = 87
        return 0

    gpu = Mock()
    gpu.cudaMallocHost.side_effect = allocate
    gpu.cudaFreeHost.side_effect = lambda p: allocated.pop(p.value)
    gpu.cudaStreamBeginCapture.return_value = 0
    gpu.cudaStreamEndCapture.side_effect = finish
    gpu.cudaGraphInstantiate.side_effect = instantiate
    gpu.cudaGraphLaunch.side_effect = launch
    gpu.cudaEventCreateWithFlags.side_effect = create_event
    gpu.cudaEventRecord.return_value = 0
    gpu.cudaEventSynchronize.return_value = 0
    monkeypatch.setattr(streaming.cuda, "wrapper", lambda: SimpleNamespace(handle=gpu))
    engine = Mock(side_effect=lambda x: {"y": x["x"] * 2})
    engine.stream.ptr = 12
    engine.context.execute_async_v3.return_value = fail != "execute"
    engine.device = {"x": Mock(), "y": Mock()}
    engine.inputs = {"x": SimpleNamespace(shape=(2,), dtype=np.float32)}
    engine.outputs = {"y": engine.inputs["x"]}
    model = streaming.ReplayBackend({"test": engine})
    original = np.arange(8, dtype=np.float32)
    try:
        results = [model({"x": original[i : i + 4 : 2]}, signature="test")["y"] for i in range(3)]
        assert np.array_equal(results, [[0, 4], [2, 6], [4, 8]])
        replay = fail in ("", "event")
        assert engine.call_count == (1 if replay else 3)
        assert gpu.cudaGraphLaunch.call_count == (2 if replay else 0)
        assert (
            gpu.cudaEventRecord.call_count
            == gpu.cudaEventSynchronize.call_count
            == (0 if fail else 2)
        )
        assert engine.stream.synchronize.call_count == (2 if fail == "event" else 0)
        assert gpu.cudaStreamEndCapture.call_count == (0 if fail == "allocation" else 1)
        assert len(allocated) == (2 if replay else 0)
        if replay:
            with pytest.raises(ValueError):
                model({"x": original}, signature="test")
        if not fail:
            gpu.cudaEventSynchronize.return_value = 1
            with pytest.raises(RuntimeError, match="completion"):
                model({"x": original[:2]}, signature="test")
            engine.stream.synchronize.assert_called_once()
    finally:
        model.close()
        model.close()
    assert not allocated
    assert gpu.cudaGraphExecDestroy.call_count == int(replay)
    assert gpu.cudaEventDestroy.call_count == int(not fail)
    engine.stream.free.assert_called_once()
    for buf in engine.device.values():
        buf.free.assert_called_once()


@pytest.mark.parametrize(
    "case", ["ok", "unsupported", "alignment", "rejected", "capture_error", "multiple_inputs"]
)
def test_landmark_mapping_keeps_fallback_valid(case):
    import ctypes as ct
    from types import SimpleNamespace
    from unittest.mock import Mock, call

    import numpy as np

    from src.streaming import _GraphExecution

    gpu, engine = Mock(), Mock()
    engine.stream.ptr = 1
    engine.inputs = {"image": SimpleNamespace(dtype=np.uint8, shape=(1, 448, 448, 3))}
    if case == "multiple_inputs":
        engine.inputs["camera_to_image"] = SimpleNamespace(dtype=np.float32, shape=(1, 3, 3))
    engine.outputs = {"out": SimpleNamespace(dtype=np.float32, shape=(1, 729, 2))}
    engine.device = {k: Mock(ptr=0x1000) for k in (*engine.inputs, *engine.outputs)}
    allocated = {}

    def allocate(out, nbytes):
        buf = ct.create_string_buffer(nbytes.value)
        allocated[ct.addressof(buf)] = buf
        out._obj.value = ct.addressof(buf)
        return 0

    def lookup(out, host, flags):
        assert host.value in allocated and flags == 0
        out._obj.value = 0x4100 + int(case == "alignment")
        return int(case == "unsupported")

    def end(stream, graph):
        graph._obj.value = 23
        return 0

    def instantiate(out, graph, flags):
        out._obj.value = 45
        return 0

    gpu.cudaMallocHost.side_effect = allocate
    gpu.cudaFreeHost.side_effect = lambda p: allocated.pop(p.value)
    gpu.cudaHostGetDevicePointer.side_effect = lookup
    gpu.cudaStreamBeginCapture.return_value = int(case == "capture_error")
    gpu.cudaStreamEndCapture.side_effect = end
    gpu.cudaGraphInstantiate.side_effect = instantiate
    gpu.cudaEventCreateWithFlags.return_value = 1
    engine.context.set_tensor_address.side_effect = lambda name, ptr: (
        case != "rejected" or ptr == 0x1000
    )
    runner = _GraphExecution(engine, gpu)
    try:
        if case == "capture_error":
            with pytest.raises(RuntimeError, match="capture"):
                runner.capture()
        else:
            runner.capture()
            assert runner.mapped_image == (case == "ok")
            assert engine.device["image"].copy_from.call_count == int(case != "ok")
            engine.device["out"].copy_to.assert_called_once()
        if case == "multiple_inputs":
            gpu.cudaHostGetDevicePointer.assert_not_called()
    finally:
        runner.close()
        runner.close()
    if case in ("ok", "capture_error"):
        assert engine.context.set_tensor_address.call_args_list == [
            call("image", 0x4100),
            call("image", 0x1000),
        ]
    assert not allocated
