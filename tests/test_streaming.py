"""Budget, graph replay and timing guards for Mimic Track. No camera or CUDA inference."""

import io

import pytest

from src.paths import modules

modules()

import tensorrt as trt

from src import streaming
from src.runtime import next_deadline
from src.streaming import (
    MIB,
    CompactGMR,
    StreamedGMR,
    _PlanReader,
    configure_budget,
    free_vram_mib,
    resident_levels,
)


class FakeEngine:
    streamable_weights_size = 894 * MIB
    weight_streaming_budget_v2 = None


@pytest.mark.parametrize("backend,mib", [(StreamedGMR, 480), (CompactGMR, 256)])
def test_weight_budget_in_bytes(monkeypatch, backend, mib):
    monkeypatch.setattr(streaming, "free_vram_mib", lambda: None)
    engine = FakeEngine()
    assert backend.levels() == (mib,)
    configure_budget(engine, *backend.levels())
    assert engine.weight_streaming_budget_v2 == mib * MIB


def test_residency_follows_free_memory_but_compact_never_grows(monkeypatch):
    for free, levels in [
        (None, (480,)),
        (0, (480,)),
        (3071, (480,)),
        (3072, (650, 480)),
        (4095, (650, 480)),
        (4096, (800, 650, 480)),
        (24000, (800, 650, 480)),
    ]:
        assert resident_levels(free) == levels
        monkeypatch.setattr(streaming, "free_vram_mib", lambda value=free: value)
        assert StreamedGMR.levels() == levels
        assert CompactGMR.levels() == (256,)


def test_unknown_free_memory_keeps_the_base_budget(monkeypatch):
    def missing(name):
        raise FileNotFoundError(name)

    monkeypatch.setattr(streaming.ct, "WinDLL", missing)
    assert free_vram_mib() is None


@pytest.mark.parametrize(
    "size,rejected,expected",
    [(894, (), 800), (894, (800,), 650), (894, (800, 650), 480), (700, (), 650), (500, (), 480)],
)
def test_engine_falls_back_to_a_smaller_budget(monkeypatch, tmp_path, size, rejected, expected):
    from types import SimpleNamespace

    class Engine:
        streamable_weights_size = size * MIB
        weight_streaming_budget_v2 = 0
        num_io_tensors = 0

        def create_execution_context(self):
            failed = self.weight_streaming_budget_v2 in [m * MIB for m in rejected]
            return None if failed else object()

    engine = Engine()
    monkeypatch.setattr(
        streaming.trt,
        "Runtime",
        lambda logger: SimpleNamespace(deserialize_cuda_engine=lambda reader: engine),
    )
    monkeypatch.setattr(streaming.cuda, "Stream", object)
    plan = tmp_path / "plan"
    plan.write_bytes(b"")
    result = streaming._BudgetedEngine(plan, (800, 650, 480))
    assert result.resident_mib == expected
    assert engine.weight_streaming_budget_v2 == expected * MIB


@pytest.mark.parametrize("amount", [0, -1, 894, 900])
def test_invalid_budget_never_disables_streaming(amount):
    engine = FakeEngine()
    with pytest.raises(RuntimeError):
        configure_budget(engine, amount)
    assert engine.weight_streaming_budget_v2 is None


def test_incompatible_plan_never_falls_back_to_full_allocation():
    engine = FakeEngine()
    engine.streamable_weights_size = 0
    with pytest.raises(RuntimeError):
        configure_budget(engine, 480)
    assert engine.weight_streaming_budget_v2 is None


def test_small_reads_and_seek():
    stream = io.BytesIO(b"abcdefgh")
    reader = _PlanReader(stream)
    assert reader.read(3, None) == b"abc"
    assert reader.seek(1, trt.SeekPosition.CUR)
    assert reader.read(1, None) == b"e"
    assert reader.seek(-2, trt.SeekPosition.END)
    assert reader.read(1024, None) == b"gh"
    assert reader.seek(0, trt.SeekPosition.SET)
    assert reader.read(2, None) == b"ab"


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
    "case", ["ok", "unsupported", "alignment", "rejected", "capture_error", "gmr"]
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
    if case == "gmr":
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
        if case == "gmr":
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
