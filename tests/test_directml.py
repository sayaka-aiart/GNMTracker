"""DirectML can run Hybrid without TensorRT, with an explicit GPU provider."""

import sys
from unittest.mock import Mock, patch

import numpy as np
import pytest

from src import directml


def engine(monkeypatch, tmp_path):
    model = directml.assets.EDGE_PATH
    ort = Mock()
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    ort.get_available_providers.return_value = [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    session = ort.InferenceSession.return_value
    session.get_providers.return_value = [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    session.run.return_value = [np.zeros((1, 729, dim), np.float32) for dim in (2, 1)]
    return model, ort, session


def test_directml_session_and_static_contract(monkeypatch, tmp_path):
    model, ort, session = engine(monkeypatch, tmp_path)
    monkeypatch.setenv("GNM_TRACKER_DML_DEVICE", "1")
    backend = directml.DirectMLBackend.from_path(tmp_path)
    opts = ort.SessionOptions.return_value
    assert opts.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    assert not opts.enable_mem_pattern and opts.intra_op_num_threads == 1
    ort.InferenceSession.assert_called_once_with(
        model.read_bytes(),
        sess_options=opts,
        enable_fallback=0,
        providers=[("DmlExecutionProvider", {"device_id": "1"})],
    )
    session.disable_fallback.assert_called_once()
    backend.prime("serving_default")
    names, feed = session.run.call_args.args
    assert names == ["landmarks_pixel", "landmarks_variances"]
    assert session.run.call_count == 4 and not feed["image"].any()
    assert feed["image"].dtype == np.uint8 and feed["image"].shape == (1, 448, 448, 3)
    session.run.return_value[0] = np.zeros((1, 478, 2), np.float32)
    with pytest.raises(ValueError, match="landmarks_pixel"):
        backend.prime("serving_default")
    backend.close()
    assert backend.session is None


def test_missing_device_or_cpu_fallback_is_not_silent(monkeypatch, tmp_path):
    _, ort, session = engine(monkeypatch, tmp_path)
    monkeypatch.setenv("GNM_TRACKER_DML_DEVICE", "-1")
    with pytest.raises(ValueError, match="adapter"):
        directml.DirectMLBackend.from_path(tmp_path)
    monkeypatch.delenv("GNM_TRACKER_DML_DEVICE")
    session.get_providers.return_value = ["CPUExecutionProvider"]
    with pytest.raises(RuntimeError, match="adapter"):
        directml.DirectMLBackend.from_path(tmp_path)
    ort.get_available_providers.return_value = ["CPUExecutionProvider"]
    with pytest.raises(RuntimeError, match="onnxruntime-directml"):
        directml.DirectMLBackend.from_path(tmp_path)


def test_missing_model_does_not_attempt_to_load_an_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(directml.assets, "EDGE_PATH", tmp_path / "edge-fp16.onnx")
    with pytest.raises(FileNotFoundError, match="edge-fp16.onnx"):
        directml.DirectMLBackend.from_path(tmp_path)

def test_auto_and_original_initialization_error(monkeypatch, tmp_path):
    monkeypatch.delenv("GNM_TRACKER_DML_DEVICE", raising=False)
    _, ort, _ = engine(monkeypatch, tmp_path)
    ort.InferenceSession.side_effect = RuntimeError("DXGI failure")
    with pytest.raises(RuntimeError, match="DXGI failure"):
        directml.DirectMLBackend.from_path(tmp_path)
    assert ort.InferenceSession.call_count == 1
    kwargs = ort.InferenceSession.call_args.kwargs
    assert kwargs["enable_fallback"] == 0
    assert kwargs["providers"] == [("DmlExecutionProvider", {
        "device_filter": "gpu", "performance_preference": "high_performance"
    })]


def test_corrupted_graph_fails_before_ort(monkeypatch, tmp_path):
    _, ort, _ = engine(monkeypatch, tmp_path)
    path = tmp_path / "edge-fp16.onnx"
    path.write_bytes(b"corrupt")
    monkeypatch.setattr(directml.assets, "EDGE_PATH", path)
    with pytest.raises(ValueError, match="checksum"):
        directml.DirectMLBackend.from_path(tmp_path)
    ort.InferenceSession.assert_not_called()


def test_localized_dxgi_init_failure_preserves_hresult(monkeypatch, tmp_path):
    _, ort, _ = engine(monkeypatch, tmp_path)
    ort.InferenceSession.side_effect = UnicodeDecodeError(
        "utf-8", b"DXGI 887A0002 \x83", 14, 15, "invalid start byte"
    )
    with pytest.raises(RuntimeError, match="DXGI 887A0002"):
        directml.DirectMLBackend.from_path(tmp_path)
    assert ort.InferenceSession.call_count == 1


def test_setup_checks_midpoint_without_a_live_gpu():
    from tools.check_direct import check_midpoint

    check_midpoint()
