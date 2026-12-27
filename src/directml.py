"""ONNX Runtime DirectML for the mixed-precision Edge landmark model."""

import os

import numpy as np

from . import bundled_mapper as assets


class DirectMLBackend:
    """One sequential session per tracker. Only the GLR stage calls it."""

    signature_names = ("serving_default",)
    outputs = ("landmarks_pixel", "landmarks_variances")

    @classmethod
    def from_path(cls, path, *, options=None):
        # GLR still loads landmark ordering from the original metadata.
        # Read the immutable bundle, never a setup/conversion scratch file.
        model = assets.EDGE_PATH.read_bytes()
        assets.verify_edge(model)
        device = os.environ.get("GNM_TRACKER_DML_DEVICE")
        if device is None:
            # ORT's DXCore path ranks hardware GPUs by performance, independently
            # of the primary monitor. device_id would bypass both options.
            config = {"performance_preference": "high_performance", "device_filter": "gpu"}
        elif device.isascii() and device.isdecimal():
            config = {"device_id": device}
        else:
            raise ValueError("GNM_TRACKER_DML_DEVICE must be a non-negative adapter index")
        return cls(model, config)

    def __init__(self, model, config):
        import onnxruntime as ort

        provider = "DmlExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(
                "DirectML requires onnxruntime-directml in the tracking environment"
            )
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = 1
        try:
            session = ort.InferenceSession(
                model,
                sess_options=options,
                providers=[(provider, config)],
                enable_fallback=0,
            )
        except UnicodeDecodeError as exc:
            # Some Windows drivers return a localized ANSI error to pybind11.
            # Keep the native HRESULT and message instead of a UTF-8 codec error.
            encoding = "mbcs" if os.name == "nt" else "utf-8"
            detail = exc.object.decode(encoding, errors="replace").strip()
            raise RuntimeError(f"DirectML adapter {config}: {detail}") from exc
        session.disable_fallback()
        if session.get_providers()[:1] != [provider]:
            raise RuntimeError(f"DirectML adapter {config} is unavailable")
        self.config = config
        self.session = session

    def get_input_spec(self, *, signature):
        from gnm.prediction.predictors.backends.base import ArraySpec

        return {"image": ArraySpec(shape=(1, 448, 448, 3), dtype=np.dtype("uint8"))}

    def get_output_spec(self, *, signature):
        from gnm.prediction.predictors.backends.base import ArraySpec

        return {
            key: ArraySpec(shape=(1, 729, dim), dtype=np.dtype("float32"))
            for key, dim in zip(self.outputs, (2, 1), strict=True)
        }

    def __call__(self, inputs, *, signature):
        values = self.session.run(list(self.outputs), inputs)
        return dict(zip(self.outputs, values, strict=True))

    def prime(self, signature):
        spec = self.get_input_spec(signature=signature)["image"]
        inputs = {"image": np.zeros(spec.shape, dtype=spec.dtype)}
        for _ in range(4):
            result = self(inputs, signature=signature)
        for key, expected in self.get_output_spec(signature=signature).items():
            value = result[key]
            if value.shape != expected.shape or value.dtype != expected.dtype:
                raise ValueError(f"Invalid DirectML Edge output: {key}")

    def close(self):
        self.session = None
