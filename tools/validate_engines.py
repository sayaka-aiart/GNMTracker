"""Compare TensorRT and the original LiteRT networks on identical synthetic inputs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import MODELS, ROOT, SAMPLES, modules

modules()
import json

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from download import SPECS
from gnm_live.trt_backend import TensorRTBackend



def verify(key):
    sig = "serving_default"
    net = Interpreter(model_path=str(MODELS / SPECS[key][-1] / "model.tflite"), num_threads=8)
    lite = net.get_signature_runner(sig)
    engine = TensorRTBackend.from_path(MODELS / "engines" / key)
    inputs = lite.get_input_details()
    color = next(k for k, detail in inputs.items() if detail["dtype"] == np.uint8)
    h, w = inputs[color]["shape"][1:3]
    errors = {}
    for clip in SAMPLES:
        cap = cv2.VideoCapture(str(clip))
        ok, im = cap.read()
        cap.release()
        assert ok
        im = cv2.cvtColor(cv2.resize(im, (w, h)), cv2.COLOR_BGR2RGB)
        feeds = {color: im[None]}
        reference = lite(**feeds)
        gpu = engine(feeds, signature=sig)
        for name, arr in reference.items():
            diff = np.abs(gpu[name].reshape(arr.shape) - arr)
            assert np.isfinite(diff).all()
            errors.setdefault(name, []).append(diff.ravel())
    return {
        name: dict(mean_abs=float(np.mean(diff)), maximum_abs=float(np.max(diff)))
        for name, diff in errors.items()
    }


if __name__ == "__main__":
    (ROOT / "qa").mkdir(exist_ok=True)
    results = {"edge": verify("edge")}
    print("Hybrid landmarks", results["edge"], flush=True)
    (ROOT / "qa/engine-error.json").write_text(json.dumps(results, indent=2))
