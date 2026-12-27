"""Compare TensorRT and the original LiteRT networks on identical synthetic inputs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import MODELS, ROOT, SAMPLES, modules

modules()
import gc
import json

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from download import SPECS
from gnm_live.trt_backend import TensorRTBackend

from src.tracker import Mapper


def verify(key):
    sig = "inference_with_camera_to_image" if key == "gmr" else "serving_default"
    net = Interpreter(model_path=str(MODELS / SPECS[key][-1] / "model.tflite"), num_threads=8)
    lite = net.get_signature_runner(sig)
    engine = TensorRTBackend.from_path(MODELS / "engines" / key)
    inputs = lite.get_input_details()
    color = next(k for k, detail in inputs.items() if detail["dtype"] == np.uint8)
    h, w = inputs[color]["shape"][1:3]
    errors = {}
    mapper = Mapper()
    for clip in SAMPLES:
        cap = cv2.VideoCapture(str(clip))
        ok, im = cap.read()
        cap.release()
        assert ok
        im = cv2.cvtColor(cv2.resize(im, (w, h)), cv2.COLOR_BGR2RGB)
        feeds = {color: im[None]}
        if key == "gmr":
            feeds["camera_to_image"] = np.array(
                [[[500, 0, w / 2], [0, 500, h / 2], [0, 0, 1]]], np.float32
            )
        reference = lite(**feeds)
        gpu = engine(feeds, signature=sig)
        if key == "gmr":
            for netout in (gpu, reference):
                netout["mapped_52_no_gaze"] = mapper.forward(
                    netout["expression.coefficients"].reshape(383), np.zeros((4, 3))
                )[1]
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
    results = {}
    for key in ("edge", "gmr", "large"):
        results[key] = verify(key)
        print(key, results[key], flush=True)
        (ROOT / "qa/engine-error.json").write_text(json.dumps(results, indent=2))
        gc.collect()
