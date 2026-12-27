"""Files in a complete, tested Hybrid installation. Standard library only."""

import json

ENGINE = "engines/edge/serving_default.engine"
REQUIRED = (
    "head/tracking_head.npz", "mapper/model.tflite", "mapper/metadata.json",
    "yunet.onnx", "v4_0/landmarks/head/edge_xxs/metadata.json",
    "engines/edge/metadata.json", ENGINE,
)


def inventory(models):
    return {name: (models / name).stat().st_size for name in REQUIRED}


def complete(models):
    try:
        sizes = json.loads((models / ".complete").read_bytes())
        return isinstance(sizes, dict) and all(
            type(sizes.get(name)) is int and sizes[name] > 0
            and (models / name).is_file() and (models / name).stat().st_size == sizes[name]
            for name in REQUIRED
        )
    except (OSError, ValueError):
        return False
