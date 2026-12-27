"""Files shared by the Windows bootstrap, model manager and desktop smoke test.

Keep this module usable by embedded Python before installing any wheels.
"""
import json
import os

BASE = ("edge", "gmr_stream")
EXTRAS = ("gmr", "large")
PRESETS = {
    "edge": BASE,
    "compact": BASE,
    "fast": ("edge", "gmr"),
    "full": ("edge", "gmr"),
    "large": ("large", "gmr"),
}
COMMON = (
    "head/tracking_head.npz", "mapper/model.tflite", "mapper/metadata.json",
    "yunet.onnx", "v4_0/landmarks/head/edge_xxs/metadata.json",
)


def engine_files(key):
    if key not in BASE + EXTRAS:
        raise ValueError("Unknown engine")
    signature = "inference_with_camera_to_image" if key.startswith("gmr") else "serving_default"
    return f"engines/{key}/metadata.json", f"engines/{key}/{signature}.engine"


def required_files(engines=BASE):
    yield from COMMON
    for key in engines:
        yield from engine_files(key)


def inventory(models, engines=BASE):
    return {name: (models / name).stat().st_size for name in required_files(engines)}


def installed(models, *, require_common=True):
    """Accept the old full manifest too. A broken optional file cannot block Edge."""
    try:
        sizes = json.loads((models / ".complete").read_bytes())
    except (OSError, ValueError):
        return set()
    if not isinstance(sizes, dict):
        return set()

    def valid(files):
        try:
            return all(type(sizes.get(name)) is int and sizes[name] > 0
                       and (models / name).is_file() and (models / name).stat().st_size == sizes[name]
                       for name in files)
        except OSError:
            return False

    if require_common and not valid(COMMON):
        return set()
    return {key for key in BASE + EXTRAS if valid(engine_files(key))}


def complete(models):
    return set(BASE) <= installed(models)


def missing(engines, group):
    targets = {"gmr": ("gmr",), "large": EXTRAS}
    return tuple(key for key in targets[group] if key not in engines)


def available(engines):
    return {mode for mode, needs in PRESETS.items() if set(needs) <= engines}


def managed():
    return os.environ.get("GNM_MANAGED_MODELS") == "1"


def active_presets(models, show_compact=False):
    if not managed():
        return set(PRESETS)
    modes = available(installed(models))
    if not show_compact:
        modes.discard("compact")
    return modes
