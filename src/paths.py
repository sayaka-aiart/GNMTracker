import json
import os
import re
import sys
from pathlib import Path


def local_assets(root):
    """A local build pins immutable, independently versioned sets next to the app."""
    manifest = root / "shared.json"
    if not manifest.is_file():
        return root / "runtime", root / "models"
    keys = json.loads(manifest.read_text(encoding="ascii"))
    paths = []
    for kind in ("runtime", "models"):
        key = keys[kind]
        if not re.fullmatch(r"[a-f0-9]{64}", key):
            raise ValueError("Invalid shared asset ID")
        folder = root.parent / "_shared" / kind / key
        if not (folder / ".complete").is_file():
            raise FileNotFoundError(f"Shared {kind} missing: {folder}")
        paths.append(folder)
    return tuple(paths)


ROOT = Path(__file__).resolve().parents[1]
RUNTIME, MODELS = local_assets(ROOT)
if not getattr(sys, "frozen", False) and "GNM_TRACKER_MODELS" in os.environ:
    MODELS = Path(os.environ["GNM_TRACKER_MODELS"])
GOOGLE = ROOT / "vendor/google-gnm"
SAMPLES = sorted((GOOGLE / "gnm/prediction/fitter/sample_data/video").glob("*/clip_01.mp4"))
CONFIG = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "GNMTracker"
LEGACY_CONFIG = CONFIG.with_name("MimicTrack")


def modules():
    for path in (GOOGLE, ROOT / "vendor/gnm-live"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    # Don't compete with GPU inference by spawning a BLAS pool for 94x94 matrices.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    for entry in tuple(sys.path):
        cuda = Path(entry) / "nvidia/cu13/bin/x86_64"
        if (cuda / "cudart64_13.dll").is_file():
            # Polygraphy searches CUDA_PATH before PATH. Set only in this process.
            os.environ["CUDA_PATH"] = str(cuda)
            break
