"""Download official Google v4 checkpoints with SHA-256 verification."""

import argparse
import hashlib
import os
import re
import subprocess
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("GNM_TRACKER_MODELS", PROJECT / "models"))
YUNET = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SPECS = {
    "mapper": ("gnm-expression-mapper-v4", "gnm_head_pca_to_openxr", "mapper"),
    "edge": ("glr-v4", "glr_head_small", "v4_0/landmarks/head/edge_xxs"),
    "head": ("gnm-v4", "", "head"),
}


def pinned_models(lock, root):
    """Only resolve fixed model IDs and filenames, never a path or URL from the lock."""
    allowed = {"detector/yunet.onnx": (YUNET, root / "yunet.onnx")}
    for key, (repo, name, local) in SPECS.items():
        prefix = f"https://huggingface.co/google/{repo}/resolve/main/v4_0/"
        if name:
            prefix += f"tflite/{name}/"
        files = ("metadata.json", "model.tflite") if name else ("gnm_head.npz",)
        if key == "edge":
            files = ("metadata.json",)  # The FP16 network is bundled in src/.
        for filename in files:
            allowed[key + "/" + filename] = (prefix + filename, root / local / filename)
    result = {}
    for line in lock.read_text(encoding="ascii").splitlines():
        checksum, label = line.split()
        if label not in allowed or not re.fullmatch("[0-9a-f]{64}", checksum):
            raise ValueError("Invalid model pin: " + label)
        result[label] = (checksum, *allowed.pop(label))
    if allowed:
        raise ValueError(f"Missing model pins: {sorted(allowed)}")
    return result


def verified_model(checksum, url, target):
    def valid(path):
        if not path.is_file():
            return False
        with path.open("rb") as data:
            return hashlib.file_digest(data, "sha256").hexdigest() == checksum

    if valid(target):
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    part = target.with_name(target.name + ".part")
    curl = Path(os.environ["SystemRoot"]) / "System32/curl.exe"
    subprocess.run([curl, "-q", "--proto", "=https", "--proto-redir", "=https",
                    "--retry", "3", "--connect-timeout", "30", "-fL", "--progress-bar",
                    url, "-o", str(part)], check=True)
    if not valid(part):
        part.unlink(missing_ok=True)
        raise ValueError("Model SHA-256 mismatch: " + str(target))
    part.replace(target)


def fetch(url, path):
    print("Fetching", path, flush=True)
    subprocess.run(["curl.exe", "--retry", "3", "-fsSL", url, "-o", str(path)], check=True)


def download():
    for spec in pinned_models(PROJECT / "packaging/models.lock", ROOT).values():
        verified_model(*spec)


if __name__ == "__main__":
    argparse.ArgumentParser(description="Get the verified Hybrid model files.").parse_args()
    download()
    fetch(
        "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/LICENSE",
        ROOT / "yunet.LICENSE",
    )
