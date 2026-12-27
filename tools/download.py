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
    "gmr": ("gmr-v4", "gmr_head", "v4_0/gmr/head/vit_large"),
    "head": ("gnm-v4", "", "head"),
    "large": ("glr-v4", "glr_head_large", "v4_0/landmarks/head/vit_large"),
}


def pinned_models(lock, root):
    """Only resolve fixed model IDs and filenames, never a path or URL from the lock."""
    allowed = {"detector/yunet.onnx": (YUNET, root / "yunet.onnx")}
    for key, (repo, name, local) in SPECS.items():
        prefix = f"https://huggingface.co/google/{repo}/resolve/main/v4_0/"
        if name:
            prefix += f"tflite/{name}/"
        for filename in ("metadata.json", "model.tflite") if name else ("gnm_head.npz",):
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


def detector():
    ROOT.mkdir(parents=True, exist_ok=True)
    part = ROOT / "yunet.onnx.part"
    fetch(
        YUNET,
        part,
    )
    if (
        hashlib.sha256(part.read_bytes()).hexdigest()
        != "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
    ):
        raise ValueError("Invalid YuNet checksum")
    part.replace(ROOT / "yunet.onnx")
    fetch(
        "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/LICENSE",
        ROOT / "yunet.LICENSE",
    )


def download(key):
    repo, name, local = SPECS[key]
    folder = ROOT / local
    folder.mkdir(parents=True, exist_ok=True)
    prefix = f"https://huggingface.co/google/{repo}/resolve/main/v4_0/"
    if name:
        prefix += f"tflite/{name}/"
    manifest = folder / "checksums.sha256"
    fetch(prefix + manifest.name, manifest)
    hashes = {
        f.lstrip("*"): h
        for h, f in (line.split() for line in manifest.read_text().splitlines() if line.strip())
    }
    for f in ["metadata.json", "model.tflite"] if name else ["gnm_head.npz"]:
        target = folder / f

        def valid(p, expected=hashes[f]):
            with p.open("rb") as data:
                return hashlib.file_digest(data, "sha256").hexdigest() == expected

        if target.exists() and valid(target):
            continue
        part = folder / (f + ".part")
        fetch(prefix + f, part)
        if not valid(part):
            raise ValueError(f"Invalid checksum for {part}")
        part.replace(target)
        print(f"OK {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    detector()
    for key in SPECS:
        if key != "large" or args.large:
            download(key)
