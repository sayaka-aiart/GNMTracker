"""Export an explicitly selected Mapper as a fixed inference-only distribution asset."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.direct_mapper import DirectMapper


def inference_only(model):
    if model.report["kind"] != "iphone" or not model.approved.any():
        raise ValueError("An iPhone Mapper with approved channels is required.")
    # Use an allowlist. Never carry over reports, recording IDs or trial channels.
    return DirectMapper(
        model.center,
        model.scale,
        np.where(model.approved, model.weights, np.float32(0)),
        np.where(model.approved, model.bias, np.float32(0)),
        model.approved,
        model.approved,
        {"kind": "iphone", "inference_only": True},
        model.interactions.selected(model.approved) if model.interactions is not None else None,
        model.waves.selected(model.approved) if model.waves is not None else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path, help="New local candidate outside the public source tree")
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(ROOT):
        parser.error("Choose a new file outside the public source tree.")
    target = args.output
    if args.model.resolve() == target.resolve():
        parser.error("Select a separate trained Mapper file.")
    model = inference_only(DirectMapper.load(args.model))
    model.save(target)
    print(target, int(model.approved.sum()), hashlib.sha256(target.read_bytes()).hexdigest())
