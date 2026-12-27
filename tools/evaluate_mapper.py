"""Compare a frozen personal mapper against the original output on an unused take."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.comparison import EXPRESSION_INDICES
from src.direct_mapper import DirectMapper
from src.mapper_train import _score, read_take
from src.outputs import NAMES


def evaluate(model, take):
    report = model.report
    if report.get("kind") != "iphone" or "training_recordings" not in report:
        raise ValueError("iPhone 比較から学習した独自Mapperを指定してください。")
    if (
        take.recording == report["validation_recording"]
        or take.recording in report["training_recordings"]
    ):
        raise ValueError("学習や項目選定に使っていない別の比較記録を選んでください。")
    raw = np.stack([model.predict(x) for x in take.x])
    pred = raw if take.gain is None else np.clip(raw * take.gain, 0, 1)
    selected = np.where(model.approved, pred, take.reference)
    valid = np.isfinite(take.y)
    complete = valid[:, EXPRESSION_INDICES].all(axis=1)

    def pooled(x):
        return _score(x[complete][:, EXPRESSION_INDICES], take.y[complete][:, EXPRESSION_INDICES])

    channels = {}
    for i, key in enumerate(NAMES):
        use = valid[:, i]
        y = take.y[use, i]
        channels[key] = {
            "count": len(y),
            "approved": bool(model.approved[i]),
            "standard": _score(take.reference[use, i], y),
            "direct": _score(pred[use, i], y) if model.trained[i] else None,
            "selected": _score(selected[use, i], y),
        }
    return {
        "rows": len(raw),
        "complete49": int(complete.sum()),
        "standard49": pooled(take.reference),
        "selected49": pooled(selected),
        "channels": channels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mapper", type=Path)
    parser.add_argument("recording", type=Path)
    args = parser.parse_args()
    try:
        result = evaluate(DirectMapper.load(args.mapper), read_take(args.recording))
    except (OSError, TypeError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
