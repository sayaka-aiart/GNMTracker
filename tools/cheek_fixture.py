"""Controlled synthetic image inputs shared by UI and inference checks."""

import cv2
import numpy as np

# Visual inspection of qa/v04/clip-index.jpg, independent of mouthSmile.
# Zero-based frame numbers, including both closed-lip and broad smiles.
VISUAL_SMILES = [
    [0, 5, 10, 25, *range(50, 100, 5)],
    list(range(65, 100, 5)),
    [40, 45, 75, 80, 85, 90, 95],
    [5, 10, *range(65, 100, 5)],
]


def deformation(points, shape):
    """Displace lower cheek regions in image space. No changes to estimated points or outputs."""
    scale = np.linalg.norm(points[175] - points[546]) / 90
    y, x = np.mgrid[: shape[0], : shape[1]].astype("f")
    fields = []
    for a, b, sign in [(56, 87, 1), (441, 470, -1)]:
        x0, y0 = (points[a] + points[b]) * 0.5
        fields.append(
            sign
            * scale
            * np.exp(-0.5 * (((x - x0) / scale / 20) ** 2 + ((y - y0) / scale / 17) ** 2))
        )

    def warp(im, left, right, i):
        # Vary subpixel translation and intensity during the evaluation holds.
        dx = float(0.55 * np.sin(i * 1.79))
        dy = float(0.6 * np.cos(i * 1.51))
        xx = x - left * fields[0] - right * fields[1]
        frame = cv2.remap(im, xx + dx, y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return cv2.convertScaleAbs(frame, alpha=1 + 0.012 * np.sin(i * 1.6))

    return warp
