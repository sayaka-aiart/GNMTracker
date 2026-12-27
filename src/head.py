"""GNM head geometry used by the tracker and the idle preview."""

import math

import numpy as np

TRACKING_HEAD = "tracking_head.npz"


def head_path(folder):
    packed = folder / TRACKING_HEAD
    return packed if packed.is_file() else folder / "gnm_head.npz"


def template_edges(path):
    with np.load(path, allow_pickle=False) as z:
        if "preview_vertices" in z:
            return z["preview_vertices"], z["preview_edges"], z["preview_strength"]
        v = z["template_vertex_positions"] - np.array([0, 0.295, 0.045])
        faces = z["quads"]
        mask = z["vertex_groups"][0] > 0.5
        faces = faces[mask[faces].all(1)]
    a = -0.42
    c, s = math.cos(a), math.sin(a)
    v = v @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    q = v[faces]
    norm = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    front = faces[(norm[:, 2] > 0) & (q.mean(axis=1)[:, 2] > -0.07)]
    edges = np.stack([front, np.roll(front, 1, axis=1)], axis=-1).reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    v[:, 1] *= -1
    depth = v[edges].mean(1)
    strength = np.clip((depth[:, 2] + 0.06) * 6, 0, 1) * np.clip((0.127 - depth[:, 1]) * 32, 0, 1)
    return v, edges, strength
