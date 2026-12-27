"""Pinned inference assets for GNM Tracker."""

import hashlib
from pathlib import Path

FILE = "src/bundled_mapper.npz"
PATH = Path(__file__).with_name("bundled_mapper.npz")
SHA256 = "f176f65e0aa1e340245c67106810166e8b8eb8062133ba2d3b24562e78a0c0e2"


HYBRID_FILE = "src/hybrid_v4.npz"
HYBRID_PATH = Path(__file__).with_name("hybrid_v4.npz")
HYBRID_SHA256 = "1800c9f8352bcb892cdaaf324439dbc4ff54daa2ac999d109c19607a76f2a2ae"


EDGE_FILE = "src/edge-fp16.onnx"
EDGE_PATH = Path(__file__).with_name("edge-fp16.onnx")
EDGE_SHA256 = "452d1c9dfd65ab9df6f4da28cd720be815578648e1d6a02b74b89388b335227e"


LIFT_FILE = "src/tongue-lift.onnx"
LIFT_PATH = Path(__file__).with_name("tongue-lift.onnx")
LIFT_SHA256 = "b110e4096067ddf9ffc093773ed14701f42b4e2745fe35fbecc4c4498b9f5a94"


def verify_lift(data):
    if hashlib.sha256(data).hexdigest() != LIFT_SHA256:
        raise ValueError("Tongue lift model checksum mismatch")


def verify_edge(data):
    if hashlib.sha256(data).hexdigest() != EDGE_SHA256:
        raise ValueError("DirectML Edge model checksum mismatch")


def verify_hybrid(data):
    if hashlib.sha256(data).hexdigest() != HYBRID_SHA256:
        raise ValueError("Hybrid model checksum mismatch")


def verify(data):
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("同梱Mapperが配布時のファイルと一致しません。")


def load():
    from .direct_mapper import DirectMapper

    verify(PATH.read_bytes())
    return DirectMapper.load(PATH)
