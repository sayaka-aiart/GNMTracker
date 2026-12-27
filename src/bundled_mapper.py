"""The one reviewed inference asset allowed in the Windows distributions."""

import hashlib
from pathlib import Path

FILE = "src/bundled_mapper.npz"
PATH = Path(__file__).with_name("bundled_mapper.npz")
SHA256 = "f176f65e0aa1e340245c67106810166e8b8eb8062133ba2d3b24562e78a0c0e2"


def verify(data):
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("同梱Mapperが配布時のファイルと一致しません。")


def load():
    from .direct_mapper import DirectMapper

    verify(PATH.read_bytes())
    return DirectMapper.load(PATH)
