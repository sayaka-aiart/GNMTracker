"""Build a self-contained, silent review of local clips. No network, no camera."""

import argparse
import base64
import json
import subprocess
import tempfile
from pathlib import Path

qa = Path(__file__).resolve().parents[1] / "qa" / "v06"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("clips", nargs="+", type=Path)
args = parser.parse_args()
entries = []
with tempfile.TemporaryDirectory() as tmp:
    for clip in args.clips:
        assert clip.is_file()
        data = json.loads((qa / f"expressions-edge-{clip.stem}.json").read_text(encoding="utf8"))
        assert data["file"] == clip.name
        video = Path(tmp) / "silent.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                str(clip.resolve()),
                "-map",
                "0:v:0",
                "-map_metadata",
                "-1",
                "-an",
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                str(video),
            ],
            check=True,
        )
        data["movie"] = base64.b64encode(video.read_bytes()).decode("ascii")
        entries.append(data)
template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8-sig")
page = template.replace(
    "__SOURCES__",
    json.dumps(entries, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c"),
)
target = qa / "expression-review.html"
target.write_text(page, encoding="utf8")
print(target, target.stat().st_size)
