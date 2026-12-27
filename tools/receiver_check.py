"""Manual interoperability check: 2 passes of a synthetic clip to a local receiver."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2

from src.calibration import Calibrator, Profile
from src.outputs import INDEX, Route, Sender
from src.paths import SAMPLES
from src.tracker import Tracker


def main():
    t = Tracker()
    s = Sender()
    s.set_routes([Route()])
    try:
        for clip in [2, 0, 1]:
            t.reset()
            c = Calibrator(Profile())
            c.start()
            cap = cv2.VideoCapture(str(SAMPLES[clip]))
            for i in range(100):
                ok, im = cap.read()
                if not ok:
                    break
                det = t.process(im)
                frame, _, _ = c.step(det.motion if det else None, time.perf_counter())
                s.send(frame)
                if i % 10 == 0:
                    print(clip, i, frame.blend[INDEX["jawOpen"]], frame.pose[:6], flush=True)
                time.sleep(0.075)
            cap.release()
    finally:
        s.close()


if __name__ == "__main__":
    main()
