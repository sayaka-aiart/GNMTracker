"""Generate the same local test input for timing and deterministic regressions."""

import cv2


def source_frames(cap, seconds):
    # Longer runs can reverse smoothly at each end instead of resetting the
    # application clock. Keep only the 100 original low-resolution frames.
    saved = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if seconds:
            saved.append(frame)
        yield frame
    if seconds:
        assert len(saved) > 1
        left = (seconds + 2) * 10 - (len(saved) - 1)
        while left > 0:
            saved.reverse()
            for frame in saved[1 : 1 + left]:
                yield frame
            left -= len(saved) - 1


def make_demo(video, sample, rate, smooth=False, seconds=None):
    out = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), rate, (1280, 720))
    cap = cv2.VideoCapture(str(sample))
    assert out.isOpened() and cap.isOpened()
    previous = None
    for frame in source_frames(cap, seconds):
        enlarged = cv2.resize(frame, (576, 720), interpolation=cv2.INTER_LINEAR)
        # Create distinct input images at source cadence before the timing run.
        # No image or motion interpolation in the 60 Hz tracking path.
        if smooth and previous is not None:
            steps = rate // 10
            for i in range(steps):
                image = cv2.addWeighted(previous, 1 - i / steps, enlarged, i / steps, 0)
                out.write(
                    cv2.copyMakeBorder(
                        image, 0, 0, 352, 352, cv2.BORDER_CONSTANT, value=(16, 16, 16)
                    )
                )
        elif not smooth:
            out.write(
                cv2.copyMakeBorder(
                    enlarged, 0, 0, 352, 352, cv2.BORDER_CONSTANT, value=(16, 16, 16)
                )
            )
        previous = enlarged
    out.release()
    cap.release()
