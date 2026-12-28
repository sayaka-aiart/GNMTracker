"""Camera/file reader and live inference session shared by desktop app and QA."""

from __future__ import annotations

import copy
import gc
import queue
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from cv2_enumerate_cameras import enumerate_cameras

from .calibration import Calibrator
from .direct_mapper import MapperEyelids, MapperHold
from .exposure import Exposure
from .outputs import Motion
from .pipeline import frame_worker
from .resample import Output, Rate
from .response import native_profile
from .tongue import output_evidence


def next_deadline(previous, started, interval):
    """Keep the capture cadence across short overruns, without catch-up bursts."""
    if not previous or started - previous >= interval:
        return started + interval
    return max(previous + interval, started + interval * 0.5)


@dataclass(frozen=True)
class Source:
    name: str
    path: str
    size: tuple[int, int, int] = (1280, 720, 30)
    camera: bool = False
    legacy: bool = False
    exposure: int = 0  # 0 preserves the driver. Negative powers of two are seconds.


def cameras():
    return [
        Source(c.name, c.path or str(c.index), camera=True)
        for c in enumerate_cameras(cv2.CAP_DSHOW)
    ]


class DirectShow:
    """Negotiate size and frame rate in a single open instead of restarting USB capture."""

    def __init__(self, src, device_number):
        import av

        w, h, fps = src.size
        opts = {
            "video_device_number": str(device_number),
            "rtbufsize": "32M",
            "probesize": "32768",
            "analyzeduration": "100000",
        }
        if w:
            opts.update(video_size=f"{w}x{h}", framerate=str(fps))
        self.container = av.open("video=" + src.name, format="dshow", options=opts)
        self.frames = self.container.decode(video=0)
        self.converter = av.video.reformatter.VideoReformatter()

    def read(self):
        frame = next(self.frames, None)
        if frame is None:
            return False, None
        return True, self.converter.reformat(frame, format="bgr24").to_ndarray()

    def release(self):
        self.container.close()


class VideoFile:
    """Use the same shared decoder for local clips and DirectShow, without a cv2 FFmpeg plugin."""

    def __init__(self, path):
        import av

        self.container = av.open(str(path), mode="r", options={"protocol_whitelist": "file"})
        try:
            self.stream = self.container.streams.video[0]
            self.frames = self.container.decode(self.stream)
            self.converter = av.video.reformatter.VideoReformatter()
        except Exception:
            self.release()
            raise

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return float(self.stream.average_rate or self.stream.guessed_rate or 30)
        return 0

    def set(self, prop, value):
        if prop != cv2.CAP_PROP_POS_FRAMES or value != 0:
            return False
        self.container.seek(self.stream.start_time or 0, stream=self.stream)
        self.frames = self.container.decode(self.stream)
        return True

    def read(self):
        frame = next(self.frames, None)
        if frame is None:
            return False, None
        image = self.converter.reformat(frame, format="bgr24").to_ndarray()
        rotation = getattr(frame, "rotation", 0)
        if rotation in (-270, -180, -90, 90, 180, 270):
            image = np.ascontiguousarray(np.rot90(image, rotation // 90))
        return True, image

    def release(self):
        self.container.close()


def open_capture(src):
    if not src.camera:
        try:
            return VideoFile(src.path)
        except (OSError, ValueError, IndexError) as exc:
            raise RuntimeError("動画を開けません。ファイルと動画形式を確認してください。") from exc
    else:
        # Resolve the saved device identifier again on each start. Never fall back
        # to camera zero if the selected USB device was disconnected.
        devices = list(enumerate_cameras(cv2.CAP_DSHOW))
        dev = next(
            (d for d in devices if (d.path or str(d.index)) == src.path and d.name == src.name),
            None,
        )
        if dev is None:
            raise RuntimeError("選択したカメラがありません。カメラ一覧を更新してください。")
        if not src.legacy:
            number = [d for d in devices if d.name == src.name].index(dev)
            try:
                return DirectShow(src, number)
            except (OSError, ValueError) as exc:
                raise RuntimeError(
                    "カメラを開けません。解像度を「自動」にするか、互換モードをお試しください。"
                ) from exc
        cap = cv2.VideoCapture(dev.index, cv2.CAP_DSHOW)
        w, h, fps = src.size
        if w:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS, fps)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("映像を開けません。カメラが他のアプリで使用中か、動画形式が未対応です。")
    return cap


class Reader(threading.Thread):
    # Replugging a USB camera or a driver restart. Counted from the last good frame.
    RECONNECT_SECONDS = 30.0
    RETRY = 1.0

    def __init__(self, source, stop, max_seconds=None):
        super().__init__(daemon=True)
        self.source = source
        self.stop = stop
        self.ready = threading.Event()
        self.latest = None
        self.error = ""
        self.max_seconds = max_seconds
        self.count = 0
        self.started = None
        self.released = None
        self.first = None
        self.last = None
        self.fps = 0.0
        self.control_status = ""
        self.reconnecting = False
        self.unrestored = {}

    def configure_exposure(self):
        src = self.source
        if not src.camera or src.size[2] != 60 or not src.exposure:
            return None
        control = None
        try:
            control = Exposure(src.path)
            # After an unplug the driver may still report our own fixed value.
            control.saved.update(self.unrestored)
            self.unrestored = {}
            control.apply("exposure", src.exposure)
        except (OSError, ValueError) as exc:
            if control is not None:
                saved = dict(control.saved)
                try:
                    control.close()
                except OSError:
                    if not self.count:
                        raise
                    self.unrestored = saved
            self.control_status = "固定露出を使えません。元の設定で続行します。 " + str(exc)
            return None
        self.control_status = f"固定露出 1/{2**-src.exposure} 秒　停止時に元に戻します。"
        return control

    def disconnect(self, cap, control):
        """Release a camera that failed. Its driver can reject every call by now."""
        if control is not None:
            saved = dict(control.saved)
            try:
                control.close()
            except OSError:
                self.unrestored = saved
        try:
            cap.release()
        except Exception:  # noqa: BLE001 - the device is already gone
            traceback.print_exc()

    def reopen(self):
        """Wait for the same camera. Return None if the user stops meanwhile."""
        self.reconnecting = True
        while not self.stop.wait(self.RETRY):
            if time.perf_counter() - self.last > self.RECONNECT_SECONDS:
                raise RuntimeError(
                    "カメラとの接続が切れました。接続を確認し、もう一度開始してください。"
                    + ("露出が元に戻っていない場合はカメラ側で戻してください。" if self.unrestored else "")
                )
            try:
                return open_capture(self.source)
            except Exception:  # noqa: BLE001, S112 - absent or still starting, try again
                continue
        return None

    @frame_worker()
    def run(self):
        cap = None
        control = None
        try:
            self.started = time.perf_counter()
            cap = open_capture(self.source)
            control = self.configure_exposure()
            period = (
                0 if self.source.camera else 1 / max(1, min(120, cap.get(cv2.CAP_PROP_FPS) or 30))
            )
            next_frame = time.perf_counter()
            rate = Rate()
            lap = 0
            while not self.stop.is_set():
                if self.max_seconds and time.perf_counter() - self.started >= self.max_seconds:
                    break
                # A camera that has delivered frames gets time to come back.
                recover = self.source.camera and self.count and not self.max_seconds
                try:
                    ok, frame = cap.read()
                except Exception:
                    if not recover:
                        raise
                    ok = False
                if not ok and recover:
                    self.disconnect(cap, control)
                    cap = control = None
                    cap = self.reopen()
                    if cap is None:
                        break
                    control = self.configure_exposure()
                    # Same as a video loop: drop the old region and pose.
                    lap += 1
                    continue
                if not ok and not self.source.camera and self.count:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    lap += 1
                    ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(
                        "フレームを取得できません。入力機器や解像度をご確認ください。"
                    )
                if not self.source.camera:
                    while (
                        not self.stop.is_set() and (delay := next_frame - time.perf_counter()) > 0
                    ):
                        time.sleep(min(0.02, delay))
                    if self.stop.is_set():
                        break
                    next_frame = max(next_frame + period, time.perf_counter())
                self.count += 1
                self.reconnecting = False
                self.last = time.perf_counter()
                if self.first is None:
                    self.first = self.last
                self.latest = (frame, self.last, self.count, lap)
                self.fps = rate.tick(self.last)
                self.ready.set()
        except Exception as exc:
            self.error = str(exc)
        finally:
            try:
                if control is not None:
                    control.close()
            except OSError as exc:
                self.error = str(exc)
            finally:
                try:
                    if cap is not None:
                        cap.release()
                finally:
                    self.released = time.perf_counter()
                    self.stop.set()
                    self.ready.set()


@dataclass
class Preview:
    image: np.ndarray
    points: np.ndarray | None
    motion: Motion
    fps: float
    ms: float
    error: float | None
    progress: float | None
    sent: int
    sequence: int
    eyes: bool = False
    refreshes: int = 0
    history: int = 0
    puffing: bool = False
    input_fps: float = 0
    output_fps: float = 0
    ticks: int = 0
    blended: int = 0
    tracked: int = 0
    playout_ms: float = 0
    corner_status: str = ""
    camera_status: str = ""
    output_failure: str = ""


class Session(threading.Thread):
    def __init__(self, source, profile, routes=(), fov=65, limit=60, interpolate=False):
        super().__init__(daemon=True)
        self.source = source
        self.profile = copy.deepcopy(profile)
        self.routes = routes
        self.fov = fov
        self.limit = limit
        self.interpolate = interpolate
        self.stop = threading.Event()
        self.events = queue.SimpleQueue()
        self.commands = queue.SimpleQueue()
        self.preview = None
        self.comparison = None
        self.mapper_override = None
        # No image references or UI work on the hot path. Only the UI thread
        # computes percentiles on a snapshot, on demand.
        self.latencies = deque(maxlen=384)

    @frame_worker()
    def run(self):
        reader = None
        sender = None
        tracker = None
        try:
            from .tracker import Tracker

            video_60 = not self.source.camera and self.limit >= 60
            tracker = Tracker(self.fov, image_threads=2 if video_60 else 3)
            # The first DirectML inference can consume several frame intervals.
            # Finish it before the reader starts timestamping actual frames.
            tracker.prime(self.stop)
            # Collect the temporary objects from model and Qt initialization
            # before opening the source, not during the first frames.
            gc.collect()
            if self.stop.is_set():
                return
            sender = Output()
            sender.set_routes(self.routes, self.interpolate)
            filter_ = Calibrator(
                native_profile(self.profile),
                independent=sender.independent, hybrid=True,
            )
            eyelids = MapperEyelids()
            hold = MapperHold()
            reader = Reader(self.source, self.stop)
            reader.start()
            self.events.put(("state", "映像を待っています"))
            last = 0
            last_seen = time.perf_counter()
            idle = ""
            lap = 0
            rate = Rate()
            tracked = 0
            next_infer = 0
            history = deque(maxlen=30)
            while not self.stop.is_set():
                while not self.commands.empty():
                    key, val = self.commands.get()
                    if key == "reference":
                        filter_.start(eyes=val is True, puff=val == "puff")
                    elif key == "profile":
                        old = filter_.profile
                        if (old.iphone_axes, old.expression_response) != (val.iphone_axes, val.expression_response):
                            sender.reset()
                            eyelids.reset()
                            hold.clear()
                            filter_.corner_state = None
                        filter_.profile = native_profile(val)
                    elif key == "clear":
                        filter_ = Calibrator(native_profile(val), independent=filter_.independent, hybrid=True)
                        eyelids.reset()
                        hold.clear()
                        sender.reset()
                    elif key == "interpolate":
                        self.interpolate = val
                    elif key == "compare":
                        self.comparison = val
                    elif key == "mapper":
                        self.mapper_override = val
                        eyelids.reset()
                        hold.clear()
                        sender.reset()
                    elif key == "routes":
                        sender.set_routes(val, self.interpolate)
                        filter_.independent = sender.independent
                        filter_.corner_state = None
                        filter_.position.reset()
                        filter_.chewing.reset()
                        filter_.puff.reset()
                packet = None
                if reader.ready.wait(0.05):
                    if self.stop.wait(max(0, next_infer - time.perf_counter())):
                        break
                    reader.ready.clear()
                    if reader.latest is not None:
                        packet = reader.latest
                if packet is None:
                    gap = time.perf_counter() - last_seen
                    state = "カメラに再接続しています" if reader.reconnecting else "映像の入力待ち"
                    if gap > 0.45 and last and idle != state:
                        if not idle:
                            sender.idle()
                            self.preview = None
                        idle = state
                        self.events.put(("state", state))
                    limit = 5 if last else 20
                    if reader.reconnecting:
                        # The reader gives up by itself, unless the driver hangs.
                        limit = reader.RECONNECT_SECONDS + 10
                    if gap > limit:
                        raise RuntimeError(
                            "映像入力が停止しました。入力を確認し、再開してください。"
                        )
                    continue
                img, stamp, num, new_lap = packet
                if num == last:
                    continue
                last = num
                idle = ""
                last_seen = time.perf_counter()
                if lap != new_lap:
                    tracker.reset()
                    filter_.clear()
                    eyelids.reset()
                    hold.clear()
                    sender.reset()
                    history.clear()
                    lap = new_lap
                next_infer = next_deadline(next_infer, last_seen, 1 / self.limit)
                found = tracker.process(img, stamp)
                if found:
                    history.append(found.refreshed)
                    tracked += 1
                else:
                    history.clear()
                if self.stop.is_set():
                    break
                motion, progress, ref = filter_.step(found.motion if found else None, stamp)
                if ref is not None:
                    sender.reset()
                    if found is not None and found.hybrid:
                        eyelids.reset()
                        hold.clear()
                    kind = "puff" if filter_.puffing else "eyes" if filter_.eyes else "neutral"
                    self.events.put(("reference", (kind, ref, filter_.profile.cheek_neutral,
                                                    filter_.profile.mouth_neutral, filter_.profile.xr_neutral,
                                                    filter_.profile.geometry_neutral)))
                valid = found is not None and progress is None and ref is None
                standard = motion
                expression = getattr(found, "expression", None)
                if found is None:
                    eyelids.reset()
                    motion = hold.release(standard, stamp)
                elif self.mapper_override is not None:
                    # Keep the same estimator during a registration as well.
                    # 'valid' still excludes those frames from recordings.
                    motion = self.mapper_override.apply(
                        standard, expression, filter_.profile, eyelids=eyelids, now=stamp,
                        measurement=found.motion, hybrid=found.hybrid,
                        detection=found if valid else None, hold=hold,
                    )
                now = time.perf_counter()
                fps = rate.tick(now) if found else rate.value(now)
                # Keep the pre-gate measurement for synchronized training data.
                # The preview and expression API use the same endpoint as all routes.
                tongue = output_evidence(found, tracker.mapper) if filter_.hybrid else None
                output_motion = sender.push(motion, stamp, found is not None, tongue=tongue)
                if self.comparison is not None:
                    self.comparison.web(
                        now,
                        stamp,
                        num,
                        motion,
                        valid,
                        detection=found,
                        image_size=img.shape[1::-1],
                        standard=standard,
                        iphone_axes=filter_.profile.iphone_axes,
                        profile=filter_.profile,
                    )
                sent, output_fps, ticks, blended = sender.stats()
                ms = (now - stamp) * 1000
                if found:
                    self.latencies.append((now, ms))
                self.preview = Preview(
                    img,
                    found.points if found else None,
                    output_motion,
                    fps,
                    ms,
                    found.after if found else None,
                    progress,
                    sent,
                    num,
                    filter_.eyes,
                    sum(history),
                    len(history),
                    filter_.puffing,
                    reader.fps,
                    output_fps,
                    ticks,
                    blended,
                    tracked,
                    sender.playout.delay * 1000 if sender.interpolate else 0,
                    sender.sender.corner_link.status if sender.sender.corner_link else "",
                    reader.control_status,
                    sender.sender.failure,
                )
            if reader.error:
                raise RuntimeError(reader.error)
        except Exception as exc:
            traceback.print_exc()
            self.events.put(("error", str(exc) or type(exc).__name__))
        finally:
            self.stop.set()
            if sender:
                sender.close()
            if tracker:
                try:
                    tracker.close()
                except Exception:
                    traceback.print_exc()
            if reader:
                reader.join(timeout=2)
                if reader.error:
                    self.events.put(("error", reader.error))
            self.preview = None
            self.events.put(("done", None))
