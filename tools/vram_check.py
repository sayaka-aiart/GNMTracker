"""Process and board memory over one isolated, offscreen Mimic Track demo run."""

import argparse
import ctypes as ct
import json
import os
import socket
import statistics
import sys
import tempfile
import threading
import time
from collections import deque
from ctypes import byref, c_ulong, c_ulonglong, c_void_p
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["v02", "edge", "compact", "fast", "large", "full"])
parser.add_argument(
    "--hd",
    action="store_true",
    help="Use a synthetic 1280x720 file in the production video reader.",
)
versions = parser.add_mutually_exclusive_group()
versions.add_argument("--v04", action="store_true", help="Measure the 0.4 build")
versions.add_argument("--v05", action="store_true", help="Measure the 0.5 build")
versions.add_argument("--v06", action="store_true", help="Measure the 0.6 build")
parser.add_argument("--rate", type=int, choices=(30, 60), default=30)
parser.add_argument("--interpolate", action="store_true", help="Test the live 60 Hz UDP clock")
parser.add_argument(
    "--stress", action="store_true", help="Play the original frames at accelerated speed"
)
parser.add_argument(
    "--sample",
    type=int,
    choices=(1, 2, 3, 4),
    default=2,
    help="Bundled synthetic input for the HD stress test",
)
parser.add_argument("--clip", type=Path, help="Use the original local movie as-is")
versions.add_argument("--v011", action="store_true", help="Measure the 0.11 build")
versions.add_argument("--v010", action="store_true", help="Measure the 0.10 build")
versions.add_argument("--v09", action="store_true", help="Measure the 0.9 build")
versions.add_argument("--v08", action="store_true", help="Measure the 0.8 build")
parser.add_argument(
    "--phone", action="store_true", help="Add a local iPhone simulator with 80 ms delay"
)
versions.add_argument("--v07", action="store_true", help="Measure the 0.7 build")
parser.add_argument(
    "--continuous",
    action="store_true",
    help="Prepare a continuous forward and reverse clip with no loop resets",
)
parser.add_argument("--seconds", type=int, help="Timed interval after startup")
parser.add_argument(
    "--baseline", action="store_true", help="Save 0.6/0.9 as the reference for 0.7/0.10"
)
args = parser.parse_args()
if args.sample != 2 and not (args.stress and args.hd and not args.clip):
    parser.error("--sample requires --stress --hd without --clip")
if args.baseline and not (args.v06 or args.v09):
    parser.error("--baseline requires --v06 or --v09")
if args.seconds is not None and args.seconds < 3:
    parser.error("--seconds must be at least 3")
live = args.v06 or args.v07 or args.v08 or args.v09 or args.v010 or args.v011
if args.phone and not (
    (args.v08 or args.v09 or args.v010 or args.v011) and args.hd and 5 <= (args.seconds or 9) <= 55
):
    parser.error("--phone requires --v08/--v09/--v010/--v011 --hd and 5 to 55 seconds")
if args.continuous and (not live or not args.hd or args.stress):
    parser.error("--continuous needs a live --hd run without --stress")
if args.clip is not None and (not live or not args.clip.is_file() or args.hd or args.stress):
    parser.error(
        "--clip requires --v06, --v07, --v08, --v09, --v010 or --v011 and an existing local movie without --hd or --stress"
    )
if (args.rate == 60 or args.interpolate or args.stress) and not (live and (args.hd or args.clip)):
    parser.error("Use --v07 --hd to measure live output")
version = (
    "011"
    if args.v011
    else "010"
    if args.v010
    else "09"
    if args.v09
    else "08"
    if args.v08
    else "07"
    if args.v07
    else "06"
    if args.v06
    else "05"
    if args.v05
    else "04"
    if args.v04
    else "03"
)
location = Path(__file__).resolve().parents[1] / (
    "qa/v010" if args.baseline and args.v09 else "qa/v07" if args.baseline else f"qa/v{version}"
)
location.mkdir(exist_ok=True, parents=True)
dist = (
    location.parents[1]
    / "dist"
    / ("MimicTrack-0.2" if args.mode == "v02" else f"MimicTrack-0.{version[1:]}")
)
sys.path[:0] = [str(dist), str(dist / "runtime")]
sys.dont_write_bytecode = True
name = args.mode
mode = {"v02": 0, "edge": 0, "large": 1, "full": 2, "compact": 3, "fast": 4}[name]
MiB = 1048576


def check(code):
    if code:
        raise RuntimeError(hex(code & 0xFFFFFFFF))


nv = ct.WinDLL("nvml.dll")
check(nv.nvmlInit_v2())
gpu = c_void_p()
check(nv.nvmlDeviceGetHandleByIndex_v2(0, byref(gpu)))


class Mem(ct.Structure):
    _fields_ = [
        ("version", c_ulong),
        ("total", c_ulonglong),
        ("reserved", c_ulonglong),
        ("free", c_ulonglong),
        ("used", c_ulonglong),
    ]


board = Mem()
board.version = ct.sizeof(Mem) | (2 << 24)


def board_mib():
    check(nv.nvmlDeviceGetMemoryInfo_v2(gpu, byref(board)))
    return board.used / MiB


class Item(ct.Structure):
    _fields_ = [("name", ct.c_wchar_p), ("status", c_ulong), ("value", ct.c_longlong)]


pdh = ct.WinDLL("pdh.dll")
query = c_void_p()
check(pdh.PdhOpenQueryW(None, 0, byref(query)))
counters = {}
prefix = f"pid_{os.getpid()}_"
for key, kind in [("process", "GPU Process Memory"), ("adapter", "GPU Adapter Memory")]:
    c = c_void_p()
    check(pdh.PdhAddEnglishCounterW(query, "\\" + kind + "(*)\\Dedicated Usage", 0, byref(c)))
    counters[key] = c


def read(counter):
    length, n = c_ulong(), c_ulong()
    status = pdh.PdhGetFormattedCounterArrayW(counter, 0x400, byref(length), byref(n), None)
    if not length.value:
        check(status)
        return {}
    buf = ct.create_string_buffer(length.value)
    check(pdh.PdhGetFormattedCounterArrayW(counter, 0x400, byref(length), byref(n), buf))
    rows = ct.cast(buf, ct.POINTER(Item))
    return {
        rows[i].name.lower(): rows[i].value / MiB
        for i in range(n.value)
        if rows[i].status in (0, 1)
    }


class ProcessMemory(ct.Structure):
    _fields_ = [("size", c_ulong), ("page_faults", c_ulong)] + [
        (k, ct.c_size_t)
        for k in ("peak_working", "working", "a", "b", "c", "d", "page", "peak_page", "private")
    ]


def private_mib():
    pm = ProcessMemory()
    pm.size = ct.sizeof(pm)
    assert ct.windll.psapi.GetProcessMemoryInfo(c_void_p(-1), byref(pm), pm.size)
    return pm.private / MiB


phase = "base"
stop = threading.Event()
records = []


def measure():
    while not stop.is_set():
        current = phase
        check(pdh.PdhCollectQueryData(query))
        proc = read(counters["process"])
        adapters = read(counters["adapter"])
        proc = {k[len(prefix) :]: v for k, v in proc.items() if k.startswith(prefix)}
        records.append((current, board_mib(), proc, adapters, private_mib()))
        stop.wait(0.085)


thread = threading.Thread(target=measure, daemon=True)
thread.start()
time.sleep(0.65)
assert records
print("start", name, records[0], flush=True)
phase = "loading_ui"
from PySide6.QtCore import Qt

from src.app import Window, create_app
from src.paths import ROOT, SAMPLES

assert ROOT == dist and len(SAMPLES) == 4
from demo_file import make_demo

from src import runtime
from src.outputs import Route

app = create_app()
observed = []
received = []
delivery = []
preview = runtime.Preview
# This run has a single sender, one loopback destination and no input outages.
# Timestamp the actual observation on a hold and the represented time on a blend.
pending = deque()
arrivals = []
if live:
    if args.interpolate:
        from src.resample import Timeline

        original_sample = Timeline.sample

        def timed_sample(self, target):
            motion, blended = original_sample(self, target)
            stamp = target if blended else next(t for t, m, _ in self.samples if m is motion)
            pending.append((stamp, blended))
            return motion, blended

        Timeline.sample = timed_sample
    else:
        original_push = runtime.Output.push

        def timed_push(self, motion, stamp, tracked=True):
            if self.sender.targets:
                pending.append((stamp, False))
            return original_push(self, motion, stamp, tracked)

        runtime.Output.push = timed_push


def observe(*a, **kw):
    item = preview(*a, **kw)
    if phase == "running":
        observed.append((time.perf_counter(), item.sequence, item.ms, item.points is not None))
        if live:
            delivery.append(
                (item.input_fps, item.output_fps, item.ticks, item.blended, item.tracked)
            )
    return item


runtime.Preview = observe


phone = None


def receive(sock):
    while not stop.is_set():
        try:
            packet, _ = sock.recvfrom(4096)
        except socket.timeout:
            continue
        now = time.perf_counter()
        link = phone
        if link is not None:
            link.enqueue(now, packet)
        item = pending.popleft() if pending else None
        if phase == "running":
            received.append((now, packet))
            if item is not None:
                stamp, blended = item
                arrivals.append((stamp, (now - stamp) * 1000, blended))


def choose_demo(window, temp):
    if args.clip:
        video = str(args.clip.resolve())
        window.sources.append(runtime.Source(args.clip.name, video))
        window.source.addItem(args.clip.name)
        window.source.setCurrentIndex(len(window.sources) - 1)
        return
    if not args.hd:
        window.source.setCurrentIndex(
            next(i for i, src in enumerate(window.sources) if src.path == str(SAMPLES[1]))
        )
        return
    # Only an included synthetic sample is read. Never access or record a camera.
    video = str(Path(temp) / "demo720.avi")
    make_demo(
        video,
        SAMPLES[args.sample - 1],
        args.rate,
        live and not args.stress,
        (args.seconds or 9) if args.continuous else None,
    )
    window.sources.append(runtime.Source("デモ 720p", video))
    window.source.addItem("デモ 720p")
    window.source.setCurrentIndex(len(window.sources) - 1)


def wait(seconds, until=None):
    limit = time.perf_counter() + seconds
    while time.perf_counter() < limit:
        app.processEvents()
        if until is not None and until():
            return
        time.sleep(0.005)
    if until is not None:
        if w.worker is not None:
            w.worker.stop.set()
            w.worker.join(timeout=5)
        raise RuntimeError((w.error, w.badge.text()))


scenario = (
    (args.clip.stem if args.clip else str(args.rate))
    + ("-interp" if args.interpolate else "-direct")
    + ("-stress" if args.stress else "")
    + (f"-set{args.sample:02d}" if args.sample != 2 else "")
    + ("-continuous" if args.continuous else "")
    + ("-baseline" if args.baseline else "")
    + ("-phone" if args.phone else "")
)
with tempfile.TemporaryDirectory() as temp:
    w = Window(temp)
    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    w.show()
    choose_demo(w, temp)
    w.preset.setCurrentIndex(mode)
    w.limit.setCurrentIndex(0 if args.rate == 60 else 1)
    if live:
        rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        rx.bind(("127.0.0.1", 0))
        rx.settimeout(0.1)
        listener = threading.Thread(target=receive, args=(rx,), daemon=True)
        listener.start()
        w.mode.setCurrentIndex(1)
        options = {"expressive": True} if args.v011 else {}
        w.destinations[0] = Route(port=rx.getsockname()[1], **options)
        w.output_line()
        w.interpolate.setChecked(args.interpolate)
    assert not w.current().camera and w.worker is None and not w.send.isChecked()
    wait(0.3)
    phase = "idle"
    wait(1.2)
    phase = "loading_model"
    w.start.click()
    wait(30, lambda: w.last is not None and w.last.points is not None)
    assert not w.send.isChecked() and not w.worker.routes
    if live:
        w.send.click()
        wait(2, lambda: w.last.sent > 1)
    if args.phone:
        from phone_check import PhoneCheck

        phone = PhoneCheck(w, location, scenario)
        wait(2, lambda: len(phone.dialog.store.iphone) > 2 and phone.dialog.record_btn.isEnabled())
        phone.dialog.record_btn.click()
    wait(0.4)
    cpu_start = time.process_time()
    phase = "running"
    wait(args.seconds or (9 if args.hd or args.clip else 5))
    cpu_seconds = time.process_time() - cpu_start
    frames = w.last.sequence
    assert frames >= 15 and (w.last.sent > 0) == live
    phase = "stopping"
    if args.phone:
        test_phone, phone = phone, None
        test_phone.check(args.interpolate)
    if live:
        assert w.grab().save(str(location / f"{name}-{scenario}.png"))
    w.start.click()
    wait(8, lambda: w.worker is None)
    wait(0.9)
    phase = "stopped"
    wait(1.7)
    w.close()
    app.processEvents()
stop.set()
if live:
    listener.join()
    rx.close()
thread.join()
pdh.PdhCloseQuery(query)
nv.nvmlShutdown()
# Identify the NVIDIA adapter by matching dedicated usage to the NVML reading.
ids = records[0][3].keys()
device = min(
    ids, key=lambda k: statistics.median(abs(m - a.get(k, 0)) for st, m, p, a, _ in records)
)
print(
    "device",
    device,
    "first tracking sample",
    next(x for x in records if x[0] == "running"),
    flush=True,
)


def summary(data):
    return [round(f(data), 2) for f in (min, statistics.median, max)]


durations = [o[2] for o in observed]
# Intervals between completed frames include the short sender step.
intervals = [(b[0] - a[0]) * 1000 for a, b in zip(observed, observed[1:])]
result = dict(
    build=dist.name,
    preset=name,
    board_total_MiB=board.total / MiB,
    sample_frames=frames,
    demo=(
        "set_02, 1280x720, 30 fps, MJPG file, limit 30, no camera or routes"
        if args.hd
        else "set_02, 384x480, 10 fps, limit 30, no camera or routes"
    ),
    active=dict(
        input_span=observed[-1][1] - observed[0][1] + 1,
        processed=len(observed),
        process_cpu_ms_per_frame=round(cpu_seconds * 1000 / len(observed), 3),
        found=sum(o[3] for o in observed),
        fps=round((len(observed) - 1) / (observed[-1][0] - observed[0][0]), 2),
        mean_ms=round(statistics.mean(durations), 2),
        p95_ms=round(statistics.quantiles(durations, n=20)[-1], 2),
        p99_ms=round(statistics.quantiles(durations, n=100)[-1], 2),
        max_ms=round(max(durations), 2),
        stddev_ms=round(statistics.pstdev(durations), 2),
        over_50_ms=sum(d > 50 for d in durations),
        over_4_periods=sum(d > 4000 / args.rate for d in durations),
        interval_p95_ms=round(statistics.quantiles(intervals, n=20)[-1], 2),
        interval_p99_ms=round(statistics.quantiles(intervals, n=100)[-1], 2),
        interval_max_ms=round(max(intervals), 2),
    ),
    ranges="minimum, median, maximum in MiB",
    phases={},
)
for st in ["base", "idle", "loading_model", "running", "stopped"]:
    samples = [
        (p.get(device, 0), m, a.get(device, 0), ram)
        for label, m, p, a, ram in records
        if label == st
    ]
    assert samples, st
    result["phases"][st] = dict(
        count=len(samples),
        process=summary([s[0] for s in samples]),
        board=summary([s[1] for s in samples]),
        adapter=summary([s[2] for s in samples]),
        private_commit=summary([s[3] for s in samples]),
    )
suffix = "-720p" if args.hd else ""
if live:
    result["demo"] = (
        f"set_{args.sample:02d}, 1280x720 MJPG, {args.rate} Hz synthetic source, independently processed, local UDP"
        if args.hd
        else "set_02, original, local UDP"
    )
    if args.clip:
        result["demo"] = args.clip.name + ", native frame rate, local UDP"
    elif args.hd:
        result["demo"] += ", " + (
            "accelerated original frames"
            if args.stress
            else "prepared from 10 Hz set_02 using adjacent-frame blends"
        )
    if args.v011:
        result["demo"] += ", expressive VBridger packets"
    if args.continuous:
        result["demo"] += ", continuous forward and reverse input"
    suffix += "-" + scenario
    assert len(received) > 1 and all(b"|=head#" in data for _, data in received)
    gaps = [(b[0] - a[0]) * 1e3 for a, b in zip(received, received[1:])]
    assert len(arrivals) == len(received)
    latency = [x[1] for x in arrivals]
    elapsed = observed[-1][0] - observed[0][0]
    per_second = [
        sum(i <= o[0] - observed[0][0] < i + 1 and o[3] for o in observed)
        for i in range(int(elapsed))
    ]
    result["active"].update(
        elapsed_s=round(elapsed, 3),
        missed_ranges=[
            [a[1] + 1, b[1] - 1] for a, b in zip(observed, observed[1:]) if b[1] > a[1] + 1
        ],
        udp_gap_max_ms=round(max(gaps), 2),
        skipped=result["active"]["input_span"] - len(observed),
        tracked_each_full_second=per_second,
        loopback_median_ms=round(statistics.median(latency), 2),
        loopback_p95_ms=round(statistics.quantiles(latency, n=20)[-1], 2),
        held_ticks=sum(a[0] == b[0] for a, b in zip(arrivals, arrivals[1:])),
        tracked_fps=round(
            (delivery[-1][4] - delivery[0][4]) / (observed[-1][0] - observed[0][0]), 2
        ),
        input_fps=round(statistics.median(a[0] for a in delivery), 2),
        output_fps=round((len(received) - 1) / (received[-1][0] - received[0][0]), 2),
        median_ms=round(statistics.median(o[2] for o in observed), 2),
        rx_packets=len(received),
        different_packets=len({data for _, data in received}),
        output_ticks=delivery[-1][2] - delivery[0][2],
        interpolated_ticks=delivery[-1][3] - delivery[0][3],
        udp_gap_median_ms=round(statistics.median(gaps), 2),
        udp_gap_p95_ms=round(statistics.quantiles(gaps, n=20)[-1], 2),
    )
    assert all(a[1] < b[1] for a, b in zip(observed, observed[1:]))
    assert args.interpolate == (result["active"]["interpolated_ticks"] > 0)
    if args.interpolate:
        assert 59 <= result["active"]["output_fps"] <= 61
    print(result["active"], flush=True)
print(json.dumps(result), flush=True)
(location / f"vram-{name}{suffix}.json").write_text(json.dumps(result, indent=2))
measured = result["phases"]["running"]["process"]
assert measured[1] > 400
if args.mode in ("edge", "compact"):
    assert 500e6 <= measured[1] * MiB <= 800e6
    assert max(measured[2], result["phases"]["loading_model"]["process"][2]) * MiB <= 800e6
