# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy", "pillow", "python-xlib"]
# ///
import fcntl
import hashlib
import io
import itertools
import json
import math
import mmap
import os
import platform
import select
import signal
import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy
from PIL import Image
from Xlib import X
from Xlib import display as xlib_display

root = Path(__file__).resolve().parent.parent
bright_minimum = 160
bus_doctype = (
    '<!DOCTYPE busconfig PUBLIC "-//freedesktop//DTD D-Bus Bus Configuration 1.0//EN"\n'
    ' "http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd">\n'
)
bus_configuration = (
    bus_doctype
    + """<busconfig>
  <type>session</type>
  <listen>unix:tmpdir=/tmp</listen>
  <policy context="default">
    <allow send_destination="*" eavesdrop="true"/>
    <allow eavesdrop="true"/>
    <allow own="*"/>
  </policy>
</busconfig>
"""
)
tray_source = """import gi

gi.require_version("Gio", "2.0")

from gi.repository import Gio, GLib

name = "org.kde.StatusNotifierWatcher"
node = Gio.DBusNodeInfo.new_for_xml(
    f\"\"\"<node><interface name="{name}">
    <method name="RegisterStatusNotifierItem"><arg type="s" direction="in"/></method>
    <method name="RegisterStatusNotifierHost"><arg type="s" direction="in"/></method>
    <property name="RegisteredStatusNotifierItems" type="as" access="read"/>
    <property name="IsStatusNotifierHostRegistered" type="b" access="read"/>
    <property name="ProtocolVersion" type="i" access="read"/>
    <signal name="StatusNotifierItemRegistered"><arg type="s"/></signal>
    <signal name="StatusNotifierItemUnregistered"><arg type="s"/></signal>
    <signal name="StatusNotifierHostRegistered"/>
    </interface></node>\"\"\"
)
items = []


def call(connection, sender, path, interface, method, parameters, invocation):
    if method == "RegisterStatusNotifierItem":
        service = parameters.unpack()[0]
        item = sender + service if service.startswith("/") else service
        signal = GLib.Variant("(s)", (item,))

        items.append(item)
        connection.emit_signal(None, path, name, "StatusNotifierItemRegistered", signal)

    invocation.return_value(None)


def get(connection, sender, path, interface, field):
    values = {
        "IsStatusNotifierHostRegistered": GLib.Variant("b", True),
        "ProtocolVersion": GLib.Variant("i", 0),
        "RegisteredStatusNotifierItems": GLib.Variant("as", items),
    }

    return values[field]


def acquired(connection, owned):
    interface = node.interfaces[0]

    connection.register_object_with_closures2("/StatusNotifierWatcher", interface, call, get, None)


Gio.bus_own_name(Gio.BusType.SESSION, name, 0, acquired, None, None)
GLib.MainLoop().run()
"""
baseline_buffers = 4
buffers_requested = 32
capability_capture = 0x1
clip_directory = root / "clips"
clip_frames_max = 20_000
clip_name = "desk"
clip_seconds = 20
device_directory = Path("/dev")
field_none = 1
flash_frames = 2
flash_lift = 100
flash_period = 30
format_mjpeg = 0x47504A4D
format_yuyv = 0x56595559
frame_rate = 30
idle_seconds = 20.0
input_name = "Bench In"
jpeg_quality = 85
measure_seconds = 30.0
memory_mmap = 1
output_name = "Bench Out"
ready_seconds = 120.0
release_seconds = 30.0
report_directory = root / ".plans" / "benchmarks"
request_buffer_dequeue = 0xC0585611
request_buffer_query = 0xC0585609
request_buffer_queue = 0xC058560F
request_buffers_request = 0xC0145608
request_capability_query = 0x80685600
request_format_get = 0xC0D05604
request_format_set = 0xC0D05605
request_parameters_set = 0xC0CC5616
request_stream_off = 0x40045613
request_stream_on = 0x40045612
sample_grid = 8
session_seconds = 10.0
settle_seconds = 15.0
state_directory = Path.home() / ".cache" / "rigby" / "benchmark"
baseline_binary = state_directory / "baseline" / "rigby"
stream_seconds_max = 900.0
type_capture = 1
type_output = 2
unpaced_rate = 120
warmup_seconds = 10.0

matrix = (
    ("rigby", "gpu"),
    ("rigby", "cpu"),
    ("rigby", "baseline-gpu"),
    ("rigby", "baseline-cpu"),
)

modes = tuple(mode for _, mode in matrix)

run_columns = (
    ("fps", "fps", "{:.1f}"),
    ("Interval p99 ms", "interval_p99_ms", "{:.1f}"),
    ("Latency p50 ms", "latency_p50_ms", "{:.1f}"),
    ("Latency p99 ms", "latency_p99_ms", "{:.1f}"),
    ("CPU ms per frame", "cpu_ms_per_frame", "{:.2f}"),
    ("CPU %", "cpu_percent", "{:.0f}"),
    ("GPU SM %", "gpu_process_sm_percent", "{:.0f}"),
    ("GPU MiB", "gpu_process_memory_mib", "{:.0f}"),
    ("GPU W over idle", "gpu_power_over_idle_w", "{:.1f}"),
    ("PSS MiB", "pss_mib", "{:.0f}"),
    ("Threads", "threads", "{}"),
    ("Start s", "launch_to_ready_s", "{:.2f}"),
    ("First frame s", "consumer_to_first_frame_s", "{:.2f}"),
)

idle_columns = (
    ("CPU %", "cpu_percent", "{:.2f}"),
    ("Switches per second", "switches_per_second", "{:.1f}"),
    ("PSS MiB", "pss_mib", "{:.0f}"),
    ("RSS MiB", "rss_mib", "{:.0f}"),
    ("Threads", "threads", "{}"),
    ("Processes", "processes", "{}"),
)

shapes = (
    (1280, 720, frame_rate),
    (1920, 1080, frame_rate),
    (1920, 1080, unpaced_rate),
)


@dataclass
class Devices:
    input: Path
    output: Path


@dataclass
class Report:
    baseline: tuple[float, float]
    binary: Path
    idle: list[dict]
    notes: list[str]
    results: list[dict]
    started: time.struct_time


@dataclass
class Run:
    app: str
    height: int
    mode: str
    rate: int
    width: int

    @property
    def label(self) -> str:
        return f"{self.app}-{self.mode}-{self.width}x{self.height}-{self.rate}fps"


@dataclass
class Session:
    bus: str
    display: str


class Consumer:
    def __init__(self, path: Path):
        assert path.parent == device_directory

        self.error: str | None = None
        self.frames: list[tuple[int, bytes]] = []
        self.path = path
        self.started = time.monotonic_ns()
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self) -> None:
        descriptor = os.open(self.path, os.O_RDWR | os.O_NONBLOCK)
        memories: list[mmap.mmap] = []

        try:
            width, height, stride, pixel_format = capture_format(descriptor)
            memories = capture_buffers(descriptor)
            decodable = pixel_format == format_yuyv

            fcntl.ioctl(descriptor, request_stream_on, struct.pack("<I", type_capture))

            deadline = time.monotonic() + stream_seconds_max

            while time.monotonic() < deadline:
                if self.stopping.is_set():
                    break

                readable, _, _ = select.select([descriptor], [], [], 0.25)

                if not readable:
                    continue

                buffer = buffer_of(0, buffer_type=type_capture)

                try:
                    fcntl.ioctl(descriptor, request_buffer_dequeue, buffer)
                except BlockingIOError:
                    continue

                received = time.monotonic_ns()
                samples = b""

                if decodable:
                    memory = memories[struct.unpack_from("<I", buffer, 0)[0]]
                    samples = samples_of(memory, width=width, height=height, stride=stride)

                self.frames.append((received, samples))
                fcntl.ioctl(descriptor, request_buffer_queue, buffer)

            assert self.stopping.is_set()
            fcntl.ioctl(descriptor, request_stream_off, struct.pack("<I", type_capture))
        except OSError as error:
            self.error = f"the consumer stopped: {error}"
        finally:
            for memory in memories:
                memory.close()

            os.close(descriptor)

    def start(self) -> None:
        self.started = time.monotonic_ns()
        self.thread.start()

    def stop(self) -> None:
        self.stopping.set()
        self.thread.join(5)


class Feeder:
    def __init__(self, path: Path, frames: list[bytes], size: tuple[int, int], rate: int):
        assert path.parent == device_directory
        assert len(frames) > 0
        assert min(size) > 0
        assert rate > 0

        self.error: str | None = None
        self.frames = frames
        self.path = path
        self.rate = rate
        self.sent: list[tuple[int, int]] = []
        self.size = size
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self) -> None:
        descriptor = os.open(self.path, os.O_RDWR)

        try:
            granted = output_configure(descriptor, size=self.size, rate=self.rate)

            if granted != self.size:
                width, height = granted
                self.error = (
                    f"{input_name} kept {width}x{height} instead of "
                    f"{self.size[0]}x{self.size[1]} because another process still held it"
                )

                return

            period = 1_000_000_000 // self.rate
            deadline = time.monotonic_ns()
            index = 0
            stream_deadline = time.monotonic() + stream_seconds_max

            while time.monotonic() < stream_deadline:
                if self.stopping.is_set():
                    break

                position = index % len(self.frames)

                self.sent.append((position, time.monotonic_ns()))
                _ = os.write(descriptor, self.frames[position])

                index += 1
                deadline += period
                delay = deadline - time.monotonic_ns()

                if delay > 0:
                    time.sleep(delay / 1e9)
                else:
                    deadline = time.monotonic_ns()

            assert self.stopping.is_set()
        except OSError as error:
            self.error = f"the feeder stopped: {error}"
        finally:
            os.close(descriptor)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stopping.set()
        self.thread.join(5)


class GPUSampler:
    def __init__(self):
        self.device: list[tuple[int, float, float]] = []
        self.processes: list[tuple[int, int, float, float]] = []
        self.query: subprocess.Popen | None = None
        self.monitor: subprocess.Popen | None = None

    def _device_read(self) -> None:
        for line in self.query.stdout:
            fields = [part.strip() for part in line.split(",")]

            if len(fields) != 2:
                continue

            try:
                self.device.append((time.monotonic_ns(), float(fields[0]), float(fields[1])))
            except ValueError:
                continue

    def _monitor_read(self) -> None:
        columns: list[str] = []

        for line in self.monitor.stdout:
            fields = line.split()

            if line.startswith("# gpu"):
                columns = fields[1:]

                continue

            if line.startswith("#"):
                continue

            if not columns:
                continue

            if len(fields) < len(columns):
                continue

            values = dict(zip(columns, fields))

            try:
                pid = int(values["pid"])
            except ValueError:
                continue

            utilization = numeric_of(values.get("sm", "-"))
            memory = numeric_of(values.get("fb", "-"))

            self.processes.append((time.monotonic_ns(), pid, utilization, memory))

    def device_over(self, *, start: int, end: int) -> tuple[float, float]:
        assert start <= end

        window = [sample for sample in self.device if start <= sample[0] <= end]

        if not window:
            return (0.0, 0.0)

        utilization = sum(sample[1] for sample in window) / len(window)
        power = sum(sample[2] for sample in window) / len(window)

        return (utilization, power)

    def processes_over(self, pids: set[int], *, start: int, end: int) -> tuple[float, float]:
        assert min(pids, default=1) > 0
        assert start <= end

        window = [sample for sample in self.processes if start <= sample[0] <= end]
        seconds: dict[int, float] = {}
        memory: dict[int, float] = {}

        for when, pid, utilization, used in window:
            if pid not in pids:
                continue

            second = when // 1_000_000_000

            seconds[second] = seconds.get(second, 0.0) + utilization
            memory[second] = memory.get(second, 0.0) + used

        if not seconds:
            return (0.0, 0.0)

        return (sum(seconds.values()) / len(seconds), max(memory.values()))

    def start(self) -> None:
        self.query = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
                "-lms",
                "500",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )

        self.monitor = subprocess.Popen(
            ["nvidia-smi", "pmon", "-d", "1", "-s", "um"],
            stdout=subprocess.PIPE,
            text=True,
        )

        threading.Thread(target=self._device_read, daemon=True).start()
        threading.Thread(target=self._monitor_read, daemon=True).start()

    def stop(self) -> None:
        for process in (self.query, self.monitor):
            if process is None:
                continue

            if process.poll() is None:
                process.terminate()
                _ = process.wait(5)


def main() -> None:
    state_directory.mkdir(parents=True, exist_ok=True)

    devices = Devices(input=device_find(input_name), output=device_find(output_name))

    checks_run(devices)

    binary = rigby_build()
    display_process, display_name = display_start()
    bus_process, bus_address = bus_start(state_directory)
    session = Session(bus=bus_address, display=display_name)
    tray_process = tray_start(session)
    sampler = GPUSampler()
    started = time.localtime()

    try:
        sampler.start()
        time.sleep(10)

        baseline = sampler.device_over(start=0, end=time.monotonic_ns())

        granted = buffers_of(devices.input)

        report = Report(
            baseline=baseline,
            binary=binary,
            idle=[],
            notes=skips_of(granted),
            results=[],
            started=started,
        )

        for app, mode in matrix:
            if mode.startswith("baseline"):
                if not baseline_binary.exists():
                    continue

                if granted > baseline_buffers:
                    continue

            for width, height, rate in shapes:
                run = Run(app=app, height=height, mode=mode, rate=rate, width=width)
                result = measure(run, session, devices, binary, sampler)

                result["gpu_power_over_idle_w"] = result.get("gpu_power_w", 0.0) - baseline[1]
                report.results.append(result)
                report_write(report)

            first = Run(app=app, height=720, mode=mode, rate=frame_rate, width=1280)

            report.idle.append(idle_measure(first, session, devices, binary))
            report_write(report)

        installed = installed_idle()

        if installed is not None:
            report.idle.append(installed)

        report_write(report)
    finally:
        sampler.stop()
        leftovers_stop()
        tray_process.terminate()
        bus_process.terminate()
        display_process.terminate()


def buffer_of(index: int, *, buffer_type: int) -> bytearray:
    assert index >= 0
    assert buffer_type in (type_capture, type_output)

    buffer = bytearray(88)

    struct.pack_into("<II", buffer, 0, index, buffer_type)
    struct.pack_into("<I", buffer, 60, memory_mmap)

    return buffer


def bright(samples: bytes) -> bool:
    assert len(samples) in (0, sample_grid**2)

    return bool(samples) and sum(samples) > bright_minimum * len(samples)


def bus_start(directory: Path) -> tuple[subprocess.Popen, str]:
    assert directory.is_absolute()

    configuration = directory / "bus.conf"

    configuration.write_text(bus_configuration)

    process = subprocess.Popen(
        ["dbus-daemon", f"--config-file={configuration}", "--nofork", "--print-address=1"],
        stdout=subprocess.PIPE,
        text=True,
    )

    address = process.stdout.readline().strip()

    if not address:
        raise RuntimeError("the private session bus did not start")

    return process, address


def tray_start(session: Session) -> subprocess.Popen:
    assert len(session.bus) > 0

    source = state_directory / "tray.py"

    source.write_text(tray_source)

    environment = {**os.environ, "DBUS_SESSION_BUS_ADDRESS": session.bus}
    process = subprocess.Popen(["/usr/bin/python3", "-I", str(source)], env=environment)

    time.sleep(1)

    if process.poll() is not None:
        raise RuntimeError("the tray watcher did not start")

    return process


def capability_of(descriptor: int) -> tuple[str, int]:
    assert descriptor >= 0

    buffer = bytearray(104)

    fcntl.ioctl(descriptor, request_capability_query, buffer)

    card = bytes(buffer[16:48]).split(b"\0")[0].decode()
    device_capabilities = struct.unpack_from("<I", buffer, 88)[0]

    return card, device_capabilities


def capture_buffers(descriptor: int) -> list[mmap.mmap]:
    assert descriptor >= 0

    request = bytearray(20)

    struct.pack_into("<III", request, 0, 4, type_capture, memory_mmap)
    fcntl.ioctl(descriptor, request_buffers_request, request)

    count = struct.unpack_from("<I", request, 0)[0]
    memories = []

    for index in range(count):
        buffer = buffer_of(index, buffer_type=type_capture)

        fcntl.ioctl(descriptor, request_buffer_query, buffer)

        offset = struct.unpack_from("<I", buffer, 64)[0]
        length = struct.unpack_from("<I", buffer, 72)[0]
        memory = mmap.mmap(descriptor, length, mmap.MAP_SHARED, mmap.PROT_READ, offset=offset)

        memories.append(memory)
        fcntl.ioctl(descriptor, request_buffer_queue, buffer)

    return memories


def capture_format(descriptor: int) -> tuple[int, int, int, int]:
    assert descriptor >= 0

    buffer = bytearray(208)

    struct.pack_into("<I", buffer, 0, type_capture)
    fcntl.ioctl(descriptor, request_format_get, buffer)

    width, height, pixel_format, _, stride = struct.unpack_from("<IIIII", buffer, 8)

    return width, height, stride, pixel_format


def checks_run(devices: Devices) -> None:
    assert devices.input != devices.output

    for pid in installed_rigby_pids():
        before = counters_of([pid])

        time.sleep(3)

        after = counters_of([pid])

        if after["cpu_seconds"] - before["cpu_seconds"] > 0.15:
            message = f"rigby {pid} is streaming; close the application that uses it first"
            raise RuntimeError(message)

    for path in (devices.input, devices.output):
        if not path.exists():
            raise RuntimeError(f"{path} is missing; run just bench-devices")


def counters_of(pids: list[int]) -> dict[str, float]:
    assert min(pids, default=1) > 0

    ticks = 0
    switches = 0

    for pid in pids:
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            ticks += int(fields[11]) + int(fields[12])

            for task in Path(f"/proc/{pid}/task").iterdir():
                switches += switches_of(task)
        except (OSError, IndexError):
            continue

    return {"cpu_seconds": ticks / os.sysconf("SC_CLK_TCK"), "switches": float(switches)}


def device_find(name: str) -> Path:
    assert len(name) > 0

    for entry in sorted(Path("/sys/class/video4linux").iterdir()):
        if (entry / "name").read_text().strip() == name:
            return device_directory / entry.name

    raise RuntimeError(f"no video device is named {name}; run just bench-devices")


def display_start() -> tuple[subprocess.Popen, str]:
    for number in range(97, 128):
        socket = Path(f"/tmp/.X11-unix/X{number}")

        if socket.exists():
            continue

        if Path(f"/tmp/.X{number}-lock").exists():
            continue

        process = subprocess.Popen(
            ["Xvfb", f":{number}", "-screen", "0", "1920x1080x24", "-nolisten", "tcp", "-noreset"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        deadline = time.monotonic() + 10

        while time.monotonic() < deadline:
            if socket.exists():
                return process, f":{number}"

            time.sleep(0.05)

        process.terminate()

    raise RuntimeError("no free X display between :97 and :127")


def environment_of(home: Path, session: Session) -> dict[str, str]:
    assert home.is_absolute()
    assert session.display.startswith(":")

    for name in ("cache", "config", "data", "runtime", "state"):
        (home / name).mkdir(parents=True, exist_ok=True)

    (home / "runtime").chmod(0o700)

    return {
        "DBUS_SESSION_BUS_ADDRESS": session.bus,
        "DISPLAY": session.display,
        "GDK_BACKEND": "x11",
        "HOME": str(Path.home()),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "PATH": os.environ["PATH"],
        "PULSE_SERVER": "unix:/nonexistent/rigby-benchmark",
        "XDG_CACHE_HOME": str(home / "cache"),
        "XDG_CONFIG_HOME": str(home / "config"),
        "XDG_DATA_HOME": str(home / "data"),
        "XDG_RUNTIME_DIR": str(home / "runtime"),
        "XDG_STATE_HOME": str(home / "state"),
    }


def feeder_start(run: Run, devices: Devices) -> Feeder:
    assert run.rate > 0
    assert devices.input != devices.output

    frames = frames_of(width=run.width, height=run.height)
    feeder = Feeder(devices.input, frames, (run.width, run.height), run.rate)

    feeder.start()
    time.sleep(1)

    return feeder


def frames_of(*, width: int, height: int) -> list[bytes]:
    assert width > 0
    assert height > 0

    clip = clip_path()
    cache = state_directory / "frames" / f"{clip.stem}-{width}x{height}-lifted.mjpeg"
    index = cache.with_suffix(".json")

    if not index.exists():
        frames_encode(clip, width=width, height=height, cache=cache)

    data = cache.read_bytes()
    offsets = json.loads(index.read_text())

    return [data[start:end] for start, end in itertools.pairwise(offsets)]


def decoder_start(clip: Path, *, width: int, height: int) -> subprocess.Popen:
    assert clip.name.startswith(f"{clip_name}.")
    assert width > 0
    assert height > 0

    scale = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"

    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(clip),
        "-t",
        str(clip_seconds),
        "-vf",
        scale,
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]

    return subprocess.Popen(command, stdout=subprocess.PIPE)


def frames_encode(clip: Path, *, width: int, height: int, cache: Path) -> None:
    assert clip.name.startswith(f"{clip_name}.")
    assert width > 0
    assert height > 0
    assert cache.suffix == ".mjpeg"

    cache.parent.mkdir(parents=True, exist_ok=True)

    decoder = decoder_start(clip, width=width, height=height)
    frame_bytes = width * height * 3
    offsets = [0]

    with cache.open("wb") as output:
        position = 0

        while position < clip_frames_max:
            raw = decoder.stdout.read(frame_bytes)

            if len(raw) < frame_bytes:
                break

            pixels = numpy.frombuffer(raw, dtype=numpy.uint8).reshape(height, width, 3).copy()
            encoded = io.BytesIO()

            if position % flash_period < flash_frames:
                lifted = pixels.astype(numpy.int16) + flash_lift
                pixels = numpy.clip(lifted, 0, 255).astype(numpy.uint8)

            Image.fromarray(pixels).save(
                encoded,
                format="JPEG",
                quality=jpeg_quality,
                subsampling=1,
            )

            _ = output.write(encoded.getvalue())
            offsets.append(offsets[-1] + len(encoded.getvalue()))

            position += 1

    decoder.stdout.close()
    _ = decoder.wait()

    if position < flash_period:
        raise RuntimeError(f"{clip} gave {position} frames, fewer than one flash period")

    if position == clip_frames_max:
        raise RuntimeError(f"{clip} gave {position} frames, more than the benchmark reads")

    cache.with_suffix(".json").write_text(json.dumps(offsets))


def clip_path() -> Path:
    candidates = sorted(clip_directory.glob(f"{clip_name}.*"))

    if not candidates:
        raise RuntimeError(f"the clip {clip_name} is missing from {clip_directory}; run just clips")

    return candidates[0]


def idle_measure(run: Run, session: Session, devices: Devices, binary: Path) -> dict:
    assert run.mode in modes
    assert session.display.startswith(":")
    assert devices.input != devices.output
    assert binary.name == "rigby"

    home = home_of(run)
    result: dict = {"label": f"{run.label}-idle", "app": run.app, "mode": run.mode}
    held = devices_release(devices)

    if held is not None:
        result["error"] = held

        return result

    feeder = feeder_start(run, devices)

    if feeder.error is not None:
        feeder.stop()
        result["error"] = feeder.error

        return result

    process = launch(run, home=home, session=session, binary=binary)

    try:
        if producer_wait(devices.output, time.monotonic() + ready_seconds, process) is None:
            result["error"] = "the output device never received a producer"

            return result

        consumer = Consumer(devices.output)

        consumer.start()
        time.sleep(session_seconds)
        consumer.stop()
        result["session_frames"] = len(consumer.frames)

        time.sleep(settle_seconds)

        pids = tree_of(process.pid)
        before = counters_of(pids)

        time.sleep(idle_seconds)

        pids = tree_of(process.pid)
        after = counters_of(pids)

        result["cpu_percent"] = 100 * (after["cpu_seconds"] - before["cpu_seconds"]) / idle_seconds
        result["switches_per_second"] = (after["switches"] - before["switches"]) / idle_seconds
        result.update(memory_of(pids))
    finally:
        stop(process)
        feeder.stop()

    return result


def installed_idle() -> dict | None:
    pids = installed_rigby_pids()

    if not pids:
        return None

    tree = tree_of(pids[0])
    before = counters_of(tree)

    time.sleep(idle_seconds)

    after = counters_of(tree)

    result = {
        "label": "rigby-installed-idle",
        "app": "rigby",
        "mode": "installed",
        "cpu_percent": 100 * (after["cpu_seconds"] - before["cpu_seconds"]) / idle_seconds,
        "switches_per_second": (after["switches"] - before["switches"]) / idle_seconds,
    }

    result.update(memory_of(tree))

    return result


def installed_rigby_pids() -> list[int]:
    command = ["pgrep", "--exact", "rigby"]
    found = subprocess.run(command, capture_output=True, check=False, text=True)
    ours = str(state_directory)
    pids = []

    for line in found.stdout.split():
        command_line = Path(f"/proc/{line}/cmdline").read_bytes().replace(b"\0", b" ").decode()

        if ours in command_line:
            continue

        if "--background" in command_line:
            pids.append(int(line))

    return pids


def home_of(run: Run) -> Path:
    assert Path(run.app).name == run.app

    home = state_directory / "homes" / run.app

    home.mkdir(parents=True, exist_ok=True)
    rigby_configure(home, run)

    return home


def latencies_of(sent: list[tuple[int, int]], received: list[tuple[int, bytes]]) -> list[float]:
    assert all(earlier[1] <= later[1] for earlier, later in itertools.pairwise(sent))
    assert all(earlier[0] <= later[0] for earlier, later in itertools.pairwise(received))

    starts = [when for position, when in sent if position % flash_period == 0]
    latest: int | None = None
    index = 0
    before = True
    latencies = []

    for when, samples in received:
        while index < len(starts):
            if starts[index] > when:
                break

            latest = starts[index]
            index += 1

        now = bright(samples)
        rising = now and not before
        before = now

        if latest is None:
            continue

        if rising:
            latencies.append((when - latest) / 1e6)

    return latencies


def launch(run: Run, *, home: Path, session: Session, binary: Path) -> subprocess.Popen:
    assert run.mode in modes
    assert home.is_absolute()
    assert session.display.startswith(":")
    assert binary.name == "rigby"

    environment = environment_of(home, session)
    log = (home / f"{run.label}.log").open("w")
    executable = baseline_binary if run.mode.startswith("baseline") else binary
    command = [str(executable), "--background"]

    if run.mode.endswith("cpu"):
        environment["CUDA_VISIBLE_DEVICES"] = ""

    return subprocess.Popen(
        sandbox_of(command),
        cwd=root,
        env=environment,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def sandbox_of(command: list[str]) -> list[str]:
    assert len(command) > 0

    wrapped = ["bwrap", "--dev-bind", "/", "/", "--dev", "/dev"]
    nodes = [*sorted(Path("/dev").glob("nvidia*")), Path("/dev/dri")]
    nodes.extend(device_find(name) for name in (input_name, output_name))

    for node in nodes:
        if node.exists():
            wrapped.extend(["--dev-bind", str(node), str(node)])

    return [*wrapped, "--", *command]


def log_lines(run: Run, home: Path) -> list[str]:
    assert Path(run.label).name == run.label
    assert home.is_absolute()

    run_log = home / f"{run.label}.log"

    if not run_log.exists():
        return []

    return run_log.read_text(errors="replace").splitlines()


def devices_release(devices: Devices) -> str | None:
    assert devices.input != devices.output

    leftovers_stop()

    deadline = time.monotonic() + release_seconds
    holders = holders_of([devices.input, devices.output])

    while time.monotonic() < deadline:
        if not holders:
            break

        time.sleep(0.2)
        holders = holders_of([devices.input, devices.output])

    if not holders:
        return None

    names = ", ".join(f"{pid} ({process_name(pid)})" for pid in holders)

    return f"{input_name} or {output_name} stayed open in {names}"


def holders_of(paths: list[Path]) -> list[int]:
    assert len(paths) > 0

    targets = {os.path.realpath(path) for path in paths}
    holders = []

    for pid in pids_all():
        try:
            links = {os.readlink(entry) for entry in Path(f"/proc/{pid}/fd").iterdir()}
        except OSError:
            continue

        if targets & links:
            holders.append(pid)

    return holders


def leftovers_stop() -> None:
    marker = f"XDG_STATE_HOME={state_directory / 'homes'}/".encode()

    leftovers = [
        pid
        for pid in pids_all()
        if pid != os.getpid()
        if marker in environ_of(pid)
    ]

    for pid in leftovers:
        signal_send(pid, number=signal.SIGTERM)

    deadline = time.monotonic() + 5

    while time.monotonic() < deadline:
        if not any(Path(f"/proc/{pid}").exists() for pid in leftovers):
            break

        time.sleep(0.1)

    for pid in leftovers:
        signal_send(pid, number=signal.SIGKILL)


def environ_of(pid: int) -> bytes:
    assert pid > 0

    try:
        return Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return b""


def pids_all() -> list[int]:
    return [int(entry.name) for entry in Path("/proc").iterdir() if entry.name.isdigit()]


def process_name(pid: int) -> str:
    assert pid > 0

    try:
        return Path(f"/proc/{pid}/comm").read_text().strip()
    except OSError:
        return "gone"


def signal_send(pid: int, *, number: int) -> None:
    assert pid > 0
    assert number in (signal.SIGKILL, signal.SIGTERM)

    try:
        os.kill(pid, number)
    except ProcessLookupError:
        pass


def measure(
    run: Run,
    session: Session,
    devices: Devices,
    binary: Path,
    sampler: GPUSampler,
) -> dict:
    assert run.mode in modes
    assert session.display.startswith(":")
    assert devices.input != devices.output
    assert binary.name == "rigby"
    assert sampler.query is not None

    home = home_of(run)
    shape = {"width": run.width, "height": run.height, "input_rate": run.rate}
    result: dict = {"label": run.label, "app": run.app, "mode": run.mode, **shape}
    held = devices_release(devices)

    if held is not None:
        result["error"] = held

        return result

    feeder = feeder_start(run, devices)

    if feeder.error is not None:
        feeder.stop()
        result["error"] = feeder.error

        return result

    launched = time.monotonic()
    process = launch(run, home=home, session=session, binary=binary)
    consumer: Consumer | None = None

    try:
        ready = producer_wait(devices.output, launched + ready_seconds, process)

        if ready is None:
            result["error"] = "the output device never received a producer"

            return result

        result["launch_to_ready_s"] = ready - launched
        consumer = Consumer(devices.output)
        consumer.start()

        first = frame_first_wait(consumer, time.monotonic() + ready_seconds, process)

        if first is None:
            result["error"] = consumer.error or "no camera frame reached the consumer"

            return result

        result["consumer_to_first_frame_s"] = (first - consumer.started) / 1e9
        time.sleep(warmup_seconds)
        measure_window(result, consumer, feeder, process, sampler)
        screenshot(session.display, home / f"{run.label}.png")
    finally:
        if consumer is not None:
            consumer.stop()

        time.sleep(2)
        stop(process)
        feeder.stop()
        lines = log_lines(run, home)
        result["log"] = [line for line in lines if log_relevant(line)][-12:]

    return result


def log_relevant(line: str) -> bool:
    assert "\n" not in line

    markers = (
        "Error",
        "error",
        "feeds",
        "frames in ms",
        "run on the",
    )

    return any(marker in line for marker in markers)


def measure_window(
    result: dict,
    consumer: Consumer,
    feeder: Feeder,
    process: subprocess.Popen,
    sampler: GPUSampler,
) -> None:
    assert "label" in result
    assert len(consumer.frames) > 0
    assert feeder.thread.ident is not None
    assert process.args[0] == "bwrap"
    assert sampler.query is not None

    pids = tree_of(process.pid)
    before = counters_of(pids)
    start = time.monotonic_ns()
    index_first = len(consumer.frames)

    time.sleep(measure_seconds)

    end = time.monotonic_ns()
    index_last = len(consumer.frames)
    pids = tree_of(process.pid)
    after = counters_of(pids)
    frames = consumer.frames[index_first:index_last]
    count = max(len(frames), 1)
    seconds = (end - start) / 1e9
    cpu = after["cpu_seconds"] - before["cpu_seconds"]
    intervals = (
        numpy.diff([frame[0] for frame in frames]) / 1e6 if len(frames) > 1 else numpy.zeros(1)
    )
    latencies = latencies_of(feeder.sent, frames)
    samples = [frame[1] for frame in frames]
    repeated = sum(
        1
        for previous, current in itertools.pairwise(samples)
        if current
        if current == previous
        if not bright(current)
    )

    utilization, power = sampler.device_over(start=start, end=end)
    process_utilization, process_memory = sampler.processes_over(set(pids), start=start, end=end)

    measured = {
        "fps": len(frames) / seconds,
        "interval_p50_ms": float(numpy.percentile(intervals, 50)),
        "interval_p99_ms": float(numpy.percentile(intervals, 99)),
        "repeated_frames": repeated,
        "latency_p50_ms": float(numpy.percentile(latencies, 50)) if latencies else None,
        "latency_p99_ms": float(numpy.percentile(latencies, 99)) if latencies else None,
        "cpu_percent": 100 * cpu / seconds,
        "cpu_ms_per_frame": 1000 * cpu / count,
        "switches_per_frame": (after["switches"] - before["switches"]) / count,
        "gpu_utilization_percent": utilization,
        "gpu_power_w": power,
        "gpu_process_sm_percent": process_utilization,
        "gpu_process_memory_mib": process_memory,
    }

    result.update(measured)
    result.update(memory_of(pids))


def frame_first_wait(consumer: Consumer, deadline: float, process: subprocess.Popen) -> int | None:
    assert consumer.thread.ident is not None
    assert math.isfinite(deadline)
    assert process.args[0] == "bwrap"

    while time.monotonic() < deadline:
        if process.poll() is not None:
            return None

        for when, samples in consumer.frames:
            if len(set(samples)) > 4:
                return when

        if consumer.error is not None:
            return None

        time.sleep(0.01)

    return None


def memory_of(pids: list[int]) -> dict[str, float]:
    assert min(pids, default=1) > 0

    pss = 0
    rss = 0
    peak = 0
    threads = 0

    for pid in pids:
        try:
            for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
                if line.startswith("Pss:"):
                    pss += int(line.split()[1])

            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                fields = line.split()

                if line.startswith("VmRSS:"):
                    rss += int(fields[1])
                elif line.startswith("VmHWM:"):
                    peak += int(fields[1])
                elif line.startswith("Threads:"):
                    threads += int(fields[1])
                else:
                    continue
        except (OSError, IndexError):
            continue

    return {
        "pss_mib": pss / 1024,
        "rss_mib": rss / 1024,
        "peak_rss_mib": peak / 1024,
        "threads": threads,
        "processes": len(pids),
    }


def numeric_of(text: str) -> float:
    assert len(text) > 0

    try:
        return float(text)
    except ValueError:
        return 0.0


def output_configure(descriptor: int, *, size: tuple[int, int], rate: int) -> tuple[int, int]:
    assert descriptor >= 0
    assert min(size) > 0
    assert rate > 0

    width, height = size
    buffer = bytearray(208)

    struct.pack_into("<I", buffer, 0, type_output)
    struct.pack_into(
        "<IIIIII",
        buffer,
        8,
        width,
        height,
        format_mjpeg,
        field_none,
        0,
        width * height * 2,
    )
    fcntl.ioctl(descriptor, request_format_set, buffer)

    granted = struct.unpack_from("<II", buffer, 8)

    parameters = bytearray(204)

    struct.pack_into("<IIIII", parameters, 0, type_output, 0, 0, 1, rate)
    fcntl.ioctl(descriptor, request_parameters_set, parameters)

    return granted


def percentile_text(value: float | None) -> str:
    if value is not None:
        assert math.isfinite(value)

    return "n/a" if value is None else f"{value:.1f}"


def producer_wait(path: Path, deadline: float, process: subprocess.Popen) -> float | None:
    assert path.parent == device_directory
    assert math.isfinite(deadline)
    assert process.args[0] == "bwrap"

    while time.monotonic() < deadline:
        if process.poll() is not None:
            return None

        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)

        try:
            _, capabilities = capability_of(descriptor)
        finally:
            os.close(descriptor)

        if capabilities & capability_capture:
            return time.monotonic()

        time.sleep(0.02)

    return None


def buffers_of(path: Path) -> int:
    assert path.parent == device_directory

    descriptor = os.open(path, os.O_RDWR)

    try:
        requested = struct.pack("<4I4B", buffers_requested, type_output, memory_mmap, 0, 0, 0, 0, 0)
        request = bytearray(requested)
        release = bytearray(struct.pack("<4I4B", 0, type_output, memory_mmap, 0, 0, 0, 0, 0))

        fcntl.ioctl(descriptor, request_buffers_request, request)
        fcntl.ioctl(descriptor, request_buffers_request, release)

        return struct.unpack_from("<I", request)[0]
    finally:
        os.close(descriptor)


def skips_of(granted: int) -> list[str]:
    assert granted >= 0

    if granted <= baseline_buffers:
        return []

    if not baseline_binary.exists():
        return []

    return [
        f"The baseline build was skipped: it maps only {baseline_buffers} camera buffers and "
        f"stops when a camera grants more, and {input_name} grants {granted}.",
    ]


def report_write(report: Report) -> None:
    assert len(report.results) + len(report.idle) > 0

    report_directory.mkdir(parents=True, exist_ok=True)

    stamp = time.strftime("%Y-%m-%d-%H%M", report.started)
    versions = versions_of(report.binary)

    machine = f"{versions['cpu']}, {versions['gpu']}, driver {versions['driver']}"
    builds = f"rigby ReleaseSafe {versions['rigby']}"
    clip = clip_path().name
    utilization, power = report.baseline

    lines = [
        f"# Benchmark of {time.strftime('%B %-d, %Y at %-I:%M %p %Z', report.started)}",
        "",
        f"- **Machine**: {machine}, Linux {versions['kernel']}.",
        f"- **Builds**: {builds}.",
        f"- **Input**: {clip} as MJPEG with two brightened frames each second, background blur.",
        f"- **GPU at idle**: {utilization:.0f}% utilization, {power:.1f} W before any run.",
        *(f"- **Note**: {note}" for note in report.notes),
        "",
        *table_of("Run", run_columns, report.results),
        "",
        "Idle is measured 15 seconds after a 10 second streaming session ends, so it includes",
        "whatever an application keeps from that session.",
        "",
        *table_of("Idle", idle_columns, report.idle),
    ]

    lines.extend(["", "## Log lines", ""])

    for result in report.results:
        lines.append(f"- **{result['label']}**: " + " / ".join(result.get("log", [])[-4:]))

    payload = {"results": report.results, "idle": report.idle, "versions": versions}

    (report_directory / f"{stamp}.md").write_text("\n".join(lines) + "\n")
    (report_directory / f"{stamp}.json").write_text(json.dumps(payload, indent=2))


def rigby_build() -> Path:
    prefix = state_directory / "release"

    _ = subprocess.run(
        ["zig", "build", "--release=safe", "--prefix", str(prefix)],
        cwd=root,
        check=True,
    )

    return prefix / "bin" / "rigby"


def rigby_configure(home: Path, run: Run) -> None:
    assert home.is_absolute()
    assert min(run.width, run.height) > 0

    directory = home / "config" / "rigby"

    directory.mkdir(parents=True, exist_ok=True)

    settings = (
        "[background]\n"
        'effect = "blur"\n'
        "\n"
        "[camera]\n"
        f'device = "{input_name}"\n'
        f"height = {run.height}\n"
        f'output = "{output_name}"\n'
        f"width = {run.width}\n"
        "\n"
        "[microphone]\n"
        "noise_removal = false\n"
    )

    (directory / "settings.toml").write_text(settings)


def samples_of(memory: mmap.mmap, *, width: int, height: int, stride: int) -> bytes:
    if len(memory) < height * stride:
        raise OSError("the device buffer is shorter than a frame")

    if stride < 2 * width:
        raise OSError("a row of the device buffer is shorter than its pixels")

    rows = [height * (2 * row + 1) // (2 * sample_grid) for row in range(sample_grid)]
    columns = [width * (2 * column + 1) // (2 * sample_grid) for column in range(sample_grid)]

    return bytes(memory[row * stride + column * 2] for row in rows for column in columns)


def switches_of(task: Path) -> int:
    assert task.parent.name == "task"

    prefixes = ("voluntary_ctxt_switches", "nonvoluntary_ctxt_switches")
    lines = (task / "status").read_text().splitlines()

    return sum(int(line.split()[1]) for line in lines if line.startswith(prefixes))


def table_of(title: str, columns: tuple, rows: list[dict]) -> list[str]:
    assert len(title) > 0
    assert len(columns) > 0
    assert all("label" in row for row in rows)

    headings = [title, *(heading for heading, _, _ in columns)]
    lines = ["| " + " | ".join(headings) + " |", "|" + "---|" * len(headings)]

    for row in rows:
        if "error" in row:
            lines.append(f"| {row['label']} | {row['error']} |" + "|" * (len(columns) - 1))

            continue

        cells = [cell_of(row.get(key), form) for _, key, form in columns]

        lines.append("| " + " | ".join([row["label"], *cells]) + " |")

    return lines


def cell_of(value: float | None, form: str) -> str:
    if value is not None:
        assert math.isfinite(value)

    assert form.startswith("{")

    return "n/a" if value is None else form.format(value)


def screenshot(display_name: str, path: Path) -> None:
    assert display_name.startswith(":")
    assert path.suffix == ".png"

    server = xlib_display.Display(display_name)

    try:
        window = server.screen().root
        geometry = window.get_geometry()
        raw = window.get_image(0, 0, geometry.width, geometry.height, X.ZPixmap, 0xFFFFFFFF)
        size = (geometry.width, geometry.height)

        Image.frombytes("RGB", size, raw.data, "raw", "BGRX").save(path)
    finally:
        server.close()


def stop(process: subprocess.Popen) -> None:
    assert process.args[0] == "bwrap"

    if process.poll() is not None:
        return

    os.killpg(process.pid, signal.SIGTERM)

    try:
        _ = process.wait(15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        _ = process.wait()


def tree_of(pid: int) -> list[int]:
    assert pid > 0

    children: dict[int, list[int]] = {}

    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue

        try:
            parent = int((entry / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue

        children.setdefault(parent, []).append(int(entry.name))

    tree = [pid]
    index = 0

    while index < len(tree):
        tree.extend(children.get(tree[index], []))
        index += 1

    return [member for member in tree if command_of(member) != "bwrap"]


def command_of(pid: int) -> str:
    assert pid > 0

    try:
        return Path(f"/proc/{pid}/comm").read_text().strip()
    except OSError:
        return ""


def versions_of(binary: Path) -> dict[str, str]:
    assert binary.name == "rigby"

    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True,
        check=True,
        text=True,
    )

    name, driver = [part.strip() for part in gpu.stdout.strip().split(",")]
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )

    return {
        "cpu": cpu,
        "driver": driver,
        "gpu": name,
        "kernel": platform.release(),
        "rigby": hashlib.sha256(binary.read_bytes()).hexdigest()[:12],
    }


if __name__ == "__main__":
    main()
