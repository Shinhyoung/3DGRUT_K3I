"""Record an Intel RealSense D455 .bag with locked exposure / white balance.

Why a custom recorder instead of Intel RealSense Viewer:
- Reproducible exposure: auto-exposure runs for --warmup-sec, the converged
  values are read off the sensor, then locked before recording starts. SfM
  matching is fragile when exposure or white-balance drifts mid-capture, so
  every frame in the .bag uses the same intrinsics.
- Scriptable for repeat captures / timed shots.
- RGB-only by default. The COLMAP pipeline does not consume depth, and
  omitting it roughly halves the .bag size.

The script can run anywhere pyrealsense2 + a connected D455 are available:
either Windows native, or WSL2 with usbipd-win USB passthrough.

Examples:
    # 60s capture, AE warm-up + auto-lock, RGB only
    python scripts/record_bag.py --bag captures/kitchen.bag --duration 60

    # Manual exposure (us) + gain, no warm-up needed
    python scripts/record_bag.py --bag captures/kitchen.bag --duration 30 \\
        --exposure 200 --gain 64

    # Include depth stream as well
    python scripts/record_bag.py --bag captures/kitchen.bag --with-depth

    # Just enumerate connected RealSense devices
    python scripts/record_bag.py --list-devices
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path

try:
    import pyrealsense2 as rs  # type: ignore[import-not-found]
except ImportError as exc:  # pragma: no cover - import guard
    sys.stderr.write(
        "ERROR: pyrealsense2 is not installed in the active environment.\n"
        "Activate the project venv and install it:\n"
        "  source .venv/bin/activate\n"
        "  uv pip install pyrealsense2\n"
    )
    raise SystemExit(1) from exc


COLOR_SENSOR_NAME = "RGB Camera"


@dataclass
class CaptureConfig:
    """Recording configuration.

    Attributes:
        bag_path: Output .bag file path. Parent directory is auto-created.
        duration_sec: Length of recording, in seconds.
        width: Color stream width.
        height: Color stream height.
        fps: Color stream frames per second.
        with_depth: If True, also stream depth at the same resolution as color
            (clamped to the depth sensor's native range).
        warmup_sec: Seconds to let auto-exposure / auto-white-balance run before
            reading and locking the values. Ignored if `exposure_us` is set or
            `--no-lock` is passed.
        lock_after_warmup: If True, AE/AWB are turned off after warmup_sec and
            their last values pinned. If False, AE/AWB remain on during recording.
        exposure_us: Manual exposure in microseconds. When set, AE is forced off
            and warmup is skipped.
        gain: Manual color gain (0..128 typical for D455).
        white_balance_k: Manual white-balance color temperature in Kelvin. When
            set, AWB is forced off.
        ae_bias: Bias applied to the AE setpoint via the sensor's `brightness`
            option (typical range -64..+64). Negative values make AE pick darker
            exposures (useful when default AE saturates highlights). Applied
            before warmup so AE converges to the new target.
        countdown_sec: Pre-recording countdown shown on stdout, for hand setup.
        overwrite: If False, refuse to start when `bag_path` already exists.
    """

    bag_path: Path
    duration_sec: float
    width: int
    height: int
    fps: int
    with_depth: bool
    warmup_sec: float
    lock_after_warmup: bool
    exposure_us: int | None
    gain: int | None
    white_balance_k: int | None
    ae_bias: int
    countdown_sec: float
    overwrite: bool


def list_devices() -> int:
    """Print the connected RealSense devices and return an exit code."""
    devices = rs.context().query_devices()
    if len(devices) == 0:
        sys.stderr.write("No RealSense devices found.\n")
        return 1
    for i, dev in enumerate(devices):
        name = dev.get_info(rs.camera_info.name)
        serial = dev.get_info(rs.camera_info.serial_number)
        firmware = dev.get_info(rs.camera_info.firmware_version)
        product_line = dev.get_info(rs.camera_info.product_line)
        print(f"[{i}] {name}  product_line={product_line}  S/N={serial}  FW={firmware}")
    return 0


def _select_device() -> rs.device:
    """Return the first connected RealSense device, or raise."""
    devices = rs.context().query_devices()
    if len(devices) == 0:
        raise RuntimeError(
            "No RealSense devices found. Verify the D455 is on a USB 3 port and "
            "visible in the Intel RealSense Viewer first."
        )
    return devices[0]


def _color_sensor(device: rs.device) -> rs.sensor:
    """Find the RGB sensor on the device. Raises if not present."""
    for sensor in device.query_sensors():
        if sensor.get_info(rs.camera_info.name) == COLOR_SENSOR_NAME:
            return sensor
    raise RuntimeError(f"{COLOR_SENSOR_NAME!r} not found on device.")


def _safe_set_option(sensor: rs.sensor, opt: rs.option, value: float) -> bool:
    """Set a sensor option only if supported and writable. Returns success."""
    if not sensor.supports(opt):
        return False
    if sensor.is_option_read_only(opt):
        return False
    sensor.set_option(opt, value)
    return True


def _warmup_and_lock(cfg: CaptureConfig, device: rs.device) -> dict[str, float]:
    """Stream briefly with AE/AWB on, then read and pin the converged values.

    A separate pipeline (no recording) is used so the warm-up frames never
    enter the .bag. The locked values persist on the sensor across the pipeline
    restart, so the recording pipeline starts already-locked.
    """
    color = _color_sensor(device)

    # Bias the AE setpoint BEFORE turning AE on so convergence aims at the new target.
    if cfg.ae_bias != 0:
        _safe_set_option(color, rs.option.brightness, float(cfg.ae_bias))

    # Enable AE/AWB so they actually converge during warm-up.
    _safe_set_option(color, rs.option.enable_auto_exposure, 1.0)
    _safe_set_option(color, rs.option.enable_auto_white_balance, 1.0)

    p = rs.pipeline()
    c = rs.config()
    c.enable_stream(rs.stream.color, cfg.width, cfg.height, rs.format.bgr8, cfg.fps)
    p.start(c)
    try:
        deadline = time.monotonic() + cfg.warmup_sec
        while time.monotonic() < deadline:
            # Drain frames so AE has data to converge on.
            p.wait_for_frames(timeout_ms=2000)
    finally:
        p.stop()

    locked: dict[str, float] = {}
    # Read converged values from the sensor (still valid after pipeline.stop()).
    if color.supports(rs.option.exposure):
        exposure = color.get_option(rs.option.exposure)
        _safe_set_option(color, rs.option.enable_auto_exposure, 0.0)
        _safe_set_option(color, rs.option.exposure, exposure)
        locked["exposure_us"] = exposure
    if color.supports(rs.option.gain):
        gain = color.get_option(rs.option.gain)
        _safe_set_option(color, rs.option.gain, gain)
        locked["gain"] = gain
    if color.supports(rs.option.white_balance):
        wb = color.get_option(rs.option.white_balance)
        _safe_set_option(color, rs.option.enable_auto_white_balance, 0.0)
        _safe_set_option(color, rs.option.white_balance, wb)
        locked["white_balance_k"] = wb
    return locked


def _apply_manual_settings(cfg: CaptureConfig, device: rs.device) -> dict[str, float]:
    """Apply user-specified exposure / gain / WB and return what was applied."""
    color = _color_sensor(device)
    applied: dict[str, float] = {}

    if cfg.exposure_us is not None:
        _safe_set_option(color, rs.option.enable_auto_exposure, 0.0)
        if _safe_set_option(color, rs.option.exposure, float(cfg.exposure_us)):
            applied["exposure_us"] = float(cfg.exposure_us)
    if cfg.gain is not None:
        if _safe_set_option(color, rs.option.gain, float(cfg.gain)):
            applied["gain"] = float(cfg.gain)
    if cfg.white_balance_k is not None:
        _safe_set_option(color, rs.option.enable_auto_white_balance, 0.0)
        if _safe_set_option(color, rs.option.white_balance, float(cfg.white_balance_k)):
            applied["white_balance_k"] = float(cfg.white_balance_k)
    return applied


def _countdown(seconds: float) -> None:
    """Print a one-line countdown that overwrites itself."""
    if seconds <= 0:
        return
    end = time.monotonic() + seconds
    while True:
        remaining = end - time.monotonic()
        if remaining <= 0:
            break
        sys.stdout.write(f"\rStarting in {remaining:4.1f}s ... ")
        sys.stdout.flush()
        time.sleep(min(0.1, remaining))
    sys.stdout.write("\rRecording now.            \n")
    sys.stdout.flush()


def record(cfg: CaptureConfig) -> int:
    """Run the recording with the given configuration. Returns shell exit code."""
    if cfg.bag_path.exists() and not cfg.overwrite:
        sys.stderr.write(
            f"ERROR: {cfg.bag_path} already exists. Pass --overwrite to replace it.\n"
        )
        return 1
    cfg.bag_path.parent.mkdir(parents=True, exist_ok=True)

    device = _select_device()
    name = device.get_info(rs.camera_info.name)
    serial = device.get_info(rs.camera_info.serial_number)
    print(f"Using device : {name} (S/N {serial})")

    # Stage 1: settle exposure / white balance.
    if cfg.exposure_us is not None or cfg.gain is not None or cfg.white_balance_k is not None:
        # Any explicit override skips the warm-up entirely.
        applied = _apply_manual_settings(cfg, device)
        print(f"Manual sensor settings applied: {applied or '(none)'}")
    elif cfg.lock_after_warmup:
        print(f"Warming up auto-exposure for {cfg.warmup_sec:.1f}s, then locking ...")
        locked = _warmup_and_lock(cfg, device)
        print(f"Locked to             : {locked}")
    else:
        print("Auto-exposure left ON (--no-lock). Quality may drift mid-capture.")

    # Stage 2: build the recording pipeline.
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, cfg.width, cfg.height, rs.format.bgr8, cfg.fps)
    if cfg.with_depth:
        config.enable_stream(rs.stream.depth, cfg.width, cfg.height, rs.format.z16, cfg.fps)
    config.enable_record_to_file(str(cfg.bag_path))

    print("Recording config:")
    print(f"  bag         : {cfg.bag_path}")
    print(f"  duration    : {cfg.duration_sec:.1f} s")
    print(f"  resolution  : {cfg.width}x{cfg.height} @ {cfg.fps} fps")
    print(f"  streams     : color{' + depth' if cfg.with_depth else ''}")

    _countdown(cfg.countdown_sec)

    pipeline.start(config)
    stop_requested = {"value": False}

    def _on_signal(_sig: int, _frame: object) -> None:
        stop_requested["value"] = True

    prev_handler = signal.signal(signal.SIGINT, _on_signal)
    start = time.monotonic()
    frame_count = 0
    try:
        while True:
            elapsed = time.monotonic() - start
            if elapsed >= cfg.duration_sec or stop_requested["value"]:
                break
            try:
                frames = pipeline.wait_for_frames(timeout_ms=2000)
            except RuntimeError:
                # Frame timeout: the device dropped out. Bail rather than spin.
                sys.stderr.write("\nERROR: frame timeout from device. Aborting.\n")
                return 2
            frame_count += 1
            if frame_count % cfg.fps == 0:
                sys.stdout.write(
                    f"\rRecording: {elapsed:5.1f}s / {cfg.duration_sec:.1f}s "
                    f"frames={frame_count}"
                )
                sys.stdout.flush()
    finally:
        pipeline.stop()
        signal.signal(signal.SIGINT, prev_handler)

    elapsed = time.monotonic() - start
    sys.stdout.write("\n")
    print("=== capture summary ===")
    print(f"  elapsed     : {elapsed:.2f} s")
    print(f"  frames      : {frame_count}")
    print(f"  bag size    : {cfg.bag_path.stat().st_size / (1024 * 1024):.1f} MB")
    print(f"  bag path    : {cfg.bag_path}")
    if stop_requested["value"]:
        print("  (stopped early by Ctrl-C)")

    print("\nNext: extract frames")
    print(f"  python scripts/extract_frames.py --bag {cfg.bag_path} --scene <scene_name>")
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record a stable .bag from a RealSense D455 for SfM/3DGRUT.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--bag",
        type=Path,
        help="Output .bag file path (required unless --list-devices).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
        help="Recording duration in seconds.",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--with-depth",
        action="store_true",
        help="Also stream depth (default: RGB only).",
    )
    parser.add_argument(
        "--warmup-sec",
        type=float,
        default=2.0,
        help="Seconds to let auto-exposure converge before locking.",
    )
    parser.add_argument(
        "--no-lock",
        action="store_true",
        help="Skip auto-lock; leave AE/AWB on during recording (not recommended).",
    )
    parser.add_argument(
        "--exposure",
        type=int,
        default=None,
        help="Manual exposure in microseconds. Skips warm-up and forces AE off.",
    )
    parser.add_argument(
        "--gain",
        type=int,
        default=None,
        help="Manual color gain (0..128 typical for D455).",
    )
    parser.add_argument(
        "--white-balance",
        type=int,
        default=None,
        help="Manual white-balance color temperature in Kelvin. Forces AWB off.",
    )
    parser.add_argument(
        "--ae-bias",
        type=int,
        default=0,
        help="Bias AE setpoint (-64..+64). Negative values pick darker exposures.",
    )
    parser.add_argument(
        "--countdown-sec",
        type=float,
        default=3.0,
        help="Countdown shown before recording starts (set 0 to skip).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output .bag if it already exists.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List connected RealSense devices and exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_devices:
        return list_devices()

    if args.bag is None:
        parser.error("--bag is required (or pass --list-devices)")
        return 2  # parser.error exits, but mypy needs a return.
    if args.duration <= 0:
        parser.error("--duration must be positive")
    if args.warmup_sec < 0:
        parser.error("--warmup-sec must be non-negative")

    cfg = CaptureConfig(
        bag_path=args.bag.with_suffix(".bag") if args.bag.suffix == "" else args.bag,
        duration_sec=args.duration,
        width=args.width,
        height=args.height,
        fps=args.fps,
        with_depth=args.with_depth,
        warmup_sec=args.warmup_sec,
        lock_after_warmup=not args.no_lock,
        exposure_us=args.exposure,
        gain=args.gain,
        white_balance_k=args.white_balance,
        ae_bias=args.ae_bias,
        countdown_sec=args.countdown_sec,
        overwrite=args.overwrite,
    )
    try:
        return record(cfg)
    except RuntimeError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
