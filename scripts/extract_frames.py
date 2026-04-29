"""Extract RGB frames from an Intel RealSense D455 .bag recording into PNG.

The output layout matches what scripts/run_colmap.sh and configs/apps/colmap_3dgut.yaml
expect:

    data/{scene_name}/images/frame_0001.png
    data/{scene_name}/images/frame_0002.png
    ...

Frames are decimated by timestamp so the effective rate matches --fps regardless of
the recorded stream rate. The first --start-sec seconds are skipped (handheld captures
are usually blurry at the start) and at most --max-frames are written so the dataset
stays within the 12 GB VRAM budget on RTX 5070.

Usage:
    python scripts/extract_frames.py --bag captures/kitchen.bag --scene kitchen
    python scripts/extract_frames.py --bag captures/kitchen.bag --scene kitchen \\
        --fps 5 --max-frames 80 --start-sec 1.0
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2  # type: ignore[import-not-found]
import numpy as np

try:
    import pyrealsense2 as rs  # type: ignore[import-not-found]
except ImportError as exc:  # pragma: no cover - import guard
    sys.stderr.write(
        "ERROR: pyrealsense2 is not installed in the active environment.\n"
        "Activate the project venv and install it:\n"
        "  source .venv/bin/activate\n"
        "  uv pip install pyrealsense2 opencv-python\n"
    )
    raise SystemExit(1) from exc


@dataclass
class ExtractionStats:
    """Summary of one extraction run.

    Attributes:
        frames_seen: Total color frames pulled from the bag (before decimation).
        frames_written: Frames actually saved to disk after decimation/clipping.
        first_ts_ms: Wall-clock-style timestamp of the first frame seen, in
            milliseconds (RealSense reports HW timestamps).
        last_ts_ms: Timestamp of the last frame seen, in milliseconds.
        output_dir: Directory the PNGs were written to.
    """

    frames_seen: int = 0
    frames_written: int = 0
    first_ts_ms: float = math.nan
    last_ts_ms: float = math.nan
    output_dir: Path | None = None

    @property
    def duration_sec(self) -> float:
        """Recorded duration in seconds, or nan if no frames were seen."""
        if math.isnan(self.first_ts_ms) or math.isnan(self.last_ts_ms):
            return math.nan
        return (self.last_ts_ms - self.first_ts_ms) / 1000.0


def _resolve_output_dir(scene: str | None, explicit: Path | None, project_root: Path) -> Path:
    """Pick the output directory based on --scene or --out.

    Exactly one of `scene` or `explicit` must be provided.
    """
    if (scene is None) == (explicit is None):
        raise ValueError("Provide exactly one of --scene or --out.")
    if explicit is not None:
        return explicit
    assert scene is not None
    return project_root / "data" / scene / "images"


def _color_frame_to_bgr(frame: rs.video_frame) -> np.ndarray:
    """Convert a librealsense color frame to a BGR uint8 ndarray.

    D455 is configured to stream BGR8 below, so the underlying buffer matches what
    cv2.imwrite expects and no color reinterpretation is needed.
    """
    width = frame.get_width()
    height = frame.get_height()
    buf = np.asarray(frame.get_data(), dtype=np.uint8)
    return buf.reshape(height, width, 3)


def extract(
    bag_path: Path,
    output_dir: Path,
    target_fps: float,
    max_frames: int,
    start_sec: float,
    end_sec: float | None,
    overwrite: bool,
    png_compression: int,
) -> ExtractionStats:
    """Decode RGB frames from a .bag file and write decimated PNGs.

    Args:
        bag_path: Path to the RealSense .bag recording.
        output_dir: Directory to write `frame_NNNN.png` files into. Created if missing.
        target_fps: Desired frames-per-second after decimation.
        max_frames: Hard cap on number of frames written.
        start_sec: Skip frames whose timestamp is less than this offset from the
            first frame, in seconds.
        end_sec: If set, stop after this offset from the first frame, in seconds.
        overwrite: If False, refuse to write into a non-empty `output_dir`.
        png_compression: cv2 PNG compression level [0, 9]. 1 is a good speed/size tradeoff.

    Returns:
        Summary statistics for the run.

    Raises:
        FileNotFoundError: If `bag_path` does not exist.
        FileExistsError: If `output_dir` already contains PNGs and `overwrite` is False.
    """
    if not bag_path.is_file():
        raise FileNotFoundError(f"bag file not found: {bag_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_dir.glob("frame_*.png"))
    if existing and not overwrite:
        raise FileExistsError(
            f"{output_dir} already contains {len(existing)} PNG(s); pass --overwrite to replace."
        )
    for old in existing:
        old.unlink()

    pipeline = rs.pipeline()
    config = rs.config()
    # repeat_playback=False so wait_for_frames raises at EOF instead of looping forever.
    config.enable_device_from_file(str(bag_path), repeat_playback=False)
    # Ask only for color; we do not use depth for SfM.  Stream params (width/height/fps)
    # are taken from the recording, but the pixel format must be requested explicitly.
    config.enable_stream(rs.stream.color, rs.format.bgr8, 0)

    profile = pipeline.start(config)
    # set_real_time(False) drains the bag as fast as the consumer can keep up — without
    # this, the SDK paces playback at the original capture rate which would slow us down.
    playback = profile.get_device().as_playback()
    playback.set_real_time(False)

    target_interval_ms = 1000.0 / target_fps if target_fps > 0 else 0.0
    stats = ExtractionStats(output_dir=output_dir)
    last_saved_ts_ms = -math.inf
    capture_origin_ms: float | None = None

    try:
        while stats.frames_written < max_frames:
            try:
                frames = pipeline.wait_for_frames(timeout_ms=2000)
            except RuntimeError:
                # End-of-bag with repeat_playback=False surfaces as RuntimeError.
                break

            color = frames.get_color_frame()
            if not color:
                continue

            ts_ms = color.get_timestamp()
            stats.frames_seen += 1
            if math.isnan(stats.first_ts_ms):
                stats.first_ts_ms = ts_ms
            stats.last_ts_ms = ts_ms
            if capture_origin_ms is None:
                capture_origin_ms = ts_ms

            offset_sec = (ts_ms - capture_origin_ms) / 1000.0
            if offset_sec < start_sec:
                continue
            if end_sec is not None and offset_sec > end_sec:
                break
            if (ts_ms - last_saved_ts_ms) < target_interval_ms:
                continue

            image = _color_frame_to_bgr(color)
            out_path = output_dir / f"frame_{stats.frames_written + 1:04d}.png"
            ok = cv2.imwrite(
                str(out_path),
                image,
                [cv2.IMWRITE_PNG_COMPRESSION, png_compression],
            )
            if not ok:
                raise RuntimeError(f"cv2.imwrite failed for {out_path}")
            last_saved_ts_ms = ts_ms
            stats.frames_written += 1
    finally:
        pipeline.stop()

    return stats


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract decimated RGB frames from a RealSense .bag into PNG.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--bag",
        type=Path,
        required=True,
        help="Path to the RealSense .bag recording.",
    )
    out_group = parser.add_mutually_exclusive_group(required=True)
    out_group.add_argument(
        "--scene",
        type=str,
        help="Scene name; output goes to data/<scene>/images/.",
    )
    out_group.add_argument(
        "--out",
        type=Path,
        help="Explicit output directory (overrides --scene).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="Target output frames per second (decimated by timestamp).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=100,
        help="Hard cap on number of frames written (12GB VRAM friendly default).",
    )
    parser.add_argument(
        "--start-sec",
        type=float,
        default=0.0,
        help="Skip the first N seconds of the recording.",
    )
    parser.add_argument(
        "--end-sec",
        type=float,
        default=None,
        help="Stop after this many seconds from the start of the recording.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing frame_*.png in the output directory before writing.",
    )
    parser.add_argument(
        "--png-compression",
        type=int,
        default=1,
        choices=range(0, 10),
        metavar="[0-9]",
        help="PNG compression level (0=none, 9=max).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    project_root = Path(__file__).resolve().parent.parent
    try:
        output_dir = _resolve_output_dir(args.scene, args.out, project_root)
    except ValueError as exc:
        parser.error(str(exc))
        return 2  # parser.error exits, but mypy needs a return.

    if args.fps <= 0:
        parser.error("--fps must be positive")
    if args.max_frames <= 0:
        parser.error("--max-frames must be positive")

    print(f"bag         : {args.bag}")
    print(f"output      : {output_dir}")
    print(f"target fps  : {args.fps}")
    print(f"max frames  : {args.max_frames}")
    print(f"start/end s : {args.start_sec} / {args.end_sec}")

    try:
        stats = extract(
            bag_path=args.bag,
            output_dir=output_dir,
            target_fps=args.fps,
            max_frames=args.max_frames,
            start_sec=args.start_sec,
            end_sec=args.end_sec,
            overwrite=args.overwrite,
            png_compression=args.png_compression,
        )
    except (FileNotFoundError, FileExistsError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1

    print()
    print("=== extraction summary ===")
    print(f"frames seen     : {stats.frames_seen}")
    print(f"frames written  : {stats.frames_written}")
    print(f"recorded length : {stats.duration_sec:.2f} s")
    print(f"output dir      : {stats.output_dir}")
    if stats.frames_written == 0:
        sys.stderr.write("WARNING: no frames were written. Check --start-sec / --end-sec.\n")
        return 1
    print()
    print("Next: run COLMAP")
    print(f"  scripts/run_colmap.sh {args.scene or output_dir.parent.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
