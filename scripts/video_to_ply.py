"""End-to-end pipeline: MP4 video → 3D Gaussian Splatting PLY.

Stages:
    [1/6] Extract decimated PNG frames from the input video (cv2)
    [2/6] COLMAP SfM (SIMPLE_RADIAL by default — handles handheld lens distortion)
    [3/6] colmap image_undistorter → PINHOLE images + intrinsics
          (3DGRUT only supports PINHOLE / SIMPLE_PINHOLE / OPENCV_FISHEYE)
    [4/6] Auto-create images_<factor>/ for the training downsample factor
    [5/6] Train 3DGRUT (configs/apps/colmap_3dgut.yaml)
    [6/6] Export PLY (Inria-3DGS layout)

Each stage is idempotent: if its outputs already exist they are reused
silently. Pass --overwrite to redo, or --skip-<stage> to bypass a step
when resuming a partially-completed run.

Examples:
    # Full run from a phone clip
    python scripts/video_to_ply.py --video ~/clips/livingroom.mp4 --scene livingroom

    # Tune the decimation rate / coverage window
    python scripts/video_to_ply.py --video clip.mp4 --scene foo \\
        --fps 5 --max-frames 120 --start-sec 1.5 --end-sec 70

    # Resume after manual edits — skip everything done already
    python scripts/video_to_ply.py --video clip.mp4 --scene foo \\
        --skip-extract --skip-colmap

    # Force redo of every stage
    python scripts/video_to_ply.py --video clip.mp4 --scene foo --overwrite
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2  # type: ignore[import-not-found]


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class PipelineConfig:
    """All knobs surfaced via CLI. Path attributes are absolute."""

    video: Path
    scene: str
    fps: float
    max_frames: int
    start_sec: float
    end_sec: float | None
    downsample_factor: int
    iterations: int | None  # None = use config default (30000)
    camera_model: str
    threads: int
    overwrite: bool
    skip_extract: bool
    skip_colmap: bool
    skip_undistort: bool
    skip_downsample: bool
    skip_train: bool
    skip_export: bool

    @property
    def scene_dir(self) -> Path:
        return PROJECT_ROOT / "data" / self.scene

    @property
    def images_dir(self) -> Path:
        return self.scene_dir / "images"

    @property
    def images_ds_dir(self) -> Path:
        return self.scene_dir / f"images_{self.downsample_factor}"

    @property
    def sparse_dir(self) -> Path:
        return self.scene_dir / "sparse" / "0"

    @property
    def experiment_name(self) -> str:
        return f"{self.scene}_3dgut"


def _stage_banner(num: int, total: int, title: str) -> None:
    print()
    bar = f"=== [{num}/{total}] {title} "
    print(bar + "=" * max(0, 78 - len(bar)))


def _png_count(d: Path) -> int:
    return len(list(d.glob("frame_*.png"))) if d.is_dir() else 0


def extract_frames(cfg: PipelineConfig) -> Path:
    """Decode the video and write decimated PNG frames to data/<scene>/images/."""
    out_dir = cfg.images_dir
    if _png_count(out_dir) > 0 and not cfg.overwrite:
        print(f"  reuse existing  : {_png_count(out_dir)} PNGs in {out_dir}")
        return out_dir

    if not cfg.video.is_file():
        raise SystemExit(f"video not found: {cfg.video}")
    if out_dir.exists():
        for p in out_dir.glob("frame_*.png"):
            p.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(cfg.video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video (codec/path issue?): {cfg.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  source          : {src_w}x{src_h} @ {src_fps:.2f} fps, {src_count} frames")
    print(f"  target          : {cfg.fps} fps, max {cfg.max_frames}, "
          f"window [{cfg.start_sec:.1f}s, {cfg.end_sec if cfg.end_sec is not None else 'end'}s]")

    interval_sec = 1.0 / cfg.fps
    next_save_sec = cfg.start_sec
    frame_idx = -1
    written = 0
    while written < cfg.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        ts_sec = frame_idx / src_fps
        if ts_sec < cfg.start_sec:
            continue
        if cfg.end_sec is not None and ts_sec > cfg.end_sec:
            break
        if ts_sec < next_save_sec:
            continue
        out_path = out_dir / f"frame_{written + 1:04d}.png"
        if not cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise SystemExit(f"cv2.imwrite failed for {out_path}")
        written += 1
        next_save_sec += interval_sec
    cap.release()

    print(f"  wrote           : {written} frames -> {out_dir}")
    if written < 10:
        raise SystemExit(
            f"only {written} frames written. SfM needs ~30+ for reasonable reconstruction."
        )
    return out_dir


def run_colmap_sfm(cfg: PipelineConfig) -> Path:
    """Invoke run_colmap.sh; reuse outputs if cameras.bin already exists."""
    if (cfg.sparse_dir / "cameras.bin").exists() and not cfg.overwrite:
        print(f"  reuse existing  : {cfg.sparse_dir}/cameras.bin")
        return cfg.sparse_dir

    # Wipe any stale partial state so run_colmap.sh's sanity gates pass.
    db = cfg.scene_dir / "database.db"
    if db.exists():
        db.unlink()
    sp = cfg.scene_dir / "sparse"
    if sp.is_dir():
        shutil.rmtree(sp)

    env = {
        **dict(__import__("os").environ),
        "CAMERA_MODEL": cfg.camera_model,
        "USE_GPU": "0",
        "THREADS": str(cfg.threads),
    }
    cmd = ["bash", str(PROJECT_ROOT / "scripts" / "run_colmap.sh"), cfg.scene]
    print(f"  $ CAMERA_MODEL={cfg.camera_model} USE_GPU=0 THREADS={cfg.threads} {' '.join(cmd)}")
    rc = subprocess.run(cmd, env=env, cwd=PROJECT_ROOT).returncode
    if rc != 0:
        raise SystemExit(f"COLMAP exited with code {rc}.")
    if not (cfg.sparse_dir / "cameras.bin").exists():
        raise SystemExit(f"COLMAP did not produce {cfg.sparse_dir}/cameras.bin")
    return cfg.sparse_dir


def undistort(cfg: PipelineConfig) -> None:
    """Replace images/ + sparse/0/ with PINHOLE-undistorted versions.

    3DGRUT only consumes PINHOLE / SIMPLE_PINHOLE / OPENCV_FISHEYE intrinsics,
    so any other COLMAP camera model has to go through image_undistorter first.
    Idempotent: detects PINHOLE intrinsics in the existing sparse/0/ and skips.
    """
    cameras_bin = cfg.sparse_dir / "cameras.bin"
    if cameras_bin.exists() and not cfg.overwrite:
        # Probe the camera model — if already PINHOLE, undistortion is a no-op.
        existing_model = _read_first_camera_model(cameras_bin)
        if existing_model in {"PINHOLE", "SIMPLE_PINHOLE"}:
            print(f"  already PINHOLE : sparse/0/cameras.bin uses {existing_model}, skipping")
            return

    dense_dir = cfg.scene_dir / "_undistort_tmp"
    if dense_dir.exists():
        shutil.rmtree(dense_dir)

    cmd = [
        "colmap", "image_undistorter",
        "--image_path", str(cfg.images_dir),
        "--input_path", str(cfg.sparse_dir),
        "--output_path", str(dense_dir),
        "--output_type", "COLMAP",
    ]
    print(f"  $ {' '.join(cmd)}")
    rc = subprocess.run(cmd, cwd=PROJECT_ROOT).returncode
    if rc != 0:
        raise SystemExit(f"colmap image_undistorter failed (exit {rc}).")

    # Replace images/ with undistorted version.
    if cfg.images_dir.exists():
        shutil.rmtree(cfg.images_dir)
    shutil.move(str(dense_dir / "images"), str(cfg.images_dir))

    # Replace sparse/0/ — image_undistorter writes flat sparse/, so rewrap into 0/.
    if cfg.sparse_dir.exists():
        shutil.rmtree(cfg.sparse_dir)
    cfg.sparse_dir.mkdir(parents=True, exist_ok=True)
    for f in (dense_dir / "sparse").iterdir():
        shutil.move(str(f), str(cfg.sparse_dir / f.name))

    shutil.rmtree(dense_dir)
    print(f"  rewrote         : {cfg.images_dir} (undistorted), {cfg.sparse_dir} (PINHOLE)")


def _read_first_camera_model(cameras_bin: Path) -> str:
    """Return the COLMAP camera model name of camera_id=1.

    Uses 3DGRUT's own COLMAP loader so we stay consistent with what training reads.
    """
    sys.path.insert(0, str(PROJECT_ROOT))
    try:
        from threedgrut.datasets.utils import read_colmap_intrinsics_binary
    finally:
        sys.path.pop(0)
    cams = read_colmap_intrinsics_binary(str(cameras_bin))
    if not cams:
        return ""
    # cams may be dict {camera_id: Camera} or list — handle both.
    first = next(iter(cams.values())) if isinstance(cams, dict) else cams[0]
    return first.model


def downsample(cfg: PipelineConfig) -> Path:
    """Build images_<factor>/ from images/. No-op when factor=1."""
    if cfg.downsample_factor == 1:
        print("  downsample_factor=1, skipping images_N/ creation")
        return cfg.images_dir
    if _png_count(cfg.images_ds_dir) > 0 and not cfg.overwrite:
        print(f"  reuse existing  : {_png_count(cfg.images_ds_dir)} PNGs in {cfg.images_ds_dir}")
        return cfg.images_ds_dir
    if cfg.images_ds_dir.exists():
        for p in cfg.images_ds_dir.glob("frame_*.png"):
            p.unlink()
    cfg.images_ds_dir.mkdir(parents=True, exist_ok=True)

    pngs = sorted(cfg.images_dir.glob("frame_*.png"))
    if not pngs:
        # image_undistorter sometimes emits .JPG instead of .png — handle both.
        pngs = sorted(cfg.images_dir.iterdir())
    factor = cfg.downsample_factor
    for p in pngs:
        if not p.is_file():
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        small = cv2.resize(img, (w // factor, h // factor), interpolation=cv2.INTER_AREA)
        # Always write PNG (3DGRUT expects .png); rename .JPG sources accordingly.
        out_name = p.stem + ".png"
        cv2.imwrite(
            str(cfg.images_ds_dir / out_name),
            small,
            [cv2.IMWRITE_PNG_COMPRESSION, 1],
        )
    print(f"  wrote           : {_png_count(cfg.images_ds_dir)} frames -> {cfg.images_ds_dir}")
    return cfg.images_ds_dir


def train(cfg: PipelineConfig) -> Path:
    """Run train.py and return the resulting ckpt_last.pt path."""
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "train.py"),
        "--config-name", "apps/colmap_3dgut.yaml",
        f"path=./data/{cfg.scene}",
        "out_dir=runs",
        f"experiment_name={cfg.experiment_name}",
        f"dataset.downsample_factor={cfg.downsample_factor}",
    ]
    if cfg.iterations is not None:
        cmd.append(f"n_iterations={cfg.iterations}")
    print(f"  $ {' '.join(cmd)}")
    rc = subprocess.run(cmd, cwd=PROJECT_ROOT).returncode
    if rc != 0:
        raise SystemExit(f"training exited with code {rc}.")
    ckpt = _latest_ckpt(cfg)
    if ckpt is None:
        raise SystemExit(f"could not locate ckpt_last.pt under runs/{cfg.experiment_name}/")
    print(f"  ckpt            : {ckpt}")
    return ckpt


def _latest_ckpt(cfg: PipelineConfig) -> Path | None:
    exp_dir = PROJECT_ROOT / "runs" / cfg.experiment_name
    if not exp_dir.is_dir():
        return None
    candidates = sorted(exp_dir.glob("*/ckpt_last.pt"), key=lambda p: p.stat().st_mtime)
    return candidates[-1] if candidates else None


def export_ply(cfg: PipelineConfig, ckpt: Path) -> Path:
    """Invoke scripts/export_ply.py and return the produced .ply path."""
    out = ckpt.parent / f"{cfg.scene}.ply"
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "export_ply.py"),
        "--checkpoint", str(ckpt),
        "--out", str(out),
    ]
    print(f"  $ {' '.join(cmd)}")
    rc = subprocess.run(cmd, cwd=PROJECT_ROOT).returncode
    if rc != 0:
        raise SystemExit(f"export_ply.py exited with code {rc}.")
    if not out.is_file():
        raise SystemExit(f"PLY not produced at {out}")
    print(f"  ply             : {out} ({out.stat().st_size / (1024 * 1024):.1f} MB)")
    return out


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MP4 video -> 3D Gaussian Splatting PLY end-to-end pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--video", type=Path, required=True, help="Input video file (mp4/mov/avi).")
    parser.add_argument("--scene", required=True, help="Scene name; outputs go to data/<scene>/ and runs/<scene>_3dgut/.")
    parser.add_argument("--fps", type=float, default=5.0, help="Target frame rate after decimation.")
    parser.add_argument("--max-frames", type=int, default=120, help="Hard cap on number of frames extracted.")
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--end-sec", type=float, default=None)
    parser.add_argument("--downsample-factor", type=int, default=2,
                        help="Training downsample factor (1=full-res, 2=half, 4=quarter).")
    parser.add_argument("--iterations", type=int, default=None,
                        help="Total training iterations (default uses config 30000). Pass 7000 for a fast run.")
    parser.add_argument("--camera-model", default="SIMPLE_RADIAL",
                        choices=["PINHOLE", "SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV"],
                        help="COLMAP SfM camera model. Non-PINHOLE models go through image_undistorter.")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for COLMAP (0=auto/nproc).")
    parser.add_argument("--overwrite", action="store_true", help="Re-run every stage even if outputs exist.")
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--skip-colmap", action="store_true")
    parser.add_argument("--skip-undistort", action="store_true",
                        help="Skip image_undistorter (only if you know the model is already PINHOLE).")
    parser.add_argument("--skip-downsample", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.fps <= 0:
        parser.error("--fps must be positive")
    if args.max_frames <= 0:
        parser.error("--max-frames must be positive")

    threads = args.threads if args.threads > 0 else max(1, (__import__("os").cpu_count() or 1))
    cfg = PipelineConfig(
        video=args.video.resolve(),
        scene=args.scene,
        fps=args.fps,
        max_frames=args.max_frames,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        downsample_factor=args.downsample_factor,
        iterations=args.iterations,
        camera_model=args.camera_model,
        threads=threads,
        overwrite=args.overwrite,
        skip_extract=args.skip_extract,
        skip_colmap=args.skip_colmap,
        skip_undistort=args.skip_undistort,
        skip_downsample=args.skip_downsample,
        skip_train=args.skip_train,
        skip_export=args.skip_export,
    )

    timings: dict[str, float] = {}
    ckpt: Path | None = None
    ply: Path | None = None

    if not cfg.skip_extract:
        _stage_banner(1, 6, "Extract frames from video")
        t0 = time.monotonic()
        extract_frames(cfg)
        timings["extract"] = time.monotonic() - t0

    if not cfg.skip_colmap:
        _stage_banner(2, 6, "COLMAP SfM")
        t0 = time.monotonic()
        run_colmap_sfm(cfg)
        timings["colmap"] = time.monotonic() - t0

    if not cfg.skip_undistort:
        _stage_banner(3, 6, "Undistort to PINHOLE")
        t0 = time.monotonic()
        undistort(cfg)
        timings["undistort"] = time.monotonic() - t0

    if not cfg.skip_downsample:
        _stage_banner(4, 6, f"Downsample to images_{cfg.downsample_factor}/")
        t0 = time.monotonic()
        downsample(cfg)
        timings["downsample"] = time.monotonic() - t0

    if not cfg.skip_train:
        _stage_banner(5, 6, "Train 3DGRUT")
        t0 = time.monotonic()
        ckpt = train(cfg)
        timings["train"] = time.monotonic() - t0
    else:
        ckpt = _latest_ckpt(cfg)

    if not cfg.skip_export:
        _stage_banner(6, 6, "Export PLY")
        if ckpt is None:
            raise SystemExit("no checkpoint to export. Did training run?")
        t0 = time.monotonic()
        ply = export_ply(cfg, ckpt)
        timings["export"] = time.monotonic() - t0

    print()
    print("=== Pipeline complete ===")
    for stage, elapsed in timings.items():
        print(f"  {stage:11s} : {elapsed:7.2f} s")
    if timings:
        print(f"  {'total':11s} : {sum(timings.values()):7.2f} s")
    if ply is not None:
        print(f"\nFinal PLY: {ply}")
        print("View it by dragging into https://playcanvas.com/supersplat/editor")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
