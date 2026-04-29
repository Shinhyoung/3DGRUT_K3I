"""Render every frame of a 3DGRUT-trained scene (no train/test holdout).

The stock `render.py` honours `dataset.test_split_interval=8` baked into the
checkpoint, so it only renders the validation split (~10 frames out of 80).
This wrapper loads the same checkpoint, sets `test_split_interval=0` (which
makes the colmap dataset use every image for both train and test), then runs
`Renderer.render_all()` to produce a full sequence — useful for assembling a
fly-through video that follows the original capture path.

Usage:
    python scripts/render_all.py \\
        --checkpoint runs/office_3dgut/<run>/ckpt_last.pt \\
        --out-dir    runs/office_3dgut/<run>/full_render_all
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from threedgrut.model.model import MixtureOfGaussians
from threedgrut.render import Renderer
from threedgrut.utils.misc import create_summary_writer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--path", type=str, default="", help="Override training data path.")
    args = parser.parse_args()

    checkpoint = torch.load(str(args.checkpoint), weights_only=False)
    conf = checkpoint["config"]

    # Force every frame into the test split.
    # NOTE: not using `test_split_interval=0` — the colmap dataset's "all images"
    # branch has an upstream bug (np.where on an int range silently drops index 0).
    # Setting interval=1 makes `idx % 1 == 0` true for every frame instead.
    conf.dataset.test_split_interval = 1

    if conf.render.method == "3dgrt":
        conf.render.particle_kernel_density_clamping = True
        conf.render.min_transmittance = 0.03
    conf.render.enable_kernel_timings = True

    object_name = Path(conf.path).stem
    writer, out_dir, _run_name = create_summary_writer(
        conf, object_name, str(args.out_dir), conf.experiment_name, use_wandb=False
    )

    model = MixtureOfGaussians(conf)
    model.init_from_checkpoint(checkpoint, setup_optimizer=False)
    model.build_acc()

    renderer = Renderer(
        model=model,
        conf=conf,
        global_step=checkpoint["global_step"],
        out_dir=out_dir,
        path=args.path,
        save_gt=True,
        writer=writer,
        compute_extra_metrics=True,
        post_processing=None,
    )
    renderer.render_all()
    print(f"\nDone. Frames written under {out_dir}/ours_{int(checkpoint['global_step'])}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
