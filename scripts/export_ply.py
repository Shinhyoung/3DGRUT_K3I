"""Export a trained 3DGRUT checkpoint to a 3DGS-format PLY file.

The PLY produced is the conventional Inria-3DGS layout: each Gaussian is one
"vertex" carrying position, scale, rotation (quaternion), opacity and spherical
harmonics coefficients. Compatible with SuperSplat, splatviz, gsplat-viewer
and most online .ply viewers.

GLB / OBJ export is intentionally not provided here: 3D Gaussians are not a
polygon mesh, so converting them to a triangle mesh is a separate problem
(Poisson reconstruction, marching cubes on volumetric density, etc.). See the
README of the project's `threedgrut.export` package for a USDZ-based AR path.

Usage:
    python scripts/export_ply.py \\
        --checkpoint runs/office_3dgut/<run>/ckpt_last.pt \\
        --out        runs/office_3dgut/<run>/office.ply
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from threedgrut.model.model import MixtureOfGaussians


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(str(args.checkpoint), weights_only=False)
    conf = checkpoint["config"]

    model = MixtureOfGaussians(conf)
    model.init_from_checkpoint(checkpoint, setup_optimizer=False)

    print(f"Exporting {model.positions.shape[0]:,} Gaussians to {args.out} ...")
    model.export_ply(str(args.out))

    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Done. File: {args.out}  size: {size_mb:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
