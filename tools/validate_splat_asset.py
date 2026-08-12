#!/usr/bin/env python3
"""Validate that a portable Gaussian PLY reloads like its PyTorch checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gsplat_renderer import render  # noqa: E402
from gsplat_trainer import GsplatTrainer, load_ply_to_splats  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--ply", type=Path, required=True)
    p.add_argument("--orbit_dir", type=Path, required=True)
    p.add_argument("--frames", default="0,16,32,48,64")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--output", type=Path)
    return p.parse_args()


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"
    checkpoint = GsplatTrainer.load_checkpoint(str(args.checkpoint.resolve()), device=device)
    portable = load_ply_to_splats(str(args.ply.resolve()), device=device)
    poses = np.load(args.orbit_dir.resolve() / "poses_c2w_cv.npy")
    intrinsics = np.load(args.orbit_dir.resolve() / "intrinsics.npy").tolist()
    indexes = [int(value) for value in args.frames.split(",") if value.strip()]
    scores = []
    with torch.inference_mode():
        for index in indexes:
            images = []
            for splats in (checkpoint, portable):
                rgb, _, _ = render(
                    splats=splats,
                    c2w=torch.tensor(poses[index], dtype=torch.float32, device=device),
                    intrinsics=intrinsics,
                    height=480,
                    width=832,
                    far_plane=200.0,
                )
                images.append(rgb.permute(1, 2, 0).cpu().numpy())
            scores.append(psnr(images[0], images[1]))
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "ply": str(args.ply.resolve()),
        "checkpoint_gaussians": int(checkpoint["means"].shape[0]),
        "ply_gaussians": int(portable["means"].shape[0]),
        "frames": indexes,
        "render_psnr_db": scores,
        "mean_render_psnr_db": float(np.mean(scores)),
        "passed": (checkpoint["means"].shape[0] == portable["means"].shape[0]
                   and min(scores) >= 45.0),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
