#!/usr/bin/env python3
"""Warm-start a CMU 3DGS from Track-B repaired target views.

This is the 3D half of Render -> Fix -> Retrain.  It anchors the asset with the
six real reference images from a prepared Track-B scene, adds the repaired
target frames as pseudo observations at their known cameras, warm-starts from
the deliberately degraded splat, and saves both a gsplat checkpoint and a PLY.

The repaired predictions may be supplied either as a direct directory of PNGs
or as the ``infer_benchmark`` root that contains ``<scene_name>/*.png``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gsplat_renderer import render  # noqa: E402
from gsplat_trainer import (  # noqa: E402
    GsplatConfig,
    GsplatTrainer,
    TrainingDataset,
    save_splats_to_ply,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene_dir", type=Path, required=True,
                   help="leaf emitted by prepare_cmu_sparse_demo.py")
    p.add_argument("--pred_dir", type=Path, required=True,
                   help="Track-B PNG directory or infer_benchmark prediction root")
    p.add_argument("--degraded_checkpoint", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--iterations", type=int, default=3000)
    p.add_argument("--real_repeat", type=int, default=3,
                   help="repeat each real K-view anchor this many times")
    p.add_argument("--cap_max", type=int, default=200_000)
    p.add_argument("--far_plane", type=float, default=200.0)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=20260811)
    p.add_argument("--checkpoint", type=Path,
                   help="default: <output_dir>/refined_splats.pt")
    p.add_argument("--ply", type=Path,
                   help="default: <output_dir>/refined_splats.ply")
    p.add_argument("--no_ply", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_rgb(path: Path, size: Tuple[int, int]) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != size:
            image = image.resize(size, Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.uint8).copy()


def resolve_predictions(pred_root: Path, scene_name: str) -> Path:
    if list(pred_root.glob("*.png")):
        return pred_root
    nested = pred_root / scene_name
    if list(nested.glob("*.png")):
        return nested
    raise FileNotFoundError(
        f"no prediction PNGs directly under {pred_root} or {nested}")


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return float("inf") if mse == 0 else 10.0 * math.log10((255.0 ** 2) / mse)


def main() -> int:
    args = parse_args()
    if args.real_repeat < 1:
        raise ValueError("--real_repeat must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for gsplat retraining")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"

    scene = args.scene_dir.resolve()
    degraded_checkpoint = args.degraded_checkpoint.resolve()
    output_dir = args.output_dir.resolve()
    checkpoint = (args.checkpoint.resolve() if args.checkpoint else
                  output_dir / "refined_splats.pt")
    ply_path = args.ply.resolve() if args.ply else output_dir / "refined_splats.ply"
    predictions = resolve_predictions(args.pred_dir.resolve(), scene.name)
    if not degraded_checkpoint.is_file():
        raise FileNotFoundError(degraded_checkpoint)
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"output directory is not empty (pass --overwrite): {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    cameras = json.loads((scene / "cameras.json").read_text())
    target_cameras: Dict[str, Dict] = cameras["target_cameras"]
    ref_cameras: Dict[str, Dict] = cameras["ref_cameras"]
    target_keys = sorted(target_cameras, key=int)
    ref_keys = sorted(ref_cameras, key=int)
    if not target_keys or not ref_keys:
        raise RuntimeError("scene must contain both target and reference cameras")

    with Image.open(scene / "artifact_rgb" / f"{int(target_keys[0]):05d}.png") as first:
        width, height = first.size
    size = (width, height)

    images: List[np.ndarray] = []
    c2ws: List[np.ndarray] = []
    intrinsics: List[List[float]] = []
    # Repeating the real observations makes them stronger anchors than the
    # hallucination-prone repaired pseudo views under uniform random sampling.
    for _ in range(args.real_repeat):
        for key in ref_keys:
            camera = ref_cameras[key]
            images.append(load_rgb(scene / "ref_rgb" / f"{int(key):05d}.png", size))
            c2ws.append(np.asarray(camera["c2w"], dtype=np.float64))
            intrinsics.append([float(value) for value in camera["intrinsics"]])

    repaired_paths: Dict[str, Path] = {}
    for key in target_keys:
        path = predictions / f"{int(key):05d}.png"
        repaired_paths[key] = path
        camera = target_cameras[key]
        images.append(load_rgb(path, size))
        c2ws.append(np.asarray(camera["c2w"], dtype=np.float64))
        intrinsics.append([float(value) for value in camera["intrinsics"]])

    print(f"Retrain views: {len(ref_keys)} real x {args.real_repeat} repeats + "
          f"{len(target_keys)} Track-B repaired = {len(images)}")
    dataset = TrainingDataset(images, c2ws, intrinsics)
    degraded_splats = GsplatTrainer.load_checkpoint(str(degraded_checkpoint), device=device)
    config = GsplatConfig(
        iterations=args.iterations,
        cap_max=args.cap_max,
        far_plane=args.far_plane,
        device=device,
    )
    trainer = GsplatTrainer(config)
    refined_splats = trainer.train(dataset, warm_start_splats=degraded_splats)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    trainer.save_checkpoint(str(checkpoint), refined_splats)
    print(f"Saved refined splat checkpoint: {checkpoint}")
    ply_saved = False
    if not args.no_ply:
        try:
            ply_path.parent.mkdir(parents=True, exist_ok=True)
            save_splats_to_ply(refined_splats, str(ply_path))
            ply_saved = True
            print(f"Saved portable refined splat: {ply_path}")
        except ImportError as exc:
            print(f"WARNING: PLY export skipped ({exc}); .pt checkpoint is intact")

    rendered_dir = output_dir / "rendered_rgb"
    opacity_dir = output_dir / "opacity"
    if args.overwrite:
        for directory in (rendered_dir, opacity_dir):
            if directory.is_dir():
                shutil.rmtree(directory)
    rendered_dir.mkdir(parents=True, exist_ok=True)
    opacity_dir.mkdir(parents=True, exist_ok=True)
    frame_metrics = []
    with torch.inference_mode():
        for key in target_keys:
            index = int(key)
            camera = target_cameras[key]
            rgb, alpha, _ = render(
                splats=refined_splats,
                c2w=torch.tensor(camera["c2w"], dtype=torch.float32, device=device),
                intrinsics=[float(value) for value in camera["intrinsics"]],
                height=height,
                width=width,
                far_plane=args.far_plane,
            )
            rendered = (rgb.permute(1, 2, 0).cpu().numpy() * 255.0).clip(
                0, 255).astype(np.uint8)
            Image.fromarray(rendered).save(rendered_dir / f"{index:05d}.png")
            np.save(opacity_dir / f"{index:05d}.npy",
                    alpha.cpu().numpy().astype(np.float32))
            repaired = load_rgb(repaired_paths[key], size)
            item = {
                "frame": index,
                "psnr_to_repaired_pseudo": psnr(repaired, rendered),
                "mean_opacity": float(alpha.mean().item()),
            }
            gt_path = scene / "gt_rgb" / f"{index:05d}.png"
            if gt_path.is_file():
                gt = load_rgb(gt_path, size)
                item["psnr_to_real_heldout"] = psnr(gt, rendered)
                item["repaired_psnr_to_real_heldout"] = psnr(gt, repaired)
            frame_metrics.append(item)

    manifest = {
        "source_scene": str(scene),
        "trackb_predictions": str(predictions),
        "warm_start_checkpoint": str(degraded_checkpoint),
        "refined_checkpoint": str(checkpoint),
        "refined_ply": str(ply_path) if ply_saved else None,
        "iterations": args.iterations,
        "real_reference_views": len(ref_keys),
        "real_repeat": args.real_repeat,
        "repaired_pseudo_views": len(target_keys),
        "gaussians": int(refined_splats["means"].shape[0]),
        "rendered_rgb": str(rendered_dir),
        "frames": frame_metrics,
    }
    real_metrics = [item["psnr_to_real_heldout"] for item in frame_metrics
                    if "psnr_to_real_heldout" in item]
    if real_metrics:
        manifest["mean_refined_psnr_to_real_heldout"] = float(np.mean(real_metrics))
        manifest["mean_repaired_psnr_to_real_heldout"] = float(np.mean([
            item["repaired_psnr_to_real_heldout"] for item in frame_metrics
            if "repaired_psnr_to_real_heldout" in item
        ]))
    (output_dir / "asset_manifest.json").write_text(json.dumps(manifest, indent=2))
    if real_metrics:
        print(f"Refined target render PSNR vs real held-out frames: "
              f"{manifest['mean_refined_psnr_to_real_heldout']:.3f} dB")
    print(f"Asset manifest: {output_dir / 'asset_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
