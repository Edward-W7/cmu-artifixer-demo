#!/usr/bin/env python3
"""Retrain a CMU Gaussian asset from real anchors plus repaired orbit views."""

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
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from artifixer.metric_alignment import (  # noqa: E402
    qvec_to_so3,
    read_colmap_extrinsics_binary,
    read_colmap_intrinsics_binary,
)
from gsplat_renderer import render  # noqa: E402
from gsplat_trainer import (  # noqa: E402
    GsplatConfig,
    GsplatTrainer,
    TrainingDataset,
    save_splats_to_ply,
)


WIDTH = 832
HEIGHT = 480


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--orbit_dir", type=Path, required=True)
    p.add_argument("--repaired_dir", type=Path, required=True)
    p.add_argument("--warm_start", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--real_scene", type=Path,
                        help="scene leaf whose ref_rgb/ref_cameras are real anchors")
    source.add_argument("--colmap_dir", type=Path,
                        help="use registered COLMAP images as real anchors")
    p.add_argument("--image_dir", type=Path,
                   help="required with --colmap_dir")
    p.add_argument("--real_stride", type=int, default=1)
    p.add_argument("--real_repeat", type=int, default=1)
    p.add_argument("--pseudo_stride", type=int, default=1)
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--cap_max", type=int, default=350_000)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--far_plane", type=float, default=200.0)
    p.add_argument("--seed", type=int, default=20260811)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def c2w_cv(image) -> np.ndarray:
    r_w2c = qvec_to_so3(image.qvec)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = r_w2c.T
    out[:3, 3] = -r_w2c.T @ image.tvec
    return out


def camera_intrinsics(camera) -> Tuple[float, float, float, float]:
    params = np.asarray(camera.params, dtype=np.float64)
    if camera.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        return float(params[0]), float(params[0]), float(params[1]), float(params[2])
    return tuple(map(float, params[:4]))


def crop_box(width: int, height: int) -> Tuple[int, int, int, int]:
    target_aspect = WIDTH / HEIGHT
    if width / height >= target_aspect:
        crop_h, crop_w = height, round(height * target_aspect)
    else:
        crop_w, crop_h = width, round(width / target_aspect)
    left, top = (width - crop_w) // 2, (height - crop_h) // 2
    return left, top, left + crop_w, top + crop_h


def transformed_intrinsics(camera) -> List[float]:
    fx, fy, cx, cy = camera_intrinsics(camera)
    left, top, right, bottom = crop_box(camera.width, camera.height)
    return [fx * WIDTH / (right - left), fy * HEIGHT / (bottom - top),
            (cx - left) * WIDTH / (right - left),
            (cy - top) * HEIGHT / (bottom - top)]


def load_crop(path: Path, camera) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("RGB").crop(crop_box(camera.width, camera.height))
        image = image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.uint8).copy()


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != (WIDTH, HEIGHT):
            image = image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.uint8).copy()


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return float("inf") if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def contact_sheet(orbit_rgb: Path, repaired_rgb: Path, retrained_rgb: Path,
                  output: Path, count: int) -> None:
    indexes = np.linspace(0, count - 1, 10, dtype=int).tolist()
    thumb_w, thumb_h = 332, 192
    label_w, label_h = 92, 24
    canvas = Image.new("RGB", (label_w + thumb_w * 5,
                               2 * (label_h + thumb_h * 3)), "white")
    draw = ImageDraw.Draw(canvas)
    for slot, index in enumerate(indexes):
        block, col = divmod(slot, 5)
        base_y = block * (label_h + thumb_h * 3)
        x = label_w + col * thumb_w
        draw.text((x + 5, base_y + 5), f"frame {index:02d}", fill="black")
        sources = (orbit_rgb / f"{index:05d}.png",
                   repaired_rgb / f"{index:05d}.png",
                   retrained_rgb / f"{index:05d}.png")
        for row, source in enumerate(sources):
            frame = Image.open(source).convert("RGB")
            frame = frame.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            canvas.paste(frame, (x, base_y + label_h + row * thumb_h))
        if col == 0:
            for row, label in enumerate(("input", "2D repair", "3D repair")):
                draw.text((5, base_y + label_h + row * thumb_h + 8), label,
                          fill="black")
    canvas.save(output)


def real_from_scene(scene: Path, stride: int) -> Tuple[List[np.ndarray], List[np.ndarray],
                                                       List[List[float]], List[str]]:
    cameras = json.loads((scene / "cameras.json").read_text())["ref_cameras"]
    keys = sorted(cameras, key=int)[::stride]
    images, poses, intrinsics, names = [], [], [], []
    for key in keys:
        images.append(load_rgb(scene / "ref_rgb" / f"{int(key):05d}.png"))
        poses.append(np.asarray(cameras[key]["c2w"], dtype=np.float64))
        intrinsics.append(list(map(float, cameras[key]["intrinsics"])))
        names.append(cameras[key].get("source_name", f"ref/{key}"))
    return images, poses, intrinsics, names


def real_from_colmap(model: Path, image_root: Path, stride: int):
    images = read_colmap_extrinsics_binary(model / "images.bin")
    cameras = read_colmap_intrinsics_binary(model / "cameras.bin")
    images = sorted(images, key=lambda image: image.name)[::stride]
    arrays, poses, intrinsics, names = [], [], [], []
    for image in images:
        camera = cameras[image.camera_id]
        path = image_root / image.name
        if not path.is_file():
            path = image_root / Path(image.name).name
        arrays.append(load_crop(path, camera))
        poses.append(c2w_cv(image))
        intrinsics.append(transformed_intrinsics(camera))
        names.append(image.name)
    return arrays, poses, intrinsics, names


def main() -> int:
    args = parse_args()
    if args.colmap_dir and not args.image_dir:
        raise ValueError("--image_dir is required with --colmap_dir")
    if min(args.real_stride, args.real_repeat, args.pseudo_stride) < 1:
        raise ValueError("stride/repeat values must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"

    orbit = args.orbit_dir.resolve()
    repaired_dir = args.repaired_dir.resolve()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True)

    if args.real_scene:
        real_images, real_poses, real_intrinsics, real_names = real_from_scene(
            args.real_scene.resolve(), args.real_stride)
        real_source = str(args.real_scene.resolve())
    else:
        real_images, real_poses, real_intrinsics, real_names = real_from_colmap(
            args.colmap_dir.resolve(), args.image_dir.resolve(), args.real_stride)
        real_source = str(args.colmap_dir.resolve())

    poses = np.load(orbit / "poses_c2w_cv.npy").astype(np.float64)
    target_intrinsics = np.load(orbit / "intrinsics.npy").astype(np.float64).tolist()
    pseudo_indices = list(range(0, len(poses), args.pseudo_stride))
    pseudo_images = [load_rgb(repaired_dir / f"{index:05d}.png")
                     for index in pseudo_indices]

    train_images: List[np.ndarray] = []
    train_poses: List[np.ndarray] = []
    train_intrinsics: List[List[float]] = []
    for _ in range(args.real_repeat):
        train_images.extend(real_images)
        train_poses.extend(real_poses)
        train_intrinsics.extend(real_intrinsics)
    train_images.extend(pseudo_images)
    train_poses.extend([poses[index] for index in pseudo_indices])
    train_intrinsics.extend([target_intrinsics] * len(pseudo_indices))
    print(f"Training views: {len(real_images)} real x {args.real_repeat} + "
          f"{len(pseudo_images)} repaired orbit = {len(train_images)}")

    dataset = TrainingDataset(train_images, train_poses, train_intrinsics)
    warm = GsplatTrainer.load_checkpoint(str(args.warm_start.resolve()), device=device)
    trainer = GsplatTrainer(GsplatConfig(
        iterations=args.iterations,
        cap_max=args.cap_max,
        far_plane=args.far_plane,
        device=device,
    ))
    splats = trainer.train(dataset, warm_start_splats=warm)
    checkpoint = output / "repaired_orbit_splats.pt"
    ply = output / "repaired_orbit_splats.ply"
    trainer.save_checkpoint(str(checkpoint), splats)
    save_splats_to_ply(splats, str(ply))

    rgb_dir = output / "rgb"
    opacity_dir = output / "opacity"
    rgb_dir.mkdir()
    opacity_dir.mkdir()
    metrics = []
    with torch.inference_mode():
        for index, pose in enumerate(poses):
            rgb, alpha, _ = render(
                splats=splats,
                c2w=torch.tensor(pose, dtype=torch.float32, device=device),
                intrinsics=target_intrinsics,
                height=HEIGHT,
                width=WIDTH,
                far_plane=args.far_plane,
            )
            rendered = (rgb.permute(1, 2, 0).cpu().numpy() * 255.0).clip(
                0, 255).astype(np.uint8)
            alpha_np = alpha.cpu().numpy().astype(np.float32)
            Image.fromarray(rendered).save(rgb_dir / f"{index:05d}.png")
            np.save(opacity_dir / f"{index:05d}.npy", alpha_np)
            pseudo = load_rgb(repaired_dir / f"{index:05d}.png")
            metrics.append({
                "frame": index,
                "psnr_to_repaired_pseudo": psnr(pseudo, rendered),
                "mean_opacity": float(alpha_np.mean()),
                "black_fraction": float(np.mean(rendered.mean(axis=2) < 8)),
            })

    manifest = {
        "warm_start": str(args.warm_start.resolve()),
        "orbit_dir": str(orbit),
        "repaired_dir": str(repaired_dir),
        "real_source": real_source,
        "real_views": len(real_images),
        "real_names": real_names,
        "real_repeat": args.real_repeat,
        "pseudo_views": len(pseudo_images),
        "iterations": args.iterations,
        "gaussians": int(splats["means"].shape[0]),
        "checkpoint": str(checkpoint),
        "ply": str(ply),
        "mean_psnr_to_repaired_pseudo": float(np.mean([
            item["psnr_to_repaired_pseudo"] for item in metrics])),
        "mean_opacity": float(np.mean([item["mean_opacity"] for item in metrics])),
        "max_black_fraction": float(max(item["black_fraction"] for item in metrics)),
        "metrics": metrics,
    }
    (output / "asset_manifest.json").write_text(json.dumps(manifest, indent=2))
    contact_sheet(orbit / "rgb", repaired_dir, rgb_dir,
                  output / "retrained_contact_sheet.png", len(poses))
    print(json.dumps({key: manifest[key] for key in (
        "real_views", "real_repeat", "pseudo_views", "iterations", "gaussians",
        "mean_psnr_to_repaired_pseudo", "mean_opacity", "max_black_fraction")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
