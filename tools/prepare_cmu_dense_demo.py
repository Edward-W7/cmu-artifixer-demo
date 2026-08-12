#!/usr/bin/env python3
"""Train and render a naturally dense CMU 3DGS from a COLMAP model.

This is deliberately *not* the sparse-view stress test used for ArtiFixer
training.  It withholds one short, contiguous target clip and trains gsplat on
every other registered COLMAP image.  The held-out video frames are copied as
ground truth, so the render can be inspected and scored before deciding whether
repair is warranted.

The output is also a complete Track-B scene leaf::

    <output_dir>/cmu_model2_dense/
      gt_rgb/ artifact_rgb/ opacity/ ref_rgb/
      cameras.json caption.txt split_info.json

Example (inside a container with CUDA + gsplat)::

    python tools/prepare_cmu_dense_demo.py \
      --colmap_dir /data2/cmu_drone/sfm_out/sparse/2 \
      --image_dir /data2/cmu_drone/frames \
      --output_dir /data2/cmu_dense_demo \
      --target_segment seg01 --target_start 68 --iterations 4000
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from artifixer.metric_alignment import (  # noqa: E402
    qvec_to_so3,
    read_colmap_extrinsics_binary,
    read_colmap_intrinsics_binary,
    read_colmap_points3D_binary,
)
from gsplat_renderer import render  # noqa: E402
from gsplat_trainer import GsplatConfig, GsplatTrainer, TrainingDataset  # noqa: E402


TARGET_WIDTH = 832
TARGET_HEIGHT = 480


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--colmap_dir", type=Path, required=True)
    p.add_argument("--image_dir", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--scene_name", default="cmu_model2_dense")
    p.add_argument("--target_segment", default="seg01")
    p.add_argument("--target_start", type=int, default=68,
                   help="first source-frame number in the held-out clip")
    p.add_argument("--num_frames", type=int, default=17)
    p.add_argument("--num_refs", type=int, default=24)
    p.add_argument("--iterations", type=int, default=4000)
    p.add_argument("--cap_max", type=int, default=200_000)
    p.add_argument("--checkpoint", type=Path,
                   default=Path("/data2/cmu_drone/cmu_dense_splats.pt"))
    p.add_argument("--text_embedding", type=Path,
                   help="optional real UMT5 embedding to copy into the scene")
    p.add_argument("--seed", type=int, default=20260811)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def _frame_number(name: str) -> int:
    stem = Path(name).stem
    try:
        return int(stem)
    except ValueError as exc:
        raise ValueError(f"image name does not end in an integer frame: {name}") from exc


def _image_sort_key(image) -> Tuple[str, int, str]:
    p = Path(image.name)
    return p.parent.name, _frame_number(image.name), image.name


def _c2w_cv(image) -> np.ndarray:
    """COLMAP world-to-camera -> OpenCV camera-to-world."""
    r_w2c = qvec_to_so3(image.qvec)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = r_w2c.T
    out[:3, 3] = -r_w2c.T @ image.tvec
    return out


def _camera_intrinsics(camera) -> Tuple[float, float, float, float]:
    params = np.asarray(camera.params, dtype=np.float64)
    if camera.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        f, cx, cy = params[:3]
        return float(f), float(f), float(cx), float(cy)
    if camera.model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
        fx, fy, cx, cy = params[:4]
        return float(fx), float(fy), float(cx), float(cy)
    raise ValueError(f"unsupported COLMAP camera model: {camera.model}")


def _crop_box(width: int, height: int) -> Tuple[int, int, int, int]:
    """Largest centered crop matching 832:480 exactly (or within 1 px)."""
    target_aspect = TARGET_WIDTH / TARGET_HEIGHT
    source_aspect = width / height
    if source_aspect >= target_aspect:
        crop_h = height
        crop_w = int(round(height * target_aspect))
    else:
        crop_w = width
        crop_h = int(round(width / target_aspect))
    left = (width - crop_w) // 2
    top = (height - crop_h) // 2
    return left, top, left + crop_w, top + crop_h


def _transform_intrinsics(camera) -> List[float]:
    fx, fy, cx, cy = _camera_intrinsics(camera)
    left, top, right, bottom = _crop_box(int(camera.width), int(camera.height))
    sx = TARGET_WIDTH / (right - left)
    sy = TARGET_HEIGHT / (bottom - top)
    return [fx * sx, fy * sy, (cx - left) * sx, (cy - top) * sy]


def _load_frame(path: Path, camera) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    box = _crop_box(int(camera.width), int(camera.height))
    with Image.open(path) as image:
        image = image.convert("RGB").crop(box)
        image = image.resize((TARGET_WIDTH, TARGET_HEIGHT), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.uint8).copy()


def _image_path(image_root: Path, image) -> Path:
    path = image_root / image.name
    if path.is_file():
        return path
    fallback = image_root / Path(image.name).name
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f"COLMAP image missing: {image.name}")


def _write_png(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return float("inf") if mse == 0 else 10.0 * math.log10((255.0 ** 2) / mse)


def _pick_references(train_images: Sequence, target_images: Sequence,
                     n_refs: int) -> List:
    target_centers = np.stack([_c2w_cv(im)[:3, 3] for im in target_images])
    ranked = []
    for image in train_images:
        center = _c2w_cv(image)[:3, 3]
        distance = float(np.linalg.norm(target_centers - center, axis=1).min())
        ranked.append((distance, _image_sort_key(image), image))
    return [item[2] for item in sorted(ranked)[:n_refs]]


def _contact_sheet(scene: Path, metrics: Sequence[Dict[str, float]]) -> Path:
    chosen = sorted(set([0, 4, 8, 12, 16, len(metrics) - 1]))
    chosen = [i for i in chosen if 0 <= i < len(metrics)]
    thumb_w, thumb_h = 416, 240
    label_w, label_h = 110, 28
    canvas = Image.new("RGB", (label_w + thumb_w * len(chosen),
                               label_h + thumb_h * 3), "white")
    draw = ImageDraw.Draw(canvas)
    for col, idx in enumerate(chosen):
        x = label_w + col * thumb_w
        draw.text((x + 4, 7), f"frame {idx:02d} | {metrics[idx]['psnr']:.2f} dB",
                  fill="black")
        gt = Image.open(scene / "gt_rgb" / f"{idx:05d}.png").convert("RGB")
        art = Image.open(scene / "artifact_rgb" / f"{idx:05d}.png").convert("RGB")
        diff = ImageChops.difference(gt, art).point(lambda p: min(255, p * 3))
        for row, image in enumerate((gt, art, diff)):
            canvas.paste(image.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS),
                         (x, label_h + row * thumb_h))
    for row, label in enumerate(("Real frame", "Full-view 3DGS", "3x absolute diff")):
        draw.text((6, label_h + row * thumb_h + 10), label, fill="black")
    path = scene / "render_comparison.png"
    canvas.save(path)
    return path


def main() -> int:
    args = parse_args()
    if args.num_frames < 1:
        raise ValueError("--num_frames must be positive")
    if args.num_frames % 4 != 1:
        print("WARNING: Track-B requires 4n+1 frames; render-only still works.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    colmap_dir = args.colmap_dir.resolve()
    image_dir = args.image_dir.resolve()
    scene = args.output_dir.resolve() / args.scene_name
    checkpoint = args.checkpoint.resolve()

    images = read_colmap_extrinsics_binary(colmap_dir / "images.bin")
    cameras = read_colmap_intrinsics_binary(colmap_dir / "cameras.bin")
    _, points, colors, point_errors = read_colmap_points3D_binary(
        colmap_dir / "points3D.bin")
    images = sorted(images, key=_image_sort_key)

    segment_images = [im for im in images
                      if Path(im.name).parent.name == args.target_segment]
    wanted = set(range(args.target_start, args.target_start + args.num_frames))
    target_images = [im for im in segment_images if _frame_number(im.name) in wanted]
    if len(target_images) != args.num_frames:
        got = [_frame_number(im.name) for im in target_images]
        raise ValueError(f"wanted {sorted(wanted)}, but registered target frames are {got}")
    target_ids = {im.id for im in target_images}
    train_images = [im for im in images if im.id not in target_ids]
    refs = _pick_references(train_images, target_images,
                            min(args.num_refs, len(train_images)))

    print(f"COLMAP: {len(images)} registered views, {len(points)} sparse points")
    print(f"Target: {target_images[0].name} .. {target_images[-1].name} "
          f"({len(target_images)} held out)")
    print(f"Training: all other {len(train_images)} registered views")
    print(f"References: {len(refs)} nearest real views")

    if scene.exists() and args.overwrite:
        shutil.rmtree(scene)
    for subdir in ("gt_rgb", "artifact_rgb", "opacity", "ref_rgb"):
        (scene / subdir).mkdir(parents=True, exist_ok=True)

    train_arrays: List[np.ndarray] = []
    train_c2w: List[np.ndarray] = []
    train_intrinsics: List[List[float]] = []
    for index, image in enumerate(train_images):
        camera = cameras[image.camera_id]
        train_arrays.append(_load_frame(_image_path(image_dir, image), camera))
        train_c2w.append(_c2w_cv(image))
        train_intrinsics.append(_transform_intrinsics(camera))
        if (index + 1) % 50 == 0:
            print(f"  loaded {index + 1}/{len(train_images)} training frames")

    device = "cuda"
    torch.cuda.set_device(0)
    if checkpoint.is_file() and not args.overwrite:
        print(f"Loading existing checkpoint: {checkpoint}")
        splats = GsplatTrainer.load_checkpoint(str(checkpoint), device=device)
    else:
        dataset = TrainingDataset(train_arrays, train_c2w, train_intrinsics)
        cfg = GsplatConfig(
            iterations=args.iterations,
            cap_max=args.cap_max,
            far_plane=200.0,
            device=device,
        )
        trainer = GsplatTrainer(cfg)
        good = np.isfinite(points).all(axis=1) & (point_errors[:, 0] <= 4.0)
        init_points = points[good].astype(np.float32)
        init_colors = (colors[good].astype(np.float32) / 255.0).clip(0.0, 1.0)
        print(f"Initializing from {len(init_points)}/{len(points)} COLMAP points")
        splats = trainer.train(dataset, points=init_points, colors=init_colors)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(str(checkpoint), splats)
        print(f"Saved checkpoint: {checkpoint}")
    del train_arrays

    target_cameras: Dict[str, Dict] = {}
    metrics: List[Dict[str, float]] = []
    with torch.inference_mode():
        for out_idx, image in enumerate(target_images):
            camera = cameras[image.camera_id]
            c2w = _c2w_cv(image)
            intrinsics = _transform_intrinsics(camera)
            gt = _load_frame(_image_path(image_dir, image), camera)
            rgb, alpha, _ = render(
                splats=splats,
                c2w=torch.from_numpy(c2w).float().to(device),
                intrinsics=intrinsics,
                height=TARGET_HEIGHT,
                width=TARGET_WIDTH,
                far_plane=200.0,
            )
            artifact = (rgb.permute(1, 2, 0).cpu().numpy() * 255.0).clip(
                0, 255).astype(np.uint8)
            opacity = alpha.cpu().numpy().astype(np.float32)
            _write_png(gt, scene / "gt_rgb" / f"{out_idx:05d}.png")
            _write_png(artifact, scene / "artifact_rgb" / f"{out_idx:05d}.png")
            np.save(scene / "opacity" / f"{out_idx:05d}.npy", opacity)
            metrics.append({
                "frame": out_idx,
                "source_name": image.name,
                "psnr": _psnr(gt, artifact),
                "mean_opacity": float(opacity.mean()),
                "low_opacity_fraction": float((opacity < 0.5).mean()),
            })
            target_cameras[str(out_idx)] = {
                "intrinsics": [float(v) for v in intrinsics],
                "c2w": c2w.tolist(),
                "original_index": int(image.id),
                "source_name": image.name,
            }

    ref_cameras: Dict[str, Dict] = {}
    for out_idx, image in enumerate(refs):
        camera = cameras[image.camera_id]
        array = _load_frame(_image_path(image_dir, image), camera)
        _write_png(array, scene / "ref_rgb" / f"{out_idx:05d}.png")
        ref_cameras[str(out_idx)] = {
            "intrinsics": [float(v) for v in _transform_intrinsics(camera)],
            "c2w": _c2w_cv(image).tolist(),
            "original_index": int(image.id),
            "source_name": image.name,
        }

    cameras_json = {
        # The official Track-B scene-dir adapter accepts only the adversarial
        # schema label.  This describes the JSON shape, not how sparse the
        # observations are; split_info.json records the natural dense holdout.
        "strategy": "adversarial",
        "source": "cmu_drone_video",
        "uid": args.scene_name,
        "target_cameras": target_cameras,
        "ref_cameras": ref_cameras,
    }
    (scene / "cameras.json").write_text(json.dumps(cameras_json, indent=2))
    caption = ("An aerial drone video of Carnegie Mellon University campus, "
               "showing academic buildings, rooftops, roads, trees, and lawn.")
    (scene / "caption.txt").write_text(caption)
    (scene / "split_info.json").write_text(json.dumps({
        "mode": "natural_dense_holdout",
        "colmap_model": str(colmap_dir),
        "registered_views": len(images),
        "training_views": len(train_images),
        "held_out_views": len(target_images),
        "target_source_names": [im.name for im in target_images],
        "iterations": args.iterations,
        "checkpoint": str(checkpoint),
        "image_size": [TARGET_WIDTH, TARGET_HEIGHT],
        "distortion_note": "SIMPLE_RADIAL k is ~0.0015 and ignored after center crop",
    }, indent=2))
    if args.text_embedding:
        embedding = args.text_embedding.resolve()
        if not embedding.is_file():
            raise FileNotFoundError(embedding)
        shutil.copy2(embedding, scene / "text_embedding.pt")

    mean_psnr = float(np.mean([m["psnr"] for m in metrics]))
    mean_alpha = float(np.mean([m["mean_opacity"] for m in metrics]))
    report = {
        "mean_psnr": mean_psnr,
        "mean_opacity": mean_alpha,
        "frames": metrics,
    }
    (scene / "render_metrics.json").write_text(json.dumps(report, indent=2))
    sheet = _contact_sheet(scene, metrics)
    print(f"Render mean PSNR: {mean_psnr:.3f} dB")
    print(f"Render mean opacity: {mean_alpha:.4f}")
    print(f"Scene: {scene}")
    print(f"Comparison: {sheet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
