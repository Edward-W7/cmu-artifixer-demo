#!/usr/bin/env python3
"""Build a deliberately degraded K-view CMU 3DGS and Track-B scene.

The COLMAP model may have been reconstructed from many video frames, but this
tool does not train the demo splat on them all.  It holds out a contiguous
17-frame target clip, chooses exactly K reference cameras that jointly cover
that clip, restricts COLMAP seed points to points observed by those K cameras,
and trains a fresh gsplat using only their K real images.

The output scene is directly consumable by the Track-B scene-dir adapter and
also retains the degraded splat as ``.pt`` and (when ``plyfile`` is installed)
``.ply`` assets.

Example, inside ``artifixer_dev``::

    python /data2/artifixer/tools/prepare_cmu_sparse_demo.py \
      --colmap_dir /data2/cmu_drone/sfm_out/sparse/2 \
      --image_dir /data2/cmu_drone/frames \
      --output_dir /data2/cmu_sparse_demo \
      --text_embedding /data2/bench_dl3dv_nv/SCENE/text_embedding.pt \
      --gpu 0 --overwrite
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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
from gsplat_trainer import (  # noqa: E402
    GsplatConfig,
    GsplatTrainer,
    TrainingDataset,
    save_splats_to_ply,
)


TARGET_WIDTH = 832
TARGET_HEIGHT = 480


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--colmap_dir", type=Path, required=True,
                   help="COLMAP sparse model directory containing *.bin")
    p.add_argument("--image_dir", type=Path, required=True,
                   help="root containing COLMAP image names, e.g. seg01/0068.png")
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--scene_name", default="cmu_model2_sparse_k6")
    p.add_argument("--target_segment", default="seg01")
    p.add_argument("--target_start", type=int, default=68)
    p.add_argument("--num_frames", type=int, default=17)
    p.add_argument("--num_refs", type=int, default=6)
    p.add_argument("--target_guard", type=int, default=4,
                   help="exclude this many same-shot frames on either side of target")
    p.add_argument("--expected_registered", type=int, default=204,
                   help="fail if model size differs; 0 disables the check")
    p.add_argument("--iterations", type=int, default=7000)
    p.add_argument("--cap_max", type=int, default=200_000)
    p.add_argument("--init_point_cap", type=int, default=100_000)
    p.add_argument("--seed_point_min_views", type=int, default=1,
                   help="selected reference cameras that must observe a seed point")
    p.add_argument("--max_point_error", type=float, default=4.0)
    p.add_argument("--far_plane", type=float, default=200.0)
    p.add_argument("--center_weight", type=float, default=1.0)
    p.add_argument("--view_weight", type=float, default=0.5)
    p.add_argument("--spread_weight", type=float, default=0.03)
    p.add_argument("--segment_bonus", type=float, default=0.03,
                   help="small preference for a useful camera from a new video shot")
    p.add_argument("--min_mean_psnr", type=float, default=8.5)
    p.add_argument("--max_mean_psnr", type=float, default=22.0,
                   help="above this, the input may be too clean for a repair demo")
    p.add_argument("--min_mean_opacity", type=float, default=0.55)
    p.add_argument("--min_p10_opacity", type=float, default=0.35)
    p.add_argument("--max_low_opacity_fraction", type=float, default=0.45)
    p.add_argument("--min_luma_ratio", type=float, default=0.45)
    p.add_argument("--min_p10_luma_ratio", type=float, default=0.30)
    p.add_argument("--min_structure_correlation", type=float, default=0.30)
    p.add_argument("--min_p10_structure_correlation", type=float, default=0.15)
    p.add_argument("--max_p90_black_fraction", type=float, default=0.65)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=20260811)
    p.add_argument("--checkpoint", type=Path,
                   help="degraded .pt output; default is beside the scene leaf")
    p.add_argument("--ply", type=Path,
                   help="degraded .ply output; default is beside the scene leaf")
    p.add_argument("--no_ply", action="store_true")
    p.add_argument("--text_embedding", type=Path, required=True,
                   help="real UMT5 embedding; use the neutral benchmark embedding")
    p.add_argument("--caption", default="A video of a scene.")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def frame_number(name: str) -> int:
    try:
        return int(Path(name).stem)
    except ValueError as exc:
        raise ValueError(f"image name does not end in an integer frame: {name}") from exc


def image_sort_key(image) -> Tuple[str, int, str]:
    path = Path(image.name)
    return path.parent.name, frame_number(image.name), image.name


def c2w_cv(image) -> np.ndarray:
    """Convert a COLMAP OpenCV world-to-camera record to camera-to-world."""
    r_w2c = qvec_to_so3(image.qvec)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = r_w2c.T
    matrix[:3, 3] = -r_w2c.T @ image.tvec
    return matrix


def camera_intrinsics(camera) -> Tuple[float, float, float, float]:
    params = np.asarray(camera.params, dtype=np.float64)
    if camera.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        f, cx, cy = params[:3]
        return float(f), float(f), float(cx), float(cy)
    if camera.model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
        fx, fy, cx, cy = params[:4]
        return float(fx), float(fy), float(cx), float(cy)
    raise ValueError(f"unsupported COLMAP camera model: {camera.model}")


def crop_box(width: int, height: int) -> Tuple[int, int, int, int]:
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


def transform_intrinsics(camera) -> List[float]:
    fx, fy, cx, cy = camera_intrinsics(camera)
    left, top, right, bottom = crop_box(int(camera.width), int(camera.height))
    sx = TARGET_WIDTH / (right - left)
    sy = TARGET_HEIGHT / (bottom - top)
    return [fx * sx, fy * sy, (cx - left) * sx, (cy - top) * sy]


def image_path(image_root: Path, image) -> Path:
    direct = image_root / image.name
    if direct.is_file():
        return direct
    fallback = image_root / Path(image.name).name
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f"COLMAP image missing: {image.name}")


def load_frame(path: Path, camera) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("RGB").crop(crop_box(int(camera.width), int(camera.height)))
        image = image.resize((TARGET_WIDTH, TARGET_HEIGHT), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.uint8).copy()


def write_png(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return float("inf") if mse == 0 else 10.0 * math.log10((255.0 ** 2) / mse)


def pose_distance_matrix(target_images: Sequence, candidates: Sequence,
                         center_weight: float, view_weight: float) -> Tuple[np.ndarray, float]:
    """Target-to-candidate distance combining baseline and viewing direction."""
    target_poses = np.stack([c2w_cv(image) for image in target_images])
    candidate_poses = np.stack([c2w_cv(image) for image in candidates])
    all_centers = np.concatenate([target_poses[:, :3, 3], candidate_poses[:, :3, 3]])
    center = np.median(all_centers, axis=0)
    scene_scale = float(np.median(np.linalg.norm(all_centers - center, axis=1)))
    scene_scale = max(scene_scale, 1e-6)

    tc = target_poses[:, :3, 3]
    cc = candidate_poses[:, :3, 3]
    center_distance = np.linalg.norm(tc[:, None, :] - cc[None, :, :], axis=-1) / scene_scale

    # OpenCV camera +Z is the forward/look direction.
    tz = target_poses[:, :3, 2]
    cz = candidate_poses[:, :3, 2]
    cosine = np.clip(tz @ cz.T, -1.0, 1.0)
    angular_distance = np.arccos(cosine) / math.pi
    return center_weight * center_distance + view_weight * angular_distance, scene_scale


def select_covering_references(target_images: Sequence, candidates: Sequence,
                                k: int, center_weight: float, view_weight: float,
                                spread_weight: float,
                                segment_bonus: float) -> Tuple[List, Dict]:
    """Greedy facility-location selection with a small anti-clustering term."""
    if k < 1 or k > len(candidates):
        raise ValueError(f"cannot choose {k} references from {len(candidates)} candidates")
    distances, scene_scale = pose_distance_matrix(
        target_images, candidates, center_weight, view_weight)

    candidate_poses = np.stack([c2w_cv(image) for image in candidates])
    centers = candidate_poses[:, :3, 3]
    pairwise = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1) / scene_scale

    selected: List[int] = []
    nearest = np.full(len(target_images), np.inf, dtype=np.float64)
    for _ in range(k):
        best_idx = None
        best_score = float("inf")
        for candidate_idx in range(len(candidates)):
            if candidate_idx in selected:
                continue
            proposed = np.minimum(nearest, distances[:, candidate_idx])
            coverage = float(proposed.mean() + 0.5 * proposed.max())
            # Penalize choosing another camera at almost the same position.
            spread_penalty = 0.0
            if selected:
                min_separation = float(pairwise[candidate_idx, selected].min())
                spread_penalty = spread_weight / max(min_separation, 1e-3)
            selected_segments = {Path(candidates[index].name).parent.name for index in selected}
            candidate_segment = Path(candidates[candidate_idx].name).parent.name
            new_segment_bonus = segment_bonus if selected and candidate_segment not in selected_segments else 0.0
            score = coverage + spread_penalty - new_segment_bonus
            tie = image_sort_key(candidates[candidate_idx])
            if (score, tie) < (best_score,
                               image_sort_key(candidates[best_idx]) if best_idx is not None else ("", 0, "")):
                best_score = score
                best_idx = candidate_idx
        assert best_idx is not None
        selected.append(best_idx)
        nearest = np.minimum(nearest, distances[:, best_idx])

    refs = [candidates[index] for index in selected]
    assignment = distances[:, selected].argmin(axis=1)
    counts = [int((assignment == index).sum()) for index in range(len(selected))]
    report = {
        "algorithm": "greedy_pose_facility_location",
        "scene_scale": scene_scale,
        "center_weight": center_weight,
        "view_weight": view_weight,
        "spread_weight": spread_weight,
        "segment_bonus": segment_bonus,
        "selected_segments": sorted({Path(image.name).parent.name for image in refs}),
        "mean_target_pose_distance": float(nearest.mean()),
        "max_target_pose_distance": float(nearest.max()),
        "target_assignments_per_ref": counts,
    }
    return refs, report


def structure_metrics(gt: np.ndarray, artifact: np.ndarray) -> Dict[str, float]:
    """Cheap recognizability signals that do not require skimage."""
    gt_small = np.asarray(
        Image.fromarray(gt).convert("L").resize((64, 64), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    artifact_small = np.asarray(
        Image.fromarray(artifact).convert("L").resize((64, 64), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    if float(gt_small.std()) < 1e-6 or float(artifact_small.std()) < 1e-6:
        correlation = 0.0
    else:
        correlation = float(np.corrcoef(gt_small.reshape(-1), artifact_small.reshape(-1))[0, 1])
        if not np.isfinite(correlation):
            correlation = 0.0
    gt_luma = float(gt_small.mean())
    artifact_luma = float(artifact_small.mean())
    return {
        "structure_correlation": correlation,
        "luma_ratio": artifact_luma / max(gt_luma, 1e-6),
        "black_fraction": float((artifact_small < 8.0).mean()),
    }


def quality_gate(metrics: Sequence[Dict[str, float]], args: argparse.Namespace) -> Dict:
    aggregates = {
        "mean_psnr": float(np.mean([item["psnr"] for item in metrics])),
        "mean_opacity": float(np.mean([item["mean_opacity"] for item in metrics])),
        "p10_opacity": float(np.quantile([item["mean_opacity"] for item in metrics], 0.10)),
        "mean_low_opacity_fraction": float(np.mean([
            item["low_opacity_fraction"] for item in metrics
        ])),
        "mean_luma_ratio": float(np.mean([item["luma_ratio"] for item in metrics])),
        "p10_luma_ratio": float(np.quantile([item["luma_ratio"] for item in metrics], 0.10)),
        "mean_structure_correlation": float(np.mean([
            item["structure_correlation"] for item in metrics
        ])),
        "p10_structure_correlation": float(np.quantile([
            item["structure_correlation"] for item in metrics
        ], 0.10)),
        "mean_black_fraction": float(np.mean([item["black_fraction"] for item in metrics])),
        "p90_black_fraction": float(np.quantile([
            item["black_fraction"] for item in metrics
        ], 0.90)),
    }
    reasons = []
    checks = (
        (aggregates["mean_psnr"] < args.min_mean_psnr,
         f"mean_psnr<{args.min_mean_psnr}"),
        (aggregates["mean_opacity"] < args.min_mean_opacity,
         f"mean_opacity<{args.min_mean_opacity}"),
        (aggregates["p10_opacity"] < args.min_p10_opacity,
         f"p10_opacity<{args.min_p10_opacity}"),
        (aggregates["mean_low_opacity_fraction"] > args.max_low_opacity_fraction,
         f"low_opacity_fraction>{args.max_low_opacity_fraction}"),
        (aggregates["mean_luma_ratio"] < args.min_luma_ratio,
         f"luma_ratio<{args.min_luma_ratio}"),
        (aggregates["p10_luma_ratio"] < args.min_p10_luma_ratio,
         f"p10_luma_ratio<{args.min_p10_luma_ratio}"),
        (aggregates["mean_structure_correlation"] < args.min_structure_correlation,
         f"structure_correlation<{args.min_structure_correlation}"),
        (aggregates["p10_structure_correlation"] < args.min_p10_structure_correlation,
         f"p10_structure_correlation<{args.min_p10_structure_correlation}"),
        (aggregates["p90_black_fraction"] > args.max_p90_black_fraction,
         f"p90_black_fraction>{args.max_p90_black_fraction}"),
    )
    reasons.extend(reason for failed, reason in checks if failed)
    too_clean = aggregates["mean_psnr"] > args.max_mean_psnr
    if too_clean:
        reasons.append(f"mean_psnr>{args.max_mean_psnr} (too_clean)")
    classification = "too_clean" if too_clean and not reasons[:-1] else (
        "too_destroyed" if reasons else "pass")
    return {
        "pass": not reasons,
        "classification": classification,
        "reasons": reasons,
        "metrics": aggregates,
        "thresholds": {
            "min_mean_psnr": args.min_mean_psnr,
            "max_mean_psnr": args.max_mean_psnr,
            "min_mean_opacity": args.min_mean_opacity,
            "min_p10_opacity": args.min_p10_opacity,
            "max_low_opacity_fraction": args.max_low_opacity_fraction,
            "min_luma_ratio": args.min_luma_ratio,
            "min_p10_luma_ratio": args.min_p10_luma_ratio,
            "min_structure_correlation": args.min_structure_correlation,
            "min_p10_structure_correlation": args.min_p10_structure_correlation,
            "max_p90_black_fraction": args.max_p90_black_fraction,
        },
    }


def selected_seed_points(point_ids: np.ndarray, points: np.ndarray, colors: np.ndarray,
                         point_errors: np.ndarray, refs: Sequence, min_views: int,
                         max_error: float, cap: int, seed: int) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Keep only sparse points actually observed by selected reference images."""
    support: Counter[int] = Counter()
    for image in refs:
        support.update(int(point_id) for point_id in image.point3D_ids if point_id >= 0)
    support_count = np.fromiter((support.get(int(point_id), 0) for point_id in point_ids),
                                dtype=np.int32, count=len(point_ids))
    errors = point_errors.reshape(-1)
    good = (
        np.isfinite(points).all(axis=1)
        & np.isfinite(errors)
        & (errors <= max_error)
        & (support_count >= min_views)
    )
    indices = np.flatnonzero(good)
    before_cap = len(indices)
    if cap > 0 and len(indices) > cap:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(indices, size=cap, replace=False))
    if len(indices) < 32:
        raise RuntimeError(
            f"only {len(indices)} COLMAP points survive selected-view filtering; "
            "lower --seed_point_min_views or inspect the selected cameras")
    report = {
        "colmap_points_total": int(len(points)),
        "points_observed_by_selected_refs": int((support_count > 0).sum()),
        "points_after_support_and_error_filter": int(before_cap),
        "points_used": int(len(indices)),
        "min_selected_view_support": int(min_views),
        "max_reprojection_error": float(max_error),
    }
    return (
        points[indices].astype(np.float32),
        (colors[indices].astype(np.float32) / 255.0).clip(0.0, 1.0),
        report,
    )


def contact_sheet(scene: Path, metrics: Sequence[Dict[str, float]]) -> Path:
    chosen = [index for index in (0, 4, 8, 12, 16) if index < len(metrics)]
    thumb_w, thumb_h = 416, 240
    label_w, label_h = 120, 28
    canvas = Image.new("RGB", (label_w + thumb_w * len(chosen),
                               label_h + thumb_h * 3), "white")
    draw = ImageDraw.Draw(canvas)
    for col, index in enumerate(chosen):
        x = label_w + col * thumb_w
        draw.text((x + 4, 7), f"frame {index:02d} | {metrics[index]['psnr']:.2f} dB",
                  fill="black")
        gt = Image.open(scene / "gt_rgb" / f"{index:05d}.png").convert("RGB")
        artifact = Image.open(scene / "artifact_rgb" / f"{index:05d}.png").convert("RGB")
        diff = ImageChops.difference(gt, artifact).point(lambda value: min(255, value * 3))
        for row, image in enumerate((gt, artifact, diff)):
            canvas.paste(image.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS),
                         (x, label_h + row * thumb_h))
    for row, label in enumerate(("Real held-out frame", "K=6 3DGS", "3x absolute diff")):
        draw.text((6, label_h + row * thumb_h + 10), label, fill="black")
    output = scene / "render_comparison.png"
    canvas.save(output)
    return output


def _safe_reset_scene(scene: Path, output_root: Path, overwrite: bool) -> None:
    if not scene.exists():
        return
    if not overwrite:
        raise FileExistsError(f"scene already exists (pass --overwrite): {scene}")
    if scene.parent != output_root or scene == output_root:
        raise RuntimeError(f"refusing to remove unexpected path: {scene}")
    shutil.rmtree(scene)


def main() -> int:
    args = parse_args()
    if args.num_frames < 1 or (args.num_frames - 1) % 4 != 0:
        raise ValueError("--num_frames must satisfy 4n+1 for Track-B")
    if args.num_refs != 6:
        print(f"WARNING: requested K={args.num_refs}; this demo was designed for K=6")
    if args.seed_point_min_views < 1 or args.seed_point_min_views > args.num_refs:
        raise ValueError("--seed_point_min_views must be in [1, num_refs]")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for gsplat training")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"

    colmap_dir = args.colmap_dir.resolve()
    image_dir = args.image_dir.resolve()
    output_root = args.output_dir.resolve()
    scene = output_root / args.scene_name
    checkpoint = (args.checkpoint.resolve() if args.checkpoint else
                  output_root / f"{args.scene_name}_degraded_splats.pt")
    ply_path = (args.ply.resolve() if args.ply else
                output_root / f"{args.scene_name}_degraded_splats.ply")
    embedding = args.text_embedding.resolve()
    if not embedding.is_file():
        raise FileNotFoundError(embedding)

    images = sorted(read_colmap_extrinsics_binary(colmap_dir / "images.bin"),
                    key=image_sort_key)
    cameras = read_colmap_intrinsics_binary(colmap_dir / "cameras.bin")
    point_ids, points, colors, point_errors = read_colmap_points3D_binary(
        colmap_dir / "points3D.bin")
    if args.expected_registered and len(images) != args.expected_registered:
        raise RuntimeError(
            f"expected {args.expected_registered} registered images in model, got {len(images)}")

    wanted_numbers = set(range(args.target_start, args.target_start + args.num_frames))
    targets = [image for image in images
               if Path(image.name).parent.name == args.target_segment
               and frame_number(image.name) in wanted_numbers]
    if len(targets) != args.num_frames:
        got = [image.name for image in targets]
        raise RuntimeError(f"wanted all {args.num_frames} target frames, registered subset is {got}")

    guard_low = args.target_start - args.target_guard
    guard_high = args.target_start + args.num_frames - 1 + args.target_guard
    target_ids = {image.id for image in targets}
    candidates = []
    for image in images:
        if image.id in target_ids:
            continue
        same_segment = Path(image.name).parent.name == args.target_segment
        if same_segment and guard_low <= frame_number(image.name) <= guard_high:
            continue
        candidates.append(image)
    refs, selection_report = select_covering_references(
        targets, candidates, args.num_refs,
        args.center_weight, args.view_weight, args.spread_weight,
        args.segment_bonus)
    seed_points, seed_colors, seed_report = selected_seed_points(
        point_ids, points, colors, point_errors, refs,
        args.seed_point_min_views, args.max_point_error,
        args.init_point_cap, args.seed)

    print(f"COLMAP: {len(images)} registered views, {len(points)} sparse points")
    print(f"Targets: {targets[0].name} .. {targets[-1].name}")
    print(f"Reference candidates: {len(candidates)} (guard={args.target_guard})")
    for index, image in enumerate(refs):
        print(f"  ref {index}: {image.name} (image_id={image.id}, "
              f"covers {selection_report['target_assignments_per_ref'][index]} targets)")
    print(f"Seed points: {seed_report['points_used']} observed by the selected K={len(refs)}")

    output_root.mkdir(parents=True, exist_ok=True)
    _safe_reset_scene(scene, output_root, args.overwrite)
    for subdir in ("gt_rgb", "artifact_rgb", "opacity", "ref_rgb"):
        (scene / subdir).mkdir(parents=True, exist_ok=True)

    ref_arrays: List[np.ndarray] = []
    ref_c2ws: List[np.ndarray] = []
    ref_intrinsics: List[List[float]] = []
    ref_cameras: Dict[str, Dict] = {}
    for out_index, image in enumerate(refs):
        camera = cameras[image.camera_id]
        array = load_frame(image_path(image_dir, image), camera)
        c2w = c2w_cv(image)
        intrinsics = transform_intrinsics(camera)
        ref_arrays.append(array)
        ref_c2ws.append(c2w)
        ref_intrinsics.append(intrinsics)
        write_png(array, scene / "ref_rgb" / f"{out_index:05d}.png")
        ref_cameras[str(out_index)] = {
            "intrinsics": [float(value) for value in intrinsics],
            "c2w": c2w.tolist(),
            "original_index": int(image.id),
            "source_name": image.name,
        }

    dataset = TrainingDataset(ref_arrays, ref_c2ws, ref_intrinsics)
    config = GsplatConfig(
        iterations=args.iterations,
        cap_max=args.cap_max,
        far_plane=args.far_plane,
        device=device,
    )
    trainer = GsplatTrainer(config)
    print(f"Training deliberately degraded K={len(refs)} 3DGS for {args.iterations} steps")
    splats = trainer.train(dataset, points=seed_points, colors=seed_colors)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    trainer.save_checkpoint(str(checkpoint), splats)
    print(f"Saved degraded splat checkpoint: {checkpoint}")
    ply_saved = False
    if not args.no_ply:
        try:
            ply_path.parent.mkdir(parents=True, exist_ok=True)
            save_splats_to_ply(splats, str(ply_path))
            ply_saved = True
            print(f"Saved portable degraded splat: {ply_path}")
        except ImportError as exc:
            print(f"WARNING: PLY export skipped ({exc}); install `plyfile` and rerun with checkpoint")

    target_cameras: Dict[str, Dict] = {}
    metrics: List[Dict[str, float]] = []
    with torch.inference_mode():
        for out_index, image in enumerate(targets):
            camera = cameras[image.camera_id]
            c2w = c2w_cv(image)
            intrinsics = transform_intrinsics(camera)
            gt = load_frame(image_path(image_dir, image), camera)
            rgb, alpha, _ = render(
                splats=splats,
                c2w=torch.from_numpy(c2w).float().to(device),
                intrinsics=intrinsics,
                height=TARGET_HEIGHT,
                width=TARGET_WIDTH,
                far_plane=args.far_plane,
            )
            artifact = (rgb.permute(1, 2, 0).cpu().numpy() * 255.0).clip(
                0, 255).astype(np.uint8)
            opacity = alpha.cpu().numpy().astype(np.float32)
            write_png(gt, scene / "gt_rgb" / f"{out_index:05d}.png")
            write_png(artifact, scene / "artifact_rgb" / f"{out_index:05d}.png")
            np.save(scene / "opacity" / f"{out_index:05d}.npy", opacity)
            metrics.append({
                "frame": out_index,
                "source_name": image.name,
                "psnr": psnr(gt, artifact),
                "mean_opacity": float(opacity.mean()),
                "low_opacity_fraction": float((opacity < 0.5).mean()),
                **structure_metrics(gt, artifact),
            })
            target_cameras[str(out_index)] = {
                "intrinsics": [float(value) for value in intrinsics],
                "c2w": c2w.tolist(),
                "original_index": int(image.id),
                "source_name": image.name,
            }

    (scene / "cameras.json").write_text(json.dumps({
        "strategy": "adversarial",
        "source": "cmu_drone_video",
        "uid": args.scene_name,
        "target_cameras": target_cameras,
        "ref_cameras": ref_cameras,
    }, indent=2))
    (scene / "caption.txt").write_text(args.caption)
    shutil.copy2(embedding, scene / "text_embedding.pt")
    split_info = {
        "strategy": "pose_coverage_k_view",
        "source": "cmu_drone_video",
        "uid": args.scene_name,
        "colmap_model": str(colmap_dir),
        "registered_views": len(images),
        "num_obs": len(refs),
        "num_target": len(targets),
        "obs_original_indices": [int(image.id) for image in refs],
        "obs_source_names": [image.name for image in refs],
        "target_original_indices": [int(image.id) for image in targets],
        "target_source_names": [image.name for image in targets],
        "target_guard": args.target_guard,
        "selection": selection_report,
        "seed_points": seed_report,
        "iterations": args.iterations,
        "checkpoint": str(checkpoint),
        "ply": str(ply_path) if ply_saved else None,
        "image_size": [TARGET_WIDTH, TARGET_HEIGHT],
        "camera_convention": "OpenCV camera-to-world (+X right, +Y down, +Z forward)",
        "distortion_note": "COLMAP radial distortion is ignored after center crop/resize",
    }
    (scene / "split_info.json").write_text(json.dumps(split_info, indent=2))

    gate = quality_gate(metrics, args)
    report = {**gate["metrics"], "frames": metrics}
    (scene / "render_metrics.json").write_text(json.dumps(report, indent=2))
    (scene / "quality_gate.json").write_text(json.dumps(gate, indent=2))
    sheet = contact_sheet(scene, metrics)
    print(f"Artifact mean PSNR: {report['mean_psnr']:.3f} dB")
    print(f"Artifact mean opacity: {report['mean_opacity']:.4f}")
    print(f"Structure correlation: {report['mean_structure_correlation']:.4f}")
    print(f"Luma ratio: {report['mean_luma_ratio']:.4f}")
    print(f"QUALITY GATE: {gate['classification'].upper()}"
          f"{': ' + ', '.join(gate['reasons']) if gate['reasons'] else ''}")
    print(f"Track-B scene: {scene}")
    print(f"Comparison sheet: {sheet}")
    return 0 if gate["pass"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
