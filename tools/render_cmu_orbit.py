#!/usr/bin/env python3
"""Render a closed upper-hemisphere orbit from a CMU Gaussian checkpoint.

The orbit stays above the campus plane: azimuth closes through 360 degrees,
while the camera height remains positive so the unsupported underside is never
shown.  The script writes RGB, opacity, poses, a contact sheet, and quantitative
coverage diagnostics suitable for deciding whether an orbit is repairable.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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
    read_colmap_points3D_binary,
)
from gsplat_renderer import render  # noqa: E402
from gsplat_trainer import GsplatTrainer  # noqa: E402


WIDTH = 832
HEIGHT = 480


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--colmap_dir", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--radius", type=float,
                   help="horizontal orbit radius; default p90 real-camera radius")
    p.add_argument("--height", type=float,
                   help="height above orbit target; default median real-camera height")
    p.add_argument("--center", type=float, nargs=3,
                   metavar=("X", "Y", "Z"), help="override robust scene center")
    p.add_argument("--target_up_offset", type=float, default=0.0,
                   help="move the look-at target along the estimated world-up axis")
    p.add_argument("--start_azimuth", type=float, default=0.0)
    p.add_argument("--azimuth_span", type=float, default=360.0,
                   help="degrees covered by the path; use 180 for a supported hemisphere")
    p.add_argument("--focal_scale", type=float, default=1.0)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--far_plane", type=float, default=200.0)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def normalize(value: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(value))
    if norm < 1e-10:
        raise ValueError("cannot normalize zero vector")
    return value / norm


def c2w_cv(image) -> np.ndarray:
    r_w2c = qvec_to_so3(image.qvec)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = r_w2c.T
    out[:3, 3] = -r_w2c.T @ image.tvec
    return out


def crop_intrinsics(camera) -> List[float]:
    params = np.asarray(camera.params, dtype=np.float64)
    if camera.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        fx = fy = float(params[0])
        cx, cy = map(float, params[1:3])
    else:
        fx, fy, cx, cy = map(float, params[:4])
    source_aspect = camera.width / camera.height
    target_aspect = WIDTH / HEIGHT
    if source_aspect >= target_aspect:
        crop_h = camera.height
        crop_w = round(camera.height * target_aspect)
    else:
        crop_w = camera.width
        crop_h = round(camera.width / target_aspect)
    left = (camera.width - crop_w) // 2
    top = (camera.height - crop_h) // 2
    return [
        fx * WIDTH / crop_w,
        fy * HEIGHT / crop_h,
        (cx - left) * WIDTH / crop_w,
        (cy - top) * HEIGHT / crop_h,
    ]


def robust_geometry(colmap_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                                np.ndarray, float, float, List[float]]:
    images = read_colmap_extrinsics_binary(colmap_dir / "images.bin")
    cameras = read_colmap_intrinsics_binary(colmap_dir / "cameras.bin")
    point_ids, xyz, _, errors = read_colmap_points3D_binary(colmap_dir / "points3D.bin")
    occurrence: Dict[int, int] = {}
    for image in images:
        for point_id in image.point3D_ids:
            if point_id >= 0:
                occurrence[int(point_id)] = occurrence.get(int(point_id), 0) + 1
    tracks = np.asarray([occurrence.get(int(point_id), 0) for point_id in point_ids])
    good = np.isfinite(xyz).all(axis=1) & (errors[:, 0] <= 4.0) & (tracks >= 3)
    points = xyz[good]
    center = np.median(points, axis=0)
    distance = np.linalg.norm(points - center, axis=1)
    points = points[distance <= np.percentile(distance, 85.0)]
    center = np.median(points, axis=0)

    poses = [c2w_cv(image) for image in images]
    centers = np.stack([pose[:3, 3] for pose in poses])
    forwards = np.stack([normalize(pose[:3, 2]) for pose in poses])
    up = normalize(-np.median(forwards, axis=0))
    offsets = centers - center
    heights = offsets @ up
    horizontal = offsets - heights[:, None] * up[None, :]
    radii = np.linalg.norm(horizontal, axis=1)
    e1 = normalize(horizontal[int(np.argmax(radii))])
    e2 = normalize(np.cross(up, e1))

    intrinsics = np.median(np.asarray([
        crop_intrinsics(cameras[image.camera_id]) for image in images
    ]), axis=0).tolist()
    return center, up, e1, e2, float(np.percentile(radii, 90)), float(
        np.median(heights)), intrinsics


def look_at_cv(eye: np.ndarray, target: np.ndarray, world_up: np.ndarray) -> np.ndarray:
    forward = normalize(target - eye)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        # A tiny deterministic tilt avoids the pole singularity.
        fallback = np.array([1.0, 0.0, 0.0])
        if abs(float(fallback @ forward)) > 0.9:
            fallback = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, fallback)
    right = normalize(right)
    down = normalize(np.cross(forward, right))
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 0] = right
    pose[:3, 1] = down
    pose[:3, 2] = forward
    pose[:3, 3] = eye
    return pose


def make_contact_sheet(rgb_dir: Path, metrics: Sequence[Dict[str, float]],
                       output: Path) -> None:
    indexes = np.linspace(0, len(metrics) - 1, 12, dtype=int).tolist()
    thumb_w, thumb_h = 416, 240
    label_h = 24
    canvas = Image.new("RGB", (thumb_w * 4, (thumb_h + label_h) * 3), "white")
    draw = ImageDraw.Draw(canvas)
    for slot, index in enumerate(indexes):
        row, col = divmod(slot, 4)
        x, y = col * thumb_w, row * (thumb_h + label_h)
        frame = Image.open(rgb_dir / f"{index:05d}.png").convert("RGB")
        canvas.paste(frame.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS),
                     (x, y + label_h))
        draw.text((x + 6, y + 5),
                  f"az {metrics[index]['azimuth_deg']:.0f} | alpha "
                  f"{metrics[index]['mean_opacity']:.2f}", fill="black")
    canvas.save(output)


def main() -> int:
    args = parse_args()
    if args.frames < 8:
        raise ValueError("--frames must be at least 8")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"

    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"output is not empty: {output}")
        shutil.rmtree(output)
    rgb_dir = output / "rgb"
    opacity_dir = output / "opacity"
    rgb_dir.mkdir(parents=True)
    opacity_dir.mkdir(parents=True)

    center, up, e1, e2, default_radius, default_height, intrinsics = robust_geometry(
        args.colmap_dir.resolve())
    if args.center:
        center = np.asarray(args.center, dtype=np.float64)
    radius = float(args.radius if args.radius is not None else default_radius)
    height = float(args.height if args.height is not None else default_height)
    intrinsics = [float(value) * args.focal_scale if index < 2 else float(value)
                  for index, value in enumerate(intrinsics)]
    target = center + args.target_up_offset * up

    splats = GsplatTrainer.load_checkpoint(str(args.checkpoint.resolve()), device=device)
    poses: List[np.ndarray] = []
    metrics: List[Dict[str, float]] = []
    with torch.inference_mode():
        for index in range(args.frames):
            if abs(args.azimuth_span - 360.0) < 1e-6:
                fraction = index / args.frames  # closed loop; do not duplicate frame zero
            else:
                fraction = index / max(args.frames - 1, 1)  # include both arc endpoints
            azimuth = args.start_azimuth + args.azimuth_span * fraction
            angle = math.radians(azimuth)
            eye = center + height * up + radius * (math.cos(angle) * e1 +
                                                    math.sin(angle) * e2)
            pose = look_at_cv(eye, target, up)
            rgb, alpha, _ = render(
                splats=splats,
                c2w=torch.tensor(pose, dtype=torch.float32, device=device),
                intrinsics=intrinsics,
                height=HEIGHT,
                width=WIDTH,
                far_plane=args.far_plane,
            )
            pixels = (rgb.permute(1, 2, 0).cpu().numpy() * 255.0).clip(
                0, 255).astype(np.uint8)
            alpha_np = alpha.cpu().numpy().astype(np.float32)
            Image.fromarray(pixels).save(rgb_dir / f"{index:05d}.png")
            np.save(opacity_dir / f"{index:05d}.npy", alpha_np)
            poses.append(pose)
            metrics.append({
                "frame": index,
                "azimuth_deg": float(azimuth % 360.0),
                "mean_opacity": float(alpha_np.mean()),
                "p10_opacity": float(np.percentile(alpha_np, 10)),
                "low_opacity_fraction": float(np.mean(alpha_np < 0.2)),
                "mean_luma": float(pixels.mean() / 255.0),
                "black_fraction": float(np.mean(pixels.mean(axis=2) < 8)),
            })
    np.save(output / "poses_c2w_cv.npy", np.stack(poses))
    np.save(output / "intrinsics.npy", np.asarray(intrinsics, dtype=np.float64))
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "colmap_dir": str(args.colmap_dir.resolve()),
        "frames": args.frames,
        "center": center.tolist(),
        "target": target.tolist(),
        "up": up.tolist(),
        "basis_e1": e1.tolist(),
        "basis_e2": e2.tolist(),
        "radius": radius,
        "height": height,
        "start_azimuth": args.start_azimuth,
        "azimuth_span": args.azimuth_span,
        "intrinsics": intrinsics,
        "gaussians": int(splats["means"].shape[0]),
        "mean_opacity": float(np.mean([item["mean_opacity"] for item in metrics])),
        "p10_frame_opacity": float(np.percentile(
            [item["mean_opacity"] for item in metrics], 10)),
        "max_black_fraction": float(max(item["black_fraction"] for item in metrics)),
        "metrics": metrics,
    }
    (output / "orbit_manifest.json").write_text(json.dumps(report, indent=2))
    make_contact_sheet(rgb_dir, metrics, output / "orbit_contact_sheet.png")
    print(json.dumps({key: report[key] for key in (
        "frames", "gaussians", "radius", "height", "mean_opacity",
        "p10_frame_opacity", "max_black_fraction")}, indent=2))
    print(f"Contact sheet: {output / 'orbit_contact_sheet.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
