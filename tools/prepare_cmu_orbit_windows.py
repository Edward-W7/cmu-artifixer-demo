#!/usr/bin/env python3
"""Convert a rendered CMU orbit into parallel 17-frame Track-B windows."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from artifixer.metric_alignment import (  # noqa: E402
    qvec_to_so3,
    read_colmap_extrinsics_binary,
    read_colmap_intrinsics_binary,
)


WIDTH = 832
HEIGHT = 480


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--orbit_dir", type=Path, required=True)
    p.add_argument("--colmap_dir", type=Path, required=True)
    p.add_argument("--image_dir", type=Path, required=True)
    p.add_argument("--output_root", type=Path, required=True)
    p.add_argument("--text_embedding", type=Path, required=True)
    p.add_argument("--window_starts", default="0,16,32,48")
    p.add_argument("--num_frames", type=int, default=17)
    p.add_argument("--num_refs", type=int, default=6)
    p.add_argument("--caption", default=(
        "An aerial drone video of Hammerschlag Hall and the surrounding "
        "Carnegie Mellon University campus."))
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def normalize(value: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(value))
    return value / max(norm, 1e-12)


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
        crop_h = height
        crop_w = round(height * target_aspect)
    else:
        crop_w = width
        crop_h = round(width / target_aspect)
    left = (width - crop_w) // 2
    top = (height - crop_h) // 2
    return left, top, left + crop_w, top + crop_h


def transformed_intrinsics(camera) -> List[float]:
    fx, fy, cx, cy = camera_intrinsics(camera)
    left, top, right, bottom = crop_box(camera.width, camera.height)
    return [
        fx * WIDTH / (right - left),
        fy * HEIGHT / (bottom - top),
        (cx - left) * WIDTH / (right - left),
        (cy - top) * HEIGHT / (bottom - top),
    ]


def resolve_image(root: Path, image) -> Path:
    path = root / image.name
    if path.is_file():
        return path
    path = root / Path(image.name).name
    if path.is_file():
        return path
    raise FileNotFoundError(image.name)


def write_ref(source: Path, camera, destination: Path) -> None:
    with Image.open(source) as image:
        image = image.convert("RGB").crop(crop_box(camera.width, camera.height))
        image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS).save(destination)


def select_references(images: Sequence, target_poses: np.ndarray,
                      count: int) -> List:
    target_centers = target_poses[:, :3, 3]
    target_forwards = np.stack([normalize(pose[:3, 2]) for pose in target_poses])
    candidates = []
    for image in images:
        pose = c2w_cv(image)
        center_distance = float(np.linalg.norm(
            target_centers - pose[:3, 3], axis=1).min())
        direction_cost = float(np.min(1.0 - target_forwards @ normalize(pose[:3, 2])))
        candidates.append({
            "image": image,
            "pose": pose,
            "distance": center_distance,
            "direction_cost": direction_cost,
        })
    distance_scale = max(float(np.median([item["distance"] for item in candidates])), 1e-6)
    for item in candidates:
        item["quality"] = item["distance"] / distance_scale + 2.0 * item["direction_cost"]
    pool = sorted(candidates, key=lambda item: item["quality"])[:max(40, count * 5)]
    selected = [pool.pop(0)]
    while pool and len(selected) < count:
        best_index = 0
        best_score = -float("inf")
        for index, item in enumerate(pool):
            diversity = min(
                np.linalg.norm(item["pose"][:3, 3] - chosen["pose"][:3, 3])
                + 2.0 * (1.0 - float(normalize(item["pose"][:3, 2]) @
                                           normalize(chosen["pose"][:3, 2])))
                for chosen in selected
            )
            score = diversity - 0.25 * item["quality"]
            if score > best_score:
                best_index, best_score = index, score
        selected.append(pool.pop(best_index))
    return [item["image"] for item in selected]


def main() -> int:
    args = parse_args()
    starts = [int(value) for value in args.window_starts.split(",") if value.strip()]
    orbit = args.orbit_dir.resolve()
    output = args.output_root.resolve()
    poses = np.load(orbit / "poses_c2w_cv.npy").astype(np.float64)
    intrinsics = np.load(orbit / "intrinsics.npy").astype(np.float64).tolist()
    images = read_colmap_extrinsics_binary(args.colmap_dir.resolve() / "images.bin")
    cameras = read_colmap_intrinsics_binary(args.colmap_dir.resolve() / "cameras.bin")
    if not args.text_embedding.is_file():
        raise FileNotFoundError(args.text_embedding)

    manifest = {"orbit_dir": str(orbit), "windows": []}
    for window_index, start in enumerate(starts):
        end = start + args.num_frames
        if end > len(poses):
            raise ValueError(f"window {start}:{end} exceeds {len(poses)} orbit frames")
        window_root = output / f"window_{window_index:02d}"
        leaf = window_root / f"hammerschlag_orbit_w{window_index:02d}"
        if leaf.exists() and args.overwrite:
            shutil.rmtree(leaf)
        for name in ("artifact_rgb", "gt_rgb", "opacity", "ref_rgb"):
            (leaf / name).mkdir(parents=True, exist_ok=True)

        window_poses = poses[start:end]
        refs = select_references(images, window_poses, args.num_refs)
        target_cameras: Dict[str, Dict] = {}
        for local_index, source_index in enumerate(range(start, end)):
            shutil.copy2(orbit / "rgb" / f"{source_index:05d}.png",
                         leaf / "artifact_rgb" / f"{local_index:05d}.png")
            shutil.copy2(orbit / "rgb" / f"{source_index:05d}.png",
                         leaf / "gt_rgb" / f"{local_index:05d}.png")
            shutil.copy2(orbit / "opacity" / f"{source_index:05d}.npy",
                         leaf / "opacity" / f"{local_index:05d}.npy")
            target_cameras[str(local_index)] = {
                "intrinsics": intrinsics,
                "c2w": poses[source_index].tolist(),
                "original_index": source_index,
            }

        ref_cameras: Dict[str, Dict] = {}
        for ref_index, image in enumerate(refs):
            camera = cameras[image.camera_id]
            write_ref(resolve_image(args.image_dir.resolve(), image), camera,
                      leaf / "ref_rgb" / f"{ref_index:05d}.png")
            ref_cameras[str(ref_index)] = {
                "intrinsics": transformed_intrinsics(camera),
                "c2w": c2w_cv(image).tolist(),
                "original_index": int(image.id),
                "source_name": image.name,
            }

        cameras_json = {
            "strategy": "adversarial",
            "source": "cmu_hammerschlag_orbit",
            "uid": leaf.name,
            "target_cameras": target_cameras,
            "ref_cameras": ref_cameras,
        }
        (leaf / "cameras.json").write_text(json.dumps(cameras_json, indent=2))
        (leaf / "caption.txt").write_text(args.caption + "\n")
        shutil.copy2(args.text_embedding.resolve(), leaf / "text_embedding.pt")
        (leaf / "split_info.json").write_text(json.dumps({
            "orbit_source_start": start,
            "orbit_source_end_exclusive": end,
            "reference_names": [image.name for image in refs],
            "qualitative_only": True,
        }, indent=2))
        manifest["windows"].append({
            "index": window_index,
            "start": start,
            "end_exclusive": end,
            "root": str(window_root),
            "leaf": str(leaf),
            "refs": [image.name for image in refs],
        })
        print(f"window {window_index}: orbit {start}:{end} -> {leaf}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "windows_manifest.json").write_text(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
