#!/usr/bin/env python3
"""Convert an existing Gaussian-splat orbit bundle into one inference scene.

This path is intentionally inference-only.  The bundle already contains novel
view RGB renders, rasterizer alpha, orbit poses, source photographs, and a
COLMAP model, so it must not be sent through Objaverse preprocessing or trained
as another splat.  ``gt_rgb`` is populated with loader-only artifact copies;
there is no ground truth at the novel orbit poses and metric evaluation is not
valid for the resulting scene.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from artifixer.metric_alignment import (
    qvec_to_so3,
    read_colmap_extrinsics_binary,
    read_colmap_intrinsics_binary,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle_dir", type=Path, required=True,
                   help="directory containing images.zip, sparse.zip, "
                        "newviews_gsplat.zip, orbit_poses.zip, and "
                        "world_transform.npy")
    p.add_argument("--output_root", type=Path, required=True,
                   help="parent directory for the emitted scene leaf")
    p.add_argument("--scene_name", default="ganda_demo")
    p.add_argument("--target_start", type=int, default=0,
                   help="first orbit render used as temporal input")
    p.add_argument("--num_frames", type=int, default=17)
    p.add_argument("--num_refs", type=int, default=6)
    p.add_argument("--ref_yaw_degrees", type=float, default=0.0,
                   help="optional world-Z yaw aligning transformed COLMAP "
                        "reference cameras with the orbit-render frame")
    p.add_argument("--conditioning_opacity", choices=("alpha", "ones"),
                   default="alpha",
                   help="use raster alpha normally, or all ones for a "
                        "fix-in-place pass while retaining alpha in object_mask/")
    p.add_argument("--mask_references", action="store_true",
                   help="remove source-photo backgrounds with prob_mask.zip; "
                        "useful for object-only delivery when reference "
                        "backgrounds conflict with the splat renders")
    p.add_argument("--target_width", type=int, default=832)
    p.add_argument("--target_height", type=int, default=480)
    p.add_argument("--text_embedding", type=Path, required=True,
                   help="real neutral umt5 embedding; never use a zero fallback")
    p.add_argument("--caption", default="A video of a scene.")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def _extract(bundle: Path, scratch: Path, archive: str) -> None:
    path = bundle / archive
    if not path.is_file():
        raise FileNotFoundError(path)
    with zipfile.ZipFile(path) as zf:
        zf.extractall(scratch)


def _as_4x4_c2w(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape == (4, 4):
        return pose.copy()
    if pose.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3] = pose
        return out
    raise ValueError(f"expected a 3x4 or 4x4 pose, got {pose.shape}")


def _validate_standard_c2w(c2w: np.ndarray) -> np.ndarray:
    """Validate an OpenCV/standard c2w for the Track-B scene contract.

    The source orbit and COLMAP poses are already OpenCV c2w (+Z forward).
    Track-B's actual Objaverse training scenes write this standard convention
    directly to cameras.json (preprocess_objaverse.py lines 420-438).  Flipping
    these matrices to OpenGL here reverses the conditioning rays relative to
    the convention learned by the model.
    """
    out = np.asarray(c2w, dtype=np.float64).copy()
    det = float(np.linalg.det(out[:3, :3]))
    if not np.isfinite(out).all() or abs(det - 1.0) > 1e-3:
        raise ValueError(f"invalid standard c2w (det={det})")
    return out


def _camera_intrinsics(camera) -> tuple[float, float, float, float]:
    params = np.asarray(camera.params, dtype=np.float64)
    if camera.model == "SIMPLE_PINHOLE":
        f, cx, cy = params[:3]
        return float(f), float(f), float(cx), float(cy)
    if camera.model == "PINHOLE":
        fx, fy, cx, cy = params[:4]
        return float(fx), float(fy), float(cx), float(cy)
    raise ValueError(
        f"source camera model {camera.model} is distorted; undistort the "
        "source photographs before using this adapter"
    )


def _closest_covering_refs(
    ref_centers: np.ndarray,
    target_centers: np.ndarray,
    count: int,
) -> list[int]:
    """Pick one nearby unused source camera for evenly spaced target anchors."""
    count = min(count, len(ref_centers))
    anchors = np.linspace(0, len(target_centers) - 1, count).round().astype(int)
    available = set(range(len(ref_centers)))
    selected: list[int] = []
    for anchor in anchors:
        idx = min(
            available,
            key=lambda i: float(np.linalg.norm(ref_centers[i] - target_centers[anchor])),
        )
        selected.append(idx)
        available.remove(idx)
    return selected


def _letterbox_geometry(
    source_size: tuple[int, int], target_size: tuple[int, int]
) -> tuple[int, int, float, float, int, int]:
    source_w, source_h = source_size
    target_w, target_h = target_size
    scale = min(target_w / source_w, target_h / source_h)
    resized_w = int(round(source_w * scale))
    resized_h = int(round(source_h * scale))
    pad_x = (target_w - resized_w) // 2
    pad_y = (target_h - resized_h) // 2
    return resized_w, resized_h, resized_w / source_w, resized_h / source_h, pad_x, pad_y


def _write_rgb(
    src: Path,
    dst: Path,
    target_size: tuple[int, int],
    mask_src: Path | None = None,
) -> tuple[float, float, int, int]:
    with Image.open(src) as image:
        rgb = image.convert("RGB")
        if mask_src is not None:
            with Image.open(mask_src) as mask_image:
                mask = mask_image.convert("L")
                if mask.size != rgb.size:
                    mask = mask.resize(rgb.size, Image.Resampling.BILINEAR)
                rgb = Image.composite(rgb, Image.new("RGB", rgb.size), mask)
        resized_w, resized_h, sx, sy, pad_x, pad_y = _letterbox_geometry(
            rgb.size, target_size
        )
        resized = rgb.resize((resized_w, resized_h), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", target_size, (0, 0, 0))
        canvas.paste(resized, (pad_x, pad_y))
        canvas.save(dst)
    return sx, sy, pad_x, pad_y


def main() -> int:
    args = parse_args()
    if args.num_frames < 1 or (args.num_frames - 1) % 4:
        raise ValueError("num_frames must satisfy (F - 1) % 4 == 0")
    if args.num_refs < 1:
        raise ValueError("num_refs must be positive")

    bundle = args.bundle_dir.expanduser().resolve()
    embedding = args.text_embedding.expanduser().resolve()
    if not embedding.is_file():
        raise FileNotFoundError(embedding)
    world_path = bundle / "world_transform.npy"
    if not world_path.is_file():
        raise FileNotFoundError(world_path)

    leaf = args.output_root.expanduser().resolve() / args.scene_name
    if leaf.exists():
        if not args.overwrite:
            raise FileExistsError(f"{leaf} exists; pass --overwrite to replace it")
        shutil.rmtree(leaf)
    for subdir in ("artifact_rgb", "gt_rgb", "opacity", "object_mask", "ref_rgb"):
        (leaf / subdir).mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="artifixer_object_") as tmp:
        scratch = Path(tmp)
        for archive in (
            "images.zip", "sparse.zip", "newviews_gsplat.zip", "orbit_poses.zip"
        ):
            _extract(bundle, scratch, archive)
        if args.mask_references:
            _extract(bundle, scratch, "prob_mask.zip")

        render_dir = scratch / "newviews_gsplat"
        orbit_dir = scratch / "orbit_poses"
        image_dir = scratch / "images"
        ref_mask_dir = scratch / "prob_mask" / "png"
        sparse_dir = scratch / "sparse" / "0"

        poses_cv = np.load(orbit_dir / "poses.npy")
        K = np.load(orbit_dir / "K.npy").astype(np.float64)
        if K.shape != (3, 3):
            raise ValueError(f"expected 3x3 target K, got {K.shape}")
        stop = args.target_start + args.num_frames
        if args.target_start < 0 or stop > len(poses_cv):
            raise ValueError(
                f"target window [{args.target_start}:{stop}) outside {len(poses_cv)} poses"
            )
        target_poses_cv = [
            _as_4x4_c2w(poses_cv[i]) for i in range(args.target_start, stop)
        ]

        # Match the 832x480 training canvas without geometrically squashing the
        # square object render. The delivered frame can be cropped back to the
        # centered square after inference.
        first_rgb = render_dir / f"view{args.target_start:04d}_rgb.jpg"
        with Image.open(first_rgb) as image:
            source_target_size = image.size
        target_size = (args.target_width, args.target_height)
        width, height = target_size
        _, _, target_sx, target_sy, target_pad_x, target_pad_y = _letterbox_geometry(
            source_target_size, target_size
        )

        target_cameras: dict[str, dict] = {}
        for local_idx, original_idx in enumerate(range(args.target_start, stop)):
            rgb_path = render_dir / f"view{original_idx:04d}_rgb.jpg"
            alpha_path = render_dir / f"view{original_idx:04d}_alpha.png"
            if not rgb_path.is_file() or not alpha_path.is_file():
                raise FileNotFoundError(f"missing RGB/alpha for view {original_idx:04d}")
            name = f"{local_idx:05d}"
            _write_rgb(rgb_path, leaf / "artifact_rgb" / f"{name}.png", target_size)
            shutil.copy2(leaf / "artifact_rgb" / f"{name}.png",
                         leaf / "gt_rgb" / f"{name}.png")
            with Image.open(alpha_path) as alpha_image:
                alpha_l = alpha_image.convert("L")
                resized_w, resized_h, _, _, pad_x, pad_y = _letterbox_geometry(
                    alpha_l.size, target_size
                )
                resized_alpha = alpha_l.resize(
                    (resized_w, resized_h), Image.Resampling.BILINEAR
                )
                alpha_canvas = Image.new("L", target_size, 0)
                alpha_canvas.paste(resized_alpha, (pad_x, pad_y))
                alpha = np.asarray(alpha_canvas, dtype=np.float32) / 255.0
            np.save(leaf / "object_mask" / f"{name}.npy", alpha)
            conditioning_opacity = (
                np.ones_like(alpha) if args.conditioning_opacity == "ones" else alpha
            )
            np.save(leaf / "opacity" / f"{name}.npy", conditioning_opacity)
            c2w_standard = _validate_standard_c2w(target_poses_cv[local_idx])
            target_cameras[str(local_idx)] = {
                "intrinsics": [
                    float(K[0, 0] * target_sx),
                    float(K[1, 1] * target_sy),
                    float(K[0, 2] * target_sx + target_pad_x),
                    float(K[1, 2] * target_sy + target_pad_y),
                ],
                "c2w": c2w_standard.tolist(),
                "original_index": int(original_idx),
            }

        images = read_colmap_extrinsics_binary(sparse_dir / "images.bin")
        cameras = read_colmap_intrinsics_binary(sparse_dir / "cameras.bin")
        world = np.load(world_path).astype(np.float64)
        if world.shape != (4, 4):
            raise ValueError(f"expected 4x4 world transform, got {world.shape}")
        A = world[:3, :3]
        sim_scale = float(np.cbrt(np.linalg.det(A)))
        if sim_scale <= 0:
            raise ValueError(f"world transform has non-positive scale {sim_scale}")
        world_rotation = A / sim_scale
        if not np.allclose(world_rotation.T @ world_rotation, np.eye(3), atol=1e-3):
            raise ValueError("world transform linear part is not a similarity rotation")
        yaw = np.deg2rad(args.ref_yaw_degrees)
        yaw_rotation = np.array([
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        ref_records = []
        for image in images:
            camera = cameras[image.camera_id]
            R_w2c = qvec_to_so3(image.qvec)
            R_c2w = R_w2c.T
            center = -R_c2w @ image.tvec
            transformed = np.eye(4, dtype=np.float64)
            transformed[:3, :3] = yaw_rotation @ world_rotation @ R_c2w
            transformed[:3, 3] = yaw_rotation @ (A @ center + world[:3, 3])
            source_path = image_dir / image.name
            if not source_path.is_file():
                source_path = image_dir / Path(image.name).name
            if not source_path.is_file():
                raise FileNotFoundError(f"COLMAP source image missing: {image.name}")
            ref_records.append((image, camera, transformed, source_path))

        target_centers = np.stack([p[:3, 3] for p in target_poses_cv])
        ref_centers = np.stack([r[2][:3, 3] for r in ref_records])
        chosen = _closest_covering_refs(ref_centers, target_centers, args.num_refs)

        ref_cameras: dict[str, dict] = {}
        for local_idx, record_idx in enumerate(chosen):
            image, camera, c2w_cv, source_path = ref_records[record_idx]
            fx, fy, cx, cy = _camera_intrinsics(camera)
            ref_mask_path = None
            if args.mask_references:
                ref_mask_path = ref_mask_dir / f"{source_path.stem}.png"
                if not ref_mask_path.is_file():
                    raise FileNotFoundError(
                        f"source reference mask missing: {ref_mask_path}"
                    )
            sx, sy, pad_x, pad_y = _write_rgb(
                source_path,
                leaf / "ref_rgb" / f"{local_idx:05d}.png",
                target_size,
                mask_src=ref_mask_path,
            )
            ref_cameras[str(local_idx)] = {
                "intrinsics": [
                    fx * sx, fy * sy, cx * sx + pad_x, cy * sy + pad_y,
                ],
                "c2w": _validate_standard_c2w(c2w_cv).tolist(),
                "original_index": int(image.id),
                "source_name": image.name,
            }

    cameras_json = {
        "strategy": "adversarial",
        "source": "existing_gsplat_bundle",
        "uid": args.scene_name,
        "target_cameras": target_cameras,
        "ref_cameras": ref_cameras,
    }
    (leaf / "cameras.json").write_text(json.dumps(cameras_json, indent=2))
    (leaf / "split_info.json").write_text(json.dumps({
        "source": "existing_gsplat_bundle",
        "inference_only": True,
        "has_ground_truth": False,
        "gt_rgb_role": "loader_placeholder_copy_of_artifact_rgb",
        "target_start": args.target_start,
        "num_frames": args.num_frames,
        "num_refs": len(ref_cameras),
        "ref_yaw_degrees": args.ref_yaw_degrees,
        "conditioning_opacity": args.conditioning_opacity,
        "masked_references": args.mask_references,
        "center_output_index": args.num_frames // 2,
    }, indent=2))
    (leaf / "caption.txt").write_text(args.caption + "\n")
    shutil.copy2(embedding, leaf / "text_embedding.pt")

    print(f"wrote inference scene: {leaf}")
    print(f"targets: {len(target_cameras)} at {width}x{height}")
    print(f"references: {len(ref_cameras)} at {width}x{height}")
    print(f"deliver repaired frame: {args.num_frames // 2:05d}.png")
    print(f"delivery mask: object_mask/{args.num_frames // 2:05d}.npy")
    print("NOTE: gt_rgb contains placeholders; do not run PSNR/SSIM evaluation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
