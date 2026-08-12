#!/usr/bin/env python3
"""Measure orbit coverage of a COLMAP reconstruction around its robust center.

The report is intentionally geometry-only.  It estimates a local world-up from
the registered camera viewing directions, rejects sparse-point outliers, and
reports the largest unsupported azimuth gap around the reconstructed subject.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from artifixer.metric_alignment import (  # noqa: E402
    qvec_to_so3,
    read_colmap_extrinsics_binary,
    read_colmap_points3D_binary,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--colmap_dir", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--max_point_error", type=float, default=4.0)
    p.add_argument("--min_track", type=int, default=3)
    return p.parse_args()


def c2w_cv(image) -> np.ndarray:
    r_w2c = qvec_to_so3(image.qvec)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = r_w2c.T
    out[:3, 3] = -r_w2c.T @ image.tvec
    return out


def normalize(value: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(value))
    if norm < 1e-12:
        raise ValueError("cannot normalize a zero vector")
    return value / norm


def circular_stats(angles: Iterable[float]) -> Dict[str, object]:
    degrees = sorted(float(math.degrees(a) % 360.0) for a in angles)
    if not degrees:
        return {"count": 0}
    wrapped = degrees + [degrees[0] + 360.0]
    gaps = [wrapped[i + 1] - wrapped[i] for i in range(len(degrees))]
    index = int(np.argmax(gaps))
    occupied_bins = sorted({int(value // 15.0) for value in degrees})
    return {
        "count": len(degrees),
        "azimuth_min_deg": degrees[0],
        "azimuth_max_deg": degrees[-1],
        "largest_gap_deg": gaps[index],
        "largest_gap_start_deg": degrees[index],
        "largest_gap_end_deg": wrapped[index + 1] % 360.0,
        "covered_arc_deg": 360.0 - gaps[index],
        "occupied_15deg_bins": len(occupied_bins),
        "occupied_bin_ids": occupied_bins,
    }


def main() -> int:
    args = parse_args()
    model = args.colmap_dir.resolve()
    images = read_colmap_extrinsics_binary(model / "images.bin")
    point_ids, xyz, _, errors = read_colmap_points3D_binary(model / "points3D.bin")
    if not images or len(xyz) == 0:
        raise RuntimeError("empty COLMAP model")

    occurrence: Dict[int, int] = {}
    for image in images:
        for point_id in image.point3D_ids:
            if point_id >= 0:
                occurrence[int(point_id)] = occurrence.get(int(point_id), 0) + 1
    tracks = np.asarray([occurrence.get(int(point_id), 0) for point_id in point_ids])
    good = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(errors[:, 0])
        & (errors[:, 0] <= args.max_point_error)
        & (tracks >= args.min_track)
    )
    stable = xyz[good]
    if len(stable) < 100:
        raise RuntimeError(f"only {len(stable)} stable sparse points")

    # Two robust passes remove the horizon/background points that otherwise
    # move the orbit center far outside the actual campus reconstruction.
    center = np.median(stable, axis=0)
    distances = np.linalg.norm(stable - center, axis=1)
    stable = stable[distances <= np.percentile(distances, 85.0)]
    center = np.median(stable, axis=0)

    poses = [c2w_cv(image) for image in images]
    camera_centers = np.stack([pose[:3, 3] for pose in poses])
    forwards = np.stack([normalize(pose[:3, 2]) for pose in poses])
    # Registered aerial cameras look toward the ground.  The opposite of their
    # robust mean forward direction is therefore the local scene-up axis.
    up = normalize(-np.median(forwards, axis=0))

    offsets = camera_centers - center
    heights = offsets @ up
    horizontal = offsets - heights[:, None] * up[None, :]
    radii = np.linalg.norm(horizontal, axis=1)
    nonzero = np.flatnonzero(radii > np.percentile(radii, 20.0))
    e1 = normalize(horizontal[int(nonzero[0])])
    e2 = normalize(np.cross(up, e1))
    angles = np.arctan2(horizontal @ e2, horizontal @ e1)

    per_segment: Dict[str, List[float]] = {}
    for image, angle in zip(images, angles):
        segment = Path(image.name).parent.name or "."
        per_segment.setdefault(segment, []).append(float(angle))

    report = {
        "colmap_dir": str(model),
        "registered_images": len(images),
        "sparse_points": len(xyz),
        "stable_points": len(stable),
        "center": center.tolist(),
        "up": up.tolist(),
        "basis_e1": e1.tolist(),
        "basis_e2": e2.tolist(),
        "camera_radius": {
            "p10": float(np.percentile(radii, 10)),
            "median": float(np.median(radii)),
            "p90": float(np.percentile(radii, 90)),
        },
        "camera_height": {
            "p10": float(np.percentile(heights, 10)),
            "median": float(np.median(heights)),
            "p90": float(np.percentile(heights, 90)),
        },
        "all_cameras": circular_stats(angles),
        "segments": {
            name: circular_stats(values) for name, values in sorted(per_segment.items())
        },
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
