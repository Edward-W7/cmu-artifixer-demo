#!/usr/bin/env python3
"""Create non-destructive viewer-only crops of CMU Gaussian-splat PLY files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


CENTER = np.array([0.6373363871, 1.0250657378, 14.9868418753])
UP = np.array([-0.0965306264, 0.0760607319, -0.9924195702])


def read_ply(path: Path):
    with path.open("rb") as handle:
        header_lines = []
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"Missing end_header in {path}")
            header_lines.append(line)
            if line == b"end_header\n":
                break
        header = b"".join(header_lines).decode("ascii")
        count = int(next(x.split()[-1] for x in header.splitlines() if x.startswith("element vertex")))
        properties = [x.split()[-1] for x in header.splitlines() if x.startswith("property float")]
        data = np.fromfile(handle, dtype="<f4", count=count * len(properties)).reshape(count, len(properties))
    return header, properties, data


def write_ply(path: Path, header: str, data: np.ndarray):
    lines = header.splitlines()
    lines = [f"element vertex {len(data)}" if x.startswith("element vertex") else x for x in lines]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(("\n".join(lines) + "\n").encode("ascii"))
        np.asarray(data, dtype="<f4").tofile(handle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--radius", type=float, default=20.0)
    parser.add_argument("--min-height", type=float, default=-40.0)
    parser.add_argument("--max-height", type=float, default=20.0)
    parser.add_argument("--min-opacity", type=float, default=0.01)
    parser.add_argument("--max-scale", type=float, default=3.0)
    parser.add_argument(
        "--gsplat-wxyz-to-web-xyzw",
        action="store_true",
        help="Reorder rot_0..3 from gsplat wxyz into the web viewer's xyzw convention",
    )
    parser.add_argument(
        "--gsplat-sh-to-inria",
        action="store_true",
        help="Reorder coefficient-major gsplat SH fields into channel-major INRIA PLY fields",
    )
    args = parser.parse_args()

    header, properties, data = read_ply(args.input)
    index = {name: i for i, name in enumerate(properties)}
    xyz = data[:, [index["x"], index["y"], index["z"]]]
    delta = xyz - CENTER
    height = delta @ UP
    radius = np.linalg.norm(delta - height[:, None] * UP, axis=1)
    opacity = 1.0 / (1.0 + np.exp(-data[:, index["opacity"]]))
    scale = np.exp(data[:, [index["scale_0"], index["scale_1"], index["scale_2"]]]).max(axis=1)
    keep = (
        (radius <= args.radius)
        & (height >= args.min_height)
        & (height <= args.max_height)
        & (opacity >= args.min_opacity)
        & (scale <= args.max_scale)
    )
    output = data[keep].copy()
    if args.gsplat_wxyz_to_web_xyzw:
        rotation_columns = [index[f"rot_{i}"] for i in range(4)]
        wxyz = output[:, rotation_columns].copy()
        output[:, rotation_columns] = wxyz[:, [1, 2, 3, 0]]
    if args.gsplat_sh_to_inria:
        sh_names = sorted(
            (name for name in properties if name.startswith("f_rest_")),
            key=lambda name: int(name.rsplit("_", 1)[1]),
        )
        if len(sh_names) % 3:
            raise ValueError(f"Expected SH field count divisible by 3, got {len(sh_names)}")
        sh_columns = [index[name] for name in sh_names]
        coefficient_major = output[:, sh_columns].copy().reshape(len(output), -1, 3)
        output[:, sh_columns] = coefficient_major.transpose(0, 2, 1).reshape(len(output), -1)
    write_ply(args.output, header, output)
    print(f"{args.input.name}: kept {keep.sum():,}/{len(keep):,} splats ({keep.mean():.1%}) -> {args.output}")


if __name__ == "__main__":
    main()
