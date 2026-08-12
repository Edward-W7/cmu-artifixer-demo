#!/usr/bin/env python3
"""Export the center repaired object frame and its alpha mask."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prediction", type=Path, required=True)
    p.add_argument("--opacity", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--name", default="ganda")
    p.add_argument("--crop_size", type=int, default=480,
                   help="center square crop; use 0 to retain the full canvas")
    p.add_argument("--composite_background", choices=("none", "black", "white"),
                   default="none",
                   help="optionally apply the delivery mask to the repaired "
                        "RGB, removing hallucinations outside the object")
    p.add_argument("--write_rgba", action="store_true",
                   help="also write a transparent PNG using the delivery mask")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    with Image.open(args.prediction) as image:
        repaired = image.convert("RGB")
    opacity = np.load(args.opacity).astype(np.float32)
    if opacity.ndim == 3:
        opacity = np.squeeze(opacity)
    if opacity.shape != (repaired.height, repaired.width):
        raise ValueError(
            f"opacity {opacity.shape} does not match prediction "
            f"{(repaired.height, repaired.width)}"
        )
    mask = Image.fromarray(
        np.round(np.clip(opacity, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L"
    )

    if args.crop_size:
        size = args.crop_size
        if size > repaired.width or size > repaired.height:
            raise ValueError(f"crop {size} exceeds image size {repaired.size}")
        left = (repaired.width - size) // 2
        top = (repaired.height - size) // 2
        box = (left, top, left + size, top + size)
        repaired = repaired.crop(box)
        mask = mask.crop(box)

    if args.composite_background != "none":
        background_value = 0 if args.composite_background == "black" else 255
        background = Image.new("RGB", repaired.size, (background_value,) * 3)
        repaired = Image.composite(repaired, background, mask)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    repaired_path = args.output_dir / f"{args.name}_repaired.png"
    mask_path = args.output_dir / f"{args.name}_mask.png"
    repaired.save(repaired_path)
    mask.save(mask_path)
    if args.write_rgba:
        rgba_path = args.output_dir / f"{args.name}_rgba.png"
        rgba = repaired.convert("RGBA")
        rgba.putalpha(mask)
        rgba.save(rgba_path)
    print(repaired_path)
    print(mask_path)
    if args.write_rgba:
        print(rgba_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
