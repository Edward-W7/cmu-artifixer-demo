#!/usr/bin/env python3
"""Stitch overlapping Track-B orbit windows and optionally preserve good pixels."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--orbit_dir", type=Path, required=True)
    p.add_argument("--pred_root", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--window_starts", default="0,16,32,48")
    p.add_argument("--mode", choices=("full", "opacity"), default="full")
    p.add_argument("--opacity_threshold", type=float, default=0.94)
    p.add_argument("--opacity_softness", type=float, default=0.18)
    p.add_argument("--minimum_repair_weight", type=float, default=0.0)
    p.add_argument("--mask_blur", type=float, default=2.0)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def prediction_leaf(window_root: Path) -> Path:
    direct = sorted(window_root.glob("*.png"))
    if direct:
        return window_root
    leaves = [path for path in window_root.rglob("*")
              if path.is_dir() and list(path.glob("*.png"))]
    if len(leaves) != 1:
        raise RuntimeError(f"expected one prediction leaf under {window_root}, got {leaves}")
    return leaves[0]


def contact_sheet(original_dir: Path, repaired_dir: Path, output: Path,
                  count: int) -> None:
    indexes = np.linspace(0, count - 1, 10, dtype=int).tolist()
    thumb_w, thumb_h = 332, 192
    label_w, label_h = 90, 24
    canvas = Image.new("RGB", (label_w + thumb_w * 5,
                               label_h * 2 + thumb_h * 4), "white")
    draw = ImageDraw.Draw(canvas)
    for slot, index in enumerate(indexes):
        block_row, col = divmod(slot, 5)
        base_y = block_row * (label_h + thumb_h * 2)
        x = label_w + col * thumb_w
        draw.text((x + 4, base_y + 5), f"frame {index:02d}", fill="black")
        original = Image.open(original_dir / f"{index:05d}.png").convert("RGB")
        repaired = Image.open(repaired_dir / f"{index:05d}.png").convert("RGB")
        canvas.paste(original.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS),
                     (x, base_y + label_h))
        canvas.paste(repaired.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS),
                     (x, base_y + label_h + thumb_h))
        if col == 0:
            draw.text((5, base_y + label_h + 8), "3DGS", fill="black")
            draw.text((5, base_y + label_h + thumb_h + 8), "repair", fill="black")
    canvas.save(output)


def main() -> int:
    args = parse_args()
    orbit = args.orbit_dir.resolve()
    output = args.output_dir.resolve()
    starts = [int(value) for value in args.window_starts.split(",") if value.strip()]
    total = len(list((orbit / "rgb").glob("*.png")))
    if total < 1:
        raise RuntimeError(f"no orbit frames under {orbit / 'rgb'}")
    if output.exists() and any(output.iterdir()):
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    repaired_dir = output / "repaired_2d"
    mask_dir = output / "repair_weight"
    repaired_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)

    predictions: Dict[int, List[np.ndarray]] = {index: [] for index in range(total)}
    for window_index, start in enumerate(starts):
        leaf = prediction_leaf(args.pred_root.resolve() / f"window_{window_index:02d}")
        paths = sorted(leaf.glob("*.png"))
        for local_index, path in enumerate(paths):
            global_index = start + local_index
            if global_index < total:
                predictions[global_index].append(load_rgb(path))

    missing = [index for index, values in predictions.items() if not values]
    if missing:
        raise RuntimeError(f"missing predictions for frames: {missing}")

    frame_metrics = []
    for index in range(total):
        original = load_rgb(orbit / "rgb" / f"{index:05d}.png")
        repaired = np.mean(np.stack(predictions[index]), axis=0)
        if args.mode == "full":
            weight = np.ones(original.shape[:2], dtype=np.float32)
        else:
            opacity = np.load(orbit / "opacity" / f"{index:05d}.npy").astype(np.float32)
            weight = np.clip((args.opacity_threshold - opacity) /
                             max(args.opacity_softness, 1e-6), 0.0, 1.0)
            weight = np.maximum(weight, args.minimum_repair_weight)
            if args.mask_blur > 0:
                mask_image = Image.fromarray((weight * 255).astype(np.uint8))
                mask_image = mask_image.filter(ImageFilter.GaussianBlur(args.mask_blur))
                weight = np.asarray(mask_image, dtype=np.float32) / 255.0
        combined = original * (1.0 - weight[..., None]) + repaired * weight[..., None]
        Image.fromarray((combined * 255).clip(0, 255).astype(np.uint8)).save(
            repaired_dir / f"{index:05d}.png")
        Image.fromarray((weight * 255).clip(0, 255).astype(np.uint8)).save(
            mask_dir / f"{index:05d}.png")
        frame_metrics.append({
            "frame": index,
            "prediction_count": len(predictions[index]),
            "mean_repair_weight": float(weight.mean()),
            "mean_absolute_change": float(np.abs(combined - original).mean()),
        })

    report = {
        "orbit_dir": str(orbit),
        "pred_root": str(args.pred_root.resolve()),
        "mode": args.mode,
        "frames": total,
        "mean_repair_weight": float(np.mean([
            item["mean_repair_weight"] for item in frame_metrics])),
        "mean_absolute_change": float(np.mean([
            item["mean_absolute_change"] for item in frame_metrics])),
        "metrics": frame_metrics,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "stitch_manifest.json").write_text(json.dumps(report, indent=2))
    contact_sheet(orbit / "rgb", repaired_dir, output / "repair_contact_sheet.png", total)
    print(json.dumps({key: report[key] for key in (
        "mode", "frames", "mean_repair_weight", "mean_absolute_change")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
