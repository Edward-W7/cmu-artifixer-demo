#!/usr/bin/env python3
"""Run adaptive sparse CMU 3DGS attempts until the visual gate passes.

The default sequence first tries the desired K=6 at the normal 7k schedule,
then gives K=6 more optimization time before expanding view coverage.  Each
attempt is retained for diagnosis.  ``accepted_scene.json`` points to the only
attempt that should be sent to Track-B.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--colmap_dir", type=Path, required=True)
    p.add_argument("--image_dir", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--text_embedding", type=Path, required=True)
    p.add_argument("--scene_name", default="cmu_model2_sparse")
    p.add_argument("--target_segment", default="seg01")
    p.add_argument("--target_start", type=int, default=68)
    p.add_argument("--num_frames", type=int, default=17)
    p.add_argument("--attempts", default="6:7000,6:12000,10:7000,12:7000,16:7000",
                   help="comma-separated K:iterations attempts")
    p.add_argument("--expected_registered", type=int, default=204)
    p.add_argument("--target_guard", type=int, default=4)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=20260811)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def parse_attempts(value: str) -> list[tuple[int, int]]:
    attempts = []
    for item in value.split(","):
        try:
            k_text, iterations_text = item.strip().split(":", 1)
            k, iterations = int(k_text), int(iterations_text)
        except ValueError as exc:
            raise ValueError(f"invalid attempt {item!r}; expected K:iterations") from exc
        if k < 1 or iterations < 1:
            raise ValueError(f"attempt values must be positive: {item!r}")
        attempts.append((k, iterations))
    if not attempts:
        raise ValueError("--attempts is empty")
    return attempts


def main() -> int:
    args = parse_args()
    attempts = parse_attempts(args.attempts)
    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    worker = Path(__file__).with_name("prepare_cmu_sparse_demo.py")
    summaries = []
    accepted_path = output_root / "accepted_scene.json"
    if accepted_path.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"an accepted run already exists (pass --overwrite): {accepted_path}")
        accepted_path.unlink()

    for attempt_index, (k, iterations) in enumerate(attempts, start=1):
        attempt_name = f"attempt_{attempt_index:02d}_k{k}_i{iterations}"
        attempt_root = output_root / attempt_name
        scene_name = f"{args.scene_name}_k{k}"
        scene = attempt_root / scene_name
        gate_path = scene / "quality_gate.json"
        if attempt_root.exists() and any(attempt_root.iterdir()) and not args.overwrite:
            raise FileExistsError(
                f"attempt output already exists (pass --overwrite): {attempt_root}")
        if gate_path.exists() and args.overwrite:
            gate_path.unlink()
        command = [
            sys.executable, str(worker),
            "--colmap_dir", str(args.colmap_dir.resolve()),
            "--image_dir", str(args.image_dir.resolve()),
            "--output_dir", str(attempt_root),
            "--scene_name", scene_name,
            "--target_segment", args.target_segment,
            "--target_start", str(args.target_start),
            "--num_frames", str(args.num_frames),
            "--num_refs", str(k),
            "--target_guard", str(args.target_guard),
            "--expected_registered", str(args.expected_registered),
            "--iterations", str(iterations),
            "--gpu", str(args.gpu),
            "--seed", str(args.seed),
            "--text_embedding", str(args.text_embedding.resolve()),
        ]
        if args.overwrite:
            command.append("--overwrite")
        print("\n" + "=" * 72, flush=True)
        print(f"ADAPTIVE ATTEMPT {attempt_index}/{len(attempts)}: K={k}, "
              f"iterations={iterations}", flush=True)
        print("=" * 72, flush=True)
        result = subprocess.run(command, check=False)
        if not gate_path.is_file():
            raise RuntimeError(
                f"worker exited {result.returncode} without a gate report: {gate_path}")
        gate = json.loads(gate_path.read_text())
        split_info = json.loads((scene / "split_info.json").read_text())
        summary = {
            "attempt": attempt_index,
            "k": k,
            "iterations": iterations,
            "returncode": result.returncode,
            "scene_root": str(attempt_root),
            "scene_dir": str(scene),
            "checkpoint": split_info["checkpoint"],
            "ply": split_info.get("ply"),
            "gate": gate,
        }
        summaries.append(summary)
        (output_root / "attempts.json").write_text(json.dumps(summaries, indent=2))
        if gate["pass"]:
            accepted = {
                **summary,
                "note": (
                    "Automated gate passed. Inspect scene_dir/render_comparison.png for "
                    "recognizable CMU structure and useful artifacts, then pass "
                    "--scene_dir=scene_root to infer_benchmark; it contains one leaf."
                ),
            }
            accepted_path.write_text(json.dumps(accepted, indent=2))
            print(f"\nACCEPTED: K={k}, iterations={iterations}")
            print(f"Scene root for Track-B: {attempt_root}")
            print(f"Scene leaf: {scene}")
            print(f"Degraded 3D asset: {accepted['checkpoint']}")
            print(f"Manifest: {accepted_path}")
            return 0
        if gate.get("classification") == "too_clean":
            print("Attempt is recognizable but too clean. Stop: reduce iterations "
                  "instead of increasing K.")
            return 4
        if result.returncode not in (0, 3):
            raise RuntimeError(f"worker failed with exit code {result.returncode}")
        print(f"REJECTED ({gate['classification']}): {', '.join(gate['reasons'])}")

    print("No attempt passed. Do not run Track-B on these renders; inspect each "
          "render_comparison.png and revisit the target clip or COLMAP model.")
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
