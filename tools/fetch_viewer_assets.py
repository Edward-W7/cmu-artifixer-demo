#!/usr/bin/env python3
"""Download the splat assets the viewer needs into viewer/public/assets/.

The assets are ~373 MB and deliberately not in git: the largest single file is
79 MB, and committing them would put that in the history permanently, paid on
every clone. They live on a GitHub Release instead, which is outside git history
and allows 2 GB per file.

    python3 tools/fetch_viewer_assets.py
    python3 tools/fetch_viewer_assets.py --tag assets-v1 --repo Edward-W7/cmu-artifixer-demo

Only `_sharp` and the two videos are needed to run the page as configured.
`_web` is what the Raw toggle loads, so skip it with --no-raw if you only want
the default Clean view and want to move 209 MB less.
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = "Edward-W7/cmu-artifixer-demo"
TAG = "assets-v1"

# Clean view — what the page loads by default.
SHARP = [
    "cmu_best_original_sharp.ply",
    "cmu_best_repaired_sharp.ply",
    "cmu_degraded_original_sharp.ply",
    "cmu_degraded_repaired_sharp.ply",
]
# Raw toggle.
RAW = [
    "cmu_best_original_web.ply",
    "cmu_best_repaired_web.ply",
    "cmu_degraded_original_web.ply",
    "cmu_degraded_repaired_web.ply",
]
VIDEOS = ["best_pair_180.mp4", "degraded_pair_180.mp4"]


def download(url: str, target: Path) -> bool:
    if target.exists() and target.stat().st_size > 0:
        print(f"  have  {target.name} ({target.stat().st_size / 1e6:.0f} MB)")
        return True
    print(f"  get   {target.name} ...", end="", flush=True)
    temporary = target.with_suffix(target.suffix + ".part")
    try:
        with urllib.request.urlopen(url) as response, temporary.open("wb") as handle:
            total = 0
            while chunk := response.read(1 << 20):
                handle.write(chunk)
                total += len(chunk)
        # Rename only after a complete read, so an interrupted download never
        # leaves a truncated .ply that the viewer would fail to parse.
        temporary.replace(target)
        print(f" {total / 1e6:.0f} MB")
        return True
    except urllib.error.HTTPError as error:
        temporary.unlink(missing_ok=True)
        print(f" FAILED ({error.code} {error.reason})")
        return False
    except OSError as error:
        temporary.unlink(missing_ok=True)
        print(f" FAILED ({error})")
        return False


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=REPO)
    p.add_argument("--tag", default=TAG)
    p.add_argument("--no-raw", action="store_true",
                   help="skip the _web files the Raw toggle uses (saves 209 MB)")
    p.add_argument("--dest", type=Path,
                   default=Path(__file__).resolve().parents[1] / "viewer" / "public" / "assets")
    args = p.parse_args()

    wanted = SHARP + VIDEOS + ([] if args.no_raw else RAW)
    args.dest.mkdir(parents=True, exist_ok=True)
    base = f"https://github.com/{args.repo}/releases/download/{args.tag}"
    print(f"{len(wanted)} files -> {args.dest}")

    failed = [name for name in wanted if not download(f"{base}/{name}", args.dest / name)]
    if failed:
        print(f"\n{len(failed)} file(s) failed: {', '.join(failed)}", file=sys.stderr)
        print(f"Check that release '{args.tag}' exists at "
              f"https://github.com/{args.repo}/releases and carries these names.",
              file=sys.stderr)
        return 1
    print("\nAll assets present. Now: cd viewer && npm install && npm run dev")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
