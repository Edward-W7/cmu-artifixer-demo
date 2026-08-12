#!/usr/bin/env python3
"""Get the viewer's splat assets from the released asset bundle.

The viewer loads two derived forms of each splat, neither of which is in git
(~373 MB, largest single file 79 MB — that does not belong in history):

  *_web.ply    the source splat with spherical harmonics transposed from
               gsplat's coefficient-major layout into the channel-major layout
               INRIA-convention PLY parsers expect. No splats removed.
  *_sharp.ply  the same transpose plus a radius/opacity/scale filter that drops
               the oversized Gaussians which smear across frame.

Both are reproducible from the source `.ply` files in the release bundle, so the
release only has to carry the bundle. This script downloads it, extracts the
four source splats and the two preview videos, and regenerates the derived forms
with tools/clean_cmu_viewer_ply.py — the same code path that produced the
originals, rather than a second copy of the logic that could drift from it.

    python3 tools/fetch_viewer_assets.py
    python3 tools/fetch_viewer_assets.py --bundle ~/Downloads/CMU_Hammerschlag_180_Pairs.zip
    python3 tools/fetch_viewer_assets.py --url https://example.com/bundle.zip

The bundle can come from anywhere: a GitHub Release (the default), any direct
URL, or a local copy. Note that Google Drive is fine to hand a human but not to
point --url at: for files over about 100 MB Drive serves a virus-scan
confirmation page, so a plain HTTP fetch receives HTML rather than the archive.
Download it in a browser and use --bundle instead.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

REPO = "Edward-W7/cmu-artifixer-demo"
TAG = "assets-v1"
BUNDLE = "CMU_Hammerschlag_180_Pairs.zip"

# stem -> path inside the bundle
SPLATS = {
    "cmu_best_original": "pair_best/original/cmu_best_original.ply",
    "cmu_best_repaired": "pair_best/repaired/cmu_best_repaired.ply",
    "cmu_degraded_original": "pair_degraded/original/cmu_degraded_original.ply",
    "cmu_degraded_repaired": "pair_degraded/repaired/cmu_degraded_repaired.ply",
}
VIDEOS = {
    "best_pair_180.mp4": "previews/best_pair_180.mp4",
    "degraded_pair_180.mp4": "previews/degraded_pair_180.mp4",
}

HUGE = "1e12"  # a bound large enough to keep every splat
WEB_FLAGS = ["--radius", HUGE, "--min-height", "-" + HUGE, "--max-height", HUGE,
             "--min-opacity", "0", "--max-scale", HUGE, "--gsplat-sh-to-inria"]
SHARP_FLAGS = ["--radius", "12", "--min-height", "-40", "--max-height", "20",
               "--min-opacity", "0.02", "--max-scale", "1.0", "--gsplat-sh-to-inria"]


def download(url: str, target: Path) -> None:
    print(f"downloading {url}")
    temporary = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url) as response, temporary.open("wb") as handle:
        total = int(response.headers.get("content-length") or 0)
        got = 0
        while chunk := response.read(1 << 20):
            handle.write(chunk)
            got += len(chunk)
            if total:
                print(f"\r  {got / 1e6:6.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    # Rename only after a complete read, so an interrupted download can never
    # leave a truncated archive that fails halfway through extraction.
    temporary.replace(target)


def is_archive(path: Path) -> bool:
    """Sniff the magic bytes, so an HTML error page is caught before extraction."""
    return zipfile.is_zipfile(path) or tarfile.is_tarfile(path)


def extract(bundle: Path, into: Path) -> Path:
    """Unpack the bundle and return its root directory."""
    print(f"extracting {bundle.name}")
    if zipfile.is_zipfile(bundle):
        with zipfile.ZipFile(bundle) as archive:
            archive.extractall(into)
    else:
        with tarfile.open(bundle) as archive:
            archive.extractall(into)
    roots = [p for p in into.iterdir() if p.is_dir()]
    if len(roots) != 1:
        raise SystemExit(f"expected one top-level directory in the bundle, got {roots}")
    return roots[0]


def derive(script: Path, source: Path, target: Path, flags: list[str]) -> None:
    if target.exists() and target.stat().st_size > 0:
        print(f"  have  {target.name}")
        return
    print(f"  build {target.name} ...", end="", flush=True)
    result = subprocess.run([sys.executable, str(script), str(source), str(target), *flags],
                            capture_output=True, text=True)
    if result.returncode != 0:
        print(" FAILED")
        raise SystemExit(result.stderr.strip() or result.stdout.strip())
    print(f" {target.stat().st_size / 1e6:.0f} MB")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=REPO)
    p.add_argument("--tag", default=TAG)
    p.add_argument("--bundle", type=Path,
                   help="use a local bundle (.zip or .tar.gz) instead of downloading")
    p.add_argument("--url", help="download the bundle from this direct URL instead "
                                 "of the GitHub Release")
    p.add_argument("--dest", type=Path,
                   default=Path(__file__).resolve().parents[1] / "viewer" / "public" / "assets")
    p.add_argument("--keep-source", action="store_true",
                   help="also keep the unmodified source .ply files")
    args = p.parse_args()

    cleaner = Path(__file__).resolve().parent / "clean_cmu_viewer_ply.py"
    if not cleaner.exists():
        raise SystemExit(f"missing {cleaner}")
    args.dest.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cmu-assets-") as scratch:
        work = Path(scratch)
        if args.bundle:
            bundle = args.bundle.expanduser()
            if not bundle.exists():
                raise SystemExit(f"no such bundle: {bundle}")
        else:
            url = args.url or (f"https://github.com/{args.repo}/releases/download/"
                               f"{args.tag}/{BUNDLE}")
            bundle = work / (Path(urllib.parse.urlparse(url).path).name or BUNDLE)
            try:
                download(url, bundle)
            except urllib.error.HTTPError as error:
                raise SystemExit(
                    f"{error.code} {error.reason} for {url}\n"
                    f"Check that release '{args.tag}' exists and carries {BUNDLE}, "
                    f"or pass --bundle with a local copy.")
            if not is_archive(bundle):
                raise SystemExit(
                    f"{bundle.name} downloaded from {url} is not a zip or tar archive.\n"
                    "Hosts that gate large files behind a confirmation page (Google "
                    "Drive does this above ~100 MB) return HTML here. Download it in a "
                    "browser and pass --bundle instead.")

        root = extract(bundle, work)

        for name, relative in VIDEOS.items():
            source = root / relative
            if source.exists():
                shutil.copy2(source, args.dest / name)
                print(f"  copy  {name}")
            else:
                print(f"  WARN  {relative} missing from bundle")

        print("deriving viewer splats")
        for stem, relative in SPLATS.items():
            source = root / relative
            if not source.exists():
                print(f"  WARN  {relative} missing from bundle")
                continue
            derive(cleaner, source, args.dest / f"{stem}_web.ply", WEB_FLAGS)
            derive(cleaner, source, args.dest / f"{stem}_sharp.ply", SHARP_FLAGS)
            if args.keep_source:
                shutil.copy2(source, args.dest / f"{stem}.ply")

    print("\nAssets ready. Now: cd viewer && npm install && npm run dev")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
