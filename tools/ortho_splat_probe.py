#!/usr/bin/env python3
"""Render a Gaussian-splat PLY orthographically on the CPU, RGB and alpha.

Written to answer one question without a GPU: *from this direction, does the
surface actually close, or are there holes?*

The alpha channel is the diagnostic. Accumulated alpha is order-independent —
`1 - prod(1 - a_i)` does not care which Gaussian is in front — so coverage can
be computed exactly by scattering `log(1 - a_i G_i)` and exponentiating once.
Colour needs depth order and is approximated by front-to-back compositing over
depth-sorted chunks, which is accurate enough to look at.

Angles are given in the **web viewer's** convention, which this tool reproduces
exactly: polar measured from the campus normal, azimuth measured from viewer +Z
toward viewer +X. `--polar 13.49` is the orbit the assets were built for.

    python3 tools/ortho_splat_probe.py asset.ply --out probe --polar 13.49
    python3 tools/ortho_splat_probe.py asset.ply --out sweep --sweep 24

Sweep mode reports coverage over the central region as a function of azimuth,
which is how a roof that only closes from its captured side gets caught.
"""

from __future__ import annotations

import argparse
import math
import struct
import zlib
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814

# Scene frame of the CMU Hammerschlag reconstruction: the median of the stable
# sparse points, and the local up recovered from the aerial camera forwards.
CENTER = np.array([0.6373363871, 1.0250657378, 14.9868418753])
UP = np.array([-0.0965306264, 0.0760607319, -0.9924195702])
# The web viewer rotates the scene so UP lands on WebGL +Y. These are its +X
# and +Z axes expressed in world coordinates, so azimuth here means the same
# thing it means when you drag the viewer.
VIEWER_X = np.array([0.26665108, -0.95859438, -0.09938345])
VIEWER_Z = np.array([0.95891232, 0.27430229, -0.07219358])


def read_ply(path: Path):
    with path.open("rb") as handle:
        header_lines = []
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"missing end_header in {path}")
            header_lines.append(line)
            if line.strip() == b"end_header":
                break
        header = b"".join(header_lines).decode("ascii")
        count = int(next(x.split()[-1] for x in header.splitlines()
                         if x.startswith("element vertex")))
        properties = [x.split()[-1] for x in header.splitlines()
                      if x.startswith("property float")]
        data = np.fromfile(handle, dtype="<f4",
                           count=count * len(properties)).reshape(count, len(properties))
    return header, properties, data


def unpack(properties, data):
    index = {name: i for i, name in enumerate(properties)}
    xyz = data[:, [index["x"], index["y"], index["z"]]].astype(np.float64)
    scale = np.exp(data[:, [index[f"scale_{i}"] for i in range(3)]].astype(np.float64))
    quat = data[:, [index[f"rot_{i}"] for i in range(4)]].astype(np.float64)
    quat = quat / np.linalg.norm(quat, axis=1, keepdims=True).clip(1e-12)
    opacity = 1.0 / (1.0 + np.exp(-data[:, index["opacity"]].astype(np.float64)))
    dc = data[:, [index[f"f_dc_{i}"] for i in range(3)]].astype(np.float64)
    rgb = np.clip(SH_C0 * dc + 0.5, 0.0, 1.0)
    return xyz, scale, quat, opacity, rgb


def quat_to_matrix(quat: np.ndarray) -> np.ndarray:
    """gsplat stores rotations as w, x, y, z."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    out = np.empty((len(quat), 3, 3))
    out[:, 0, 0] = 1 - 2 * (y * y + z * z)
    out[:, 0, 1] = 2 * (x * y - w * z)
    out[:, 0, 2] = 2 * (x * z + w * y)
    out[:, 1, 0] = 2 * (x * y + w * z)
    out[:, 1, 1] = 1 - 2 * (x * x + z * z)
    out[:, 1, 2] = 2 * (y * z - w * x)
    out[:, 2, 0] = 2 * (x * z - w * y)
    out[:, 2, 1] = 2 * (y * z + w * x)
    out[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return out


def eye_direction(polar_deg: float, azimuth_deg: float) -> np.ndarray:
    """Unit vector from the scene centre toward the camera, viewer convention."""
    phi = math.radians(polar_deg)
    theta = math.radians(azimuth_deg)
    return (math.cos(phi) * UP
            + math.sin(phi) * (math.sin(theta) * VIEWER_X
                               + math.cos(theta) * VIEWER_Z))


def camera_basis(polar_deg: float, azimuth_deg: float):
    """Match three.js Matrix4.lookAt, which is what the viewer's camera uses.

    three.js builds z = normalize(eye - target), x = normalize(cross(up, z)),
    y = cross(z, x), with `up` the camera's up vector — here the campus normal,
    since the viewer rotates the scene so that lands on WebGL +Y. Getting this
    exactly right matters near nadir: the roll is then determined by a small
    perpendicular component, so any other up-reference produces images rolled
    differently from the viewer and not comparable to it.
    """
    eye = eye_direction(polar_deg, azimuth_deg)
    eye = eye / np.linalg.norm(eye)
    forward = -eye
    cross = np.cross(UP, eye)
    norm = float(np.linalg.norm(cross))
    if norm < 1e-6:                      # exactly overhead: roll is undefined
        cross = np.cross(VIEWER_X, eye)
        norm = float(np.linalg.norm(cross))
    right = cross / norm
    up_image = np.cross(eye, right)
    up_image /= np.linalg.norm(up_image)
    return right, up_image, forward


class Splats:
    """A PLY loaded once, renderable from any direction."""

    def __init__(self, path: Path):
        _, self.properties, data = read_ply(path)
        (self.xyz, self.scale, self.quat,
         self.opacity, self.rgb) = unpack(self.properties, data)
        self.rotation = quat_to_matrix(self.quat)
        self.name = path.name

    def render(self, res: int, extent: float, polar: float, azimuth: float,
               max_radius_px: int = 128, chunk: int = 1024, bg: float = 0.0,
               want_colour: bool = True, target=(0.0, 0.0, 0.0)):
        right, up_image, forward = camera_basis(polar, azimuth)
        basis = np.stack([right, up_image])

        # `target` is the orbit target in the viewer's own coordinates, where
        # the scene origin is CENTER. The viewer pans it off-origin to frame the
        # tower, so reproducing its default view needs the same offset.
        pivot = (CENTER + target[0] * VIEWER_X + target[1] * UP
                 + target[2] * VIEWER_Z)
        offset = self.xyz - pivot
        u = offset @ right
        v = offset @ up_image
        depth = offset @ forward

        scaled = self.rotation * self.scale[:, None, :]
        m = np.einsum("ij,njk->nik", basis, scaled)
        cov = np.einsum("nik,njk->nij", m, m)

        pixels_per_unit = res / (2.0 * extent)
        cov = cov * (pixels_per_unit ** 2)
        cov[:, 0, 0] += 0.3
        cov[:, 1, 1] += 0.3

        det = cov[:, 0, 0] * cov[:, 1, 1] - cov[:, 0, 1] ** 2
        trace = cov[:, 0, 0] + cov[:, 1, 1]
        disc = np.sqrt(np.maximum(trace * trace * 0.25 - det, 0.0))
        radius = np.ceil(3.0 * np.sqrt(np.maximum(trace * 0.5 + disc, 0.0))).astype(np.int64)

        cx = (u * pixels_per_unit) + res / 2.0
        cy = res / 2.0 - (v * pixels_per_unit)

        keep = ((det > 1e-9) & (self.opacity > 1.0 / 255.0) & (radius >= 1)
                & (radius <= max_radius_px)
                & (cx > -max_radius_px) & (cx < res + max_radius_px)
                & (cy > -max_radius_px) & (cy < res + max_radius_px))
        idx = np.flatnonzero(keep)
        order = idx[np.argsort(depth[idx])]

        safe = np.where(det == 0, 1, det)
        inv = np.stack([cov[:, 1, 1] / safe, -cov[:, 0, 1] / safe, cov[:, 0, 0] / safe], axis=1)

        log_transmittance = np.zeros(res * res)
        colour = np.zeros((res * res, 3))
        transmittance = np.ones(res * res)
        buckets = np.clip(np.ceil(np.log2(np.maximum(radius[order], 1))), 0, 10).astype(int)

        for start in range(0, len(order), chunk):
            batch = order[start:start + chunk]
            if not len(batch):
                continue
            batch_buckets = buckets[start:start + chunk]
            chunk_alpha = np.zeros(res * res)
            chunk_colour = np.zeros((res * res, 3)) if want_colour else None
            for bucket in np.unique(batch_buckets):
                sel = batch[batch_buckets == bucket]
                r = int(2 ** bucket)
                span = np.arange(-r, r + 1)
                dy, dx = np.meshgrid(span, span, indexing="ij")
                dx, dy = dx.ravel(), dy.ravel()
                px = np.round(cx[sel]).astype(np.int64)[:, None] + dx[None, :]
                py = np.round(cy[sel]).astype(np.int64)[:, None] + dy[None, :]
                ox = px + 0.5 - cx[sel][:, None]
                oy = py + 0.5 - cy[sel][:, None]
                a, b, c = inv[sel, 0][:, None], inv[sel, 1][:, None], inv[sel, 2][:, None]
                power = -0.5 * (a * ox * ox + 2.0 * b * ox * oy + c * oy * oy)
                weight = np.exp(np.clip(power, -30.0, 0.0)) * self.opacity[sel][:, None]
                inside = ((px >= 0) & (px < res) & (py >= 0) & (py < res) & (weight > 1e-4))
                if not inside.any():
                    continue
                flat = (py * res + px)[inside]
                w = weight[inside]
                np.add.at(chunk_alpha, flat, w)
                if want_colour:
                    source = np.broadcast_to(self.rgb[sel][:, None, :],
                                             (len(sel), len(dx), 3))[inside]
                    np.add.at(chunk_colour, flat, source * w[:, None])

            active = chunk_alpha > 1e-6
            if not active.any():
                continue
            # Within a chunk the splats are unordered, so collapse them into one
            # layer: their contribution-weighted mean colour at their composited
            # alpha. Summing raw weighted colour would let overlapping splats
            # push the total past 1 and blow the image out to white.
            capped = np.clip(chunk_alpha[active], 0.0, 0.999)
            if want_colour:
                mean_colour = chunk_colour[active] / chunk_alpha[active][:, None]
                colour[active] += (transmittance[active] * capped)[:, None] * mean_colour
            log_transmittance[active] += np.log1p(-capped)
            transmittance[active] = np.exp(log_transmittance[active])

        alpha = (1.0 - np.exp(log_transmittance)).reshape(res, res)
        image = np.clip((colour + (1.0 - alpha.reshape(-1))[:, None] * bg).reshape(res, res, 3),
                        0.0, 1.0)
        return image, alpha


def central_coverage(alpha: np.ndarray, fraction: float = 0.34):
    """Coverage inside a centred disc — the roof, not the surrounding campus."""
    res = alpha.shape[0]
    yy, xx = np.mgrid[0:res, 0:res]
    disc = ((xx - res / 2.0) ** 2 + (yy - res / 2.0) ** 2) <= (res * fraction) ** 2
    core = alpha[disc]
    return {
        "solid": float(np.mean(core >= 0.9)),
        "present": float(np.mean(core >= 0.5)),
        "holes": float(np.mean(core < 0.1)),
    }


def save_png(path: Path, rgb: np.ndarray):
    height, width, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(height))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (struct.pack(">I", len(payload)) + tag + payload
                + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n"
                     + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6))
                     + chunk(b"IEND", b""))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ply", type=Path)
    p.add_argument("--out", type=Path, required=True, help="output path prefix")
    p.add_argument("--res", type=int, default=700)
    p.add_argument("--extent", type=float, default=10.0,
                   help="half-width of the rendered square, in scene units")
    p.add_argument("--polar", type=float, default=13.49,
                   help="degrees from the campus normal (viewer orbit is 13.49)")
    p.add_argument("--azimuth", type=float, default=0.0)
    p.add_argument("--sweep", type=int, default=0,
                   help="render N azimuths evenly around the circle and report coverage")
    p.add_argument("--max-radius-px", type=int, default=128)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--bg", type=float, default=0.0)
    p.add_argument("--no-colour", action="store_true",
                   help="alpha only; roughly twice as fast")
    p.add_argument("--target", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                   metavar=("X", "Y", "Z"),
                   help="orbit target in viewer coordinates; the viewer's "
                        "default is 2.391 0.0721 -0.535")
    args = p.parse_args()

    splats = Splats(args.ply)
    print(f"{splats.name}: {len(splats.xyz):,} splats")

    angles = ([args.azimuth] if args.sweep <= 0
              else [i * 360.0 / args.sweep for i in range(args.sweep)])
    for azimuth in angles:
        image, alpha = splats.render(args.res, args.extent, args.polar, azimuth,
                                     args.max_radius_px, args.chunk, args.bg,
                                     want_colour=not args.no_colour,
                                     target=tuple(args.target))
        stats = central_coverage(alpha)
        tag = f"_az{int(round(azimuth)):03d}" if args.sweep > 0 else ""
        print(f"  polar {args.polar:5.1f} az {azimuth:6.1f} | "
              f"solid {stats['solid']:6.1%}  present {stats['present']:6.1%}  "
              f"holes {stats['holes']:6.1%}")
        if not args.no_colour:
            save_png(args.out.with_name(args.out.name + tag + "_rgb.png"),
                     (image * 255).astype(np.uint8))
        save_png(args.out.with_name(args.out.name + tag + "_alpha.png"),
                 np.repeat((alpha * 255).astype(np.uint8)[:, :, None], 3, axis=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
