# Hammerschlag 180-degree Gaussian-splat pairs

## Scope

Every final asset is derived only from the source-video interval **0:30–1:12**.
The connected reconstruction uses `seg01` and `seg02`: 204 registered images,
44,222 COLMAP points, and 0.605 px mean reprojection error. `seg03` is inside
the requested time interval and shows the surrounding campus block, but it did
not register into the same coordinate frame even under high-resolution
affine/DSP-SIFT matching. It is excluded from the final splats rather than
silently mixing incompatible geometry. No frames elsewhere in the 10:43 source
video are used.

## Deliverables

### `pair_best`

- `original`: the most faithful real-view reconstruction, trained from all 204
  connected frames; 350,000 Gaussians.
- `repaired`: Track-B repairs were generated over four overlapping 17-frame
  upper-orbit windows and retrained with real anchors; 350,000 Gaussians. The
  visually stronger full-repair retrain was selected over the conservative
  PSNR-oriented variant.

### `pair_degraded`

- `original`: an intentionally starved K=6 reconstruction trained for 300
  iterations; 24,810 Gaussians. Hammerschlag, the mall, lawns, and adjacent
  buildings remain recognizable, while blur, stretched sheets, and floaters
  are conspicuous.
- `repaired`: Track-B repaired the same 65 target poses, then the degraded
  splat was retrained for 7,000 iterations using six real anchors plus 65
  repaired pseudo-views; 200,000 Gaussians.

Each object is supplied as both a portable Gaussian-splat `.ply` and its exact
PyTorch `.pt` checkpoint. The PLYs are **3D Gaussian splats, not triangle
meshes**. All four assets share one world coordinate frame.

## Validated camera range

The requested full 360-degree azimuth is not supported faithfully by this
42-second capture: the two connected real passes occupy about 73 degrees of
azimuth and leave a 287-degree unobserved gap. The deliverable therefore uses
the accepted upper **180-degree** arc where Hammerschlag stays recognizable:

- azimuth: 330 degrees through 150 degrees (wrapping through zero)
- frames: 65
- horizontal radius: 3.5174623822 COLMAP units
- height above target: 14.6580360962 COLMAP units
- resolution: 832 x 480
- camera convention: OpenCV camera-to-world (`+X` right, `+Y` down, `+Z`
  forward)

`orbit/poses_c2w_cv.npy`, `orbit/intrinsics.npy`, and
`orbit/orbit_manifest.json` reproduce this path. The splats remain freely
navigable in a compatible viewer, but movement far outside this upper arc is
not claimed to be faithful.

## Portable-asset validation

Every selected PLY was reloaded and rendered at orbit frames 0, 16, 32, 48,
and 64. Each PLY contains exactly the same Gaussian count and fields as its
matching checkpoint; the sampled renders are byte-equivalent in floating-point
output (`PSNR = infinity`). Validation JSON is included beside each pair.

## Preview layout

- `previews/best_pair_180.mp4`: best original on the left, repaired on the
  right.
- `previews/degraded_pair_180.mp4`: degraded original on the left, repaired on
  the right.
- `renders/...`: all 65 individual PNGs for every 3D asset.
- `contact_sheets/...`: sampled comparisons used for visual selection.

The repair model is the project's own Track-B Wan 2.1 T2V-14B checkpoint at
step 6000, not NVIDIA's released checkpoint.
