# CMU Hammerschlag — ArtiFixer demo

Applying the **Track-B** 3DGS artifact-repair model (Wan 2.1 T2V-14B, step 6000)
to drone footage of the CMU campus it has never seen, and shipping the result as
four paired 3D Gaussian splat assets plus a web viewer.

Split out of the main `artifixer` repository, which holds the model, the
training pipeline, and the benchmark result and is not public. This repo is a
downstream application of it: the reconstruction and orbit tooling, the
measurement work behind the viewer's camera limits, and the web viewer itself.

The four `.ply` assets are **not** in this repo — they are hundreds of MB and
are excluded by `.gitignore`. The code here documents how they were produced and
how the viewer consumes them. See §4.

---

## 1. What was built

Four 3D Gaussian splat assets sharing one camera path, forming two before/after
pairs:

| Pair | Asset | Construction | Gaussians |
|---|---|---|---:|
| Best | Original | All 204 connected real views | 350,000 |
| Best | Repaired | Track-B repairs retrained with real anchors | 350,000 |
| Degraded | Original | K=6 views, 300 training iterations | 24,810 |
| Degraded | Repaired | Track-B pseudo-views + real anchors, 7,000 iterations | 200,000 |

The **degraded pair** is the honest demonstration: a deliberately starved
reconstruction, then the same scene after Track-B repair. The **best pair** shows
what the model does to an already-good reconstruction.

## 2. Source and reconstruction

Video `W4PtO3syM9w`, window **0:30–1:12** only. Frames extracted per shot:
`seg01` 152, `seg02` 52, `seg03` 43 — 247 total.

COLMAP produced **one connected model from seg01 + seg02**: 204 registered
images, 44,222 sparse points, **0.605 px** mean reprojection error. `seg03`
resolved into a separate coordinate system even with higher-resolution affine
matching, and was **excluded rather than mixed in** — fusing incompatible
geometry would have been worse than dropping it.

**The connected cameras span only ~73° of azimuth.** This is the single most
important limitation. A faithful unrestricted 360° reconstruction cannot be
claimed, which is why the deliverable is a **180° upper orbit** rather than a
full turntable.

## 3. Shared camera path

65 frames, 832×480, 180° azimuth from 330° through 0° to 150°, roughly 13° off
vertical, OpenCV camera-to-world convention. All four assets render this
identical path, so the comparison is controlled.

Track-B processes 17 frames per pass, so the 65-frame orbit was covered by four
overlapping windows starting at frames 0, 16, 32, 48.

## 4. Layout

```
tools/      pipeline: SfM helpers, orbit prep, Track-B window stitching,
            retraining, asset validation, viewer PLY cleanup, and
            ortho_splat_probe.py (CPU coverage probe — see §7)
docs/       asset package description and pair manifest
viewer/     Next.js viewer using @mkkellogg/gaussian-splats-3d
```

## 4b. Running the viewer on another machine

Cloning is **not** enough on its own. The viewer needs ~373 MB of splat assets
that `.gitignore` excludes, and without them the page renders its UI over an
empty canvas. They are not committed on purpose: the largest single file is
79 MB, and putting that in git history means paying for it on every clone
forever. They live on a GitHub Release instead — outside history, 2 GB per file.

```bash
git clone https://github.com/Edward-W7/cmu-artifixer-demo && cd cmu-artifixer-demo
python3 tools/fetch_viewer_assets.py
cd viewer && npm install && npm run dev
```

Requires Node ≥ 22.13 and Python 3 with NumPy.

**The bundle can come from anywhere.** A GitHub Release is only the default:

```bash
python3 tools/fetch_viewer_assets.py --bundle ~/Downloads/CMU_Hammerschlag_180_Pairs.zip
python3 tools/fetch_viewer_assets.py --url https://your-host/bundle.zip
```

If you are the only person who needs to run this, keeping the bundle in cloud
storage and passing `--bundle` is perfectly sufficient — no release required.
One caveat: **Google Drive is fine to hand a human but not to point `--url` at.**
Above roughly 100 MB Drive serves a virus-scan confirmation page, so a plain HTTP
fetch gets HTML rather than the archive. The script sniffs magic bytes and says
so rather than failing later with a confusing extraction error. Download it in a
browser and use `--bundle`.

A Release is worth it only if you want `git clone` → one command to work for
someone who is not you.

**The release carries one file, `CMU_Hammerschlag_180_Pairs.zip`** — the same
archive that holds the checkpoints, per-frame renders, contact sheets, and orbit
metadata. The two forms the viewer loads are *derived* from the source splats
inside it, so they need no separate hosting:

| form | how it is made | used for |
|---|---|---|
| `*_web.ply` | spherical harmonics transposed from gsplat's coefficient-major layout into the channel-major layout INRIA-convention parsers expect; no splats removed | the Raw toggle |
| `*_sharp.ply` | that transpose, plus radius ≤ 12, opacity ≥ 0.02, max scale ≤ 1.0 | the default Clean view |

`fetch_viewer_assets.py` regenerates both by invoking `clean_cmu_viewer_ply.py`
— the same code path that produced the originals, rather than a second copy of
the logic that could drift from it. Verified: all eight derived PLYs and both
videos come back **byte-identical** (md5) to the ones the viewer runs today.

The `.tar.gz` bundle is the same tree as the `.zip`; either works and only one
is needed. Copies also live on the H20 under `/data2/cmu_orbit_assets`.

## 5. Interoperability findings

Getting the native gsplat render to match the browser exposed several real bugs.
These are worth reading before touching any export path.

**Spherical harmonics are stored differently.** gsplat's tensor layout is
`[gaussian, coefficient, RGB]` and the original exporter flattened it directly as
`coeff0-RGB, coeff1-RGB, …`. The INRIA PLY convention that JavaScript parsers
expect is **channel-major**: all red coefficients, then all green, then all blue.
The mismatch produces wrong view-dependent colour that only appears once the
camera moves. Viewer copies now transpose to channel-major.

**Quaternions were initially misdiagnosed.** gsplat consumes `w,x,y,z`. The JS
PLY parser *looks* like it wants `x,y,z,w`, but a later internal buffer stage
applies its own conversion — so reordering in the PLY converted twice and broke
the surfaces. **Leave PLY quaternions as `w,x,y,z`** and correct only the SH
layout.

**Field of view has to match.** The orbit renderer uses fx = fy ≈ 1049 at
832×480, a vertical FOV of ~25.8°. The viewer's default was far wider, which made
the building small and let surrounding sheet artifacts dominate.

**The world is not Y-up.** The reconstruction's up vector is approximately
`[-0.0965, 0.0761, -0.9924]`, while web orbit controls assume `[0, 1, 0]`. The
viewer applies a rigid transform that centres the building and rotates the campus
normal onto WebGL `+Y`.

**A video render does not validate a PLY.** The paired MP4s were rendered
natively from `.pt` checkpoints through gsplat; the page loads `.ply` through a
third-party JavaScript importer. The video proves the *checkpoint* renders
correctly at those poses — it says nothing about whether another parser reads
every field the same way. They are labelled `PRE-RETRAIN DIAGNOSTIC` in the UI
for this reason.

## 6. Viewer-only cleanup

Packaged PLYs are untouched. The viewer loads optionally-cleaned copies
(`clean=1`) produced by `tools/clean_cmu_viewer_ply.py`, which removes extreme
outliers: splats hundreds to millions of scene units away, huge sheet-like
Gaussians, and low-opacity wisps.

Filter: horizontal radius ≤ 20, height ∈ [−40, +20], opacity ≥ 0.01, max scale ≤ 3.

| Asset | Raw | Clean | Removed |
|---|---:|---:|---:|
| Best original | 350,000 | 296,350 | 15.3% |
| Best repaired | 350,000 | 286,741 | 18.1% |
| Degraded original | 24,810 | 18,451 | 25.6% |
| Degraded repaired | 200,000 | 159,564 | 20.2% |

Reversible via the Raw toggle. **The viewer now loads the tighter `_sharp`
variant instead** — see §7. These `_clean` files are kept because the packaged
release and the rendered MP4s were produced against them.

## 7. Angular support — measured, not assumed

The roof looked intact from some bird's-eye angles and fell apart at others.
`tools/ortho_splat_probe.py` settles where, by rendering the PLY on the CPU from
the viewer's own angles and reporting **holes** — the fraction of the central
roof region with accumulated alpha below 0.1. Accumulated alpha is
order-independent, so coverage is exact even though the tool approximates
colour.

Holes in the repaired asset, by azimuth, at the two tilts the viewer allows:

| azimuth | 5° | 30° | 90° | 150° | 210° | 250° | 285° | 320° | 350° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| polar 13.5° | 1.4% | 1.9% | 1.3% | 3.3% | 2.6% | — | 21.4% | — | 8.6% |
| polar 19.5° | 3.7% | 1.1% | 0.4% | 1.2% | 2.2% | — | 17.0% | — | 18.1% |

**The usable arc is azimuth 5°–215°**, holding under 4% holes everywhere,
against 13–21% across 225°–355°.

> **Frame note.** Every azimuth in this section is measured in the scene's
> original yaw alignment. The viewer is now yawed 180° from it (see "Default
> view" below), so **viewer azimuth = these numbers + 180**, and the arc appears
> there as 185°–395°. Same geometry, relabelled. `ortho_splat_probe.py` still
> reports in the original frame.

Two things about the arc are worth keeping:

- It is **not** the manifest's stated 330°→150° orbit. The usable arc sits
  roughly 35° off it and is 210° wide rather than 180°. The orbit metadata
  describes where frames were *rendered*; this measures where geometry actually
  *closes*. Trust the measurement.
- Repair only helped inside it. Comparing repaired against original, holes fall
  from ~7% to 2.4–4.1% across azimuth 0°–180°, and are unchanged at 225°–315°.
  Track-B repaired the arc it was given and could not supply geometry for views
  that were never rendered.

Tilt matters more than azimuth. At polar 2° every azimuth is solid (0–0.7%
holes); the outside-arc collapse only appears past about 10° of tilt, because
tilting slides the ±9-unit-deep shell laterally and opens gaps behind it.

### Tilt, and why coverage stops being the right metric

Coverage validates the arc, but it does **not** measure whether a view looks
good. Tilting off nadir keeps solid coverage at 86–92% all the way to polar 60°
with essentially no holes — while the image visibly disintegrates. Smeared
Gaussians still "cover" the frame. Judged by eye, this aerial shell holds to
about 20° off nadir, is visibly streaked by 28°, and is gone by 45°. The viewer
is capped at 17.2° for that reason, and the cap comes from looking, not from the
numbers.

That also settles the roll. Near nadir the camera direction is nearly parallel
to its own up vector, so image roll is ill-conditioned and rotates fast with
azimuth — which is why an arbitrary azimuth reads "upside down". Azimuth *is*
the roll here, so it is a free choice within the arc, and the default picks it
by measurement: PCA on the splats gives 11.4:1 elongation along viewer XZ
(0.224, 0.975), so **azimuth 103°** puts the long axis across the very wide
canvas instead of leaving a third of it black.

### Default view, and the roll problem

Polar 11°, distance 21, target panned 2.5 units along image-down so
Hammerschlag's tower sits centre-frame. Distance matters more than it looks: at
a 25.78° FOV, distance 15 frames only ±3.4 units — a close-up of the courtyard
rather than the building.

Roll is the awkward part. Near nadir, **azimuth and image roll are the same
knob**, so the roll that reads right-way-up and the side that has geometry are
not independently choosable. The roll that reads correctly is azimuth 283° in
the original frame — which is on the unbuilt side. Azimuth 103° is the supported
side but renders the campus upside down.

The fix is to yaw the whole scene 180°. Any extra rotation about the up axis is
still a valid up-alignment (verified: the yawed quaternion still sends the
campus normal to WebGL +Y and the scene centre to the origin), and it moves the
*supported* side onto the azimuths that produce the correct roll. So the viewer
now uses **azimuth 283° in a 185°–395° arc**, showing exactly the geometry that
5°–215° showed before, the right way up.

### Viewer PLYs: the `_sharp` filter

The viewer now loads `*_sharp.ply` — radius ≤ 12, opacity ≥ 0.02, **max scale ≤
1.0** — instead of the older `*_clean.ply` (radius 20, scale 3). The scale bound
is what matters: it drops the giant Gaussians that smear across the frame. It
costs nothing measurable, because everything it removes is out-of-frame junk:

| asset | clean | sharp | solid, clean → sharp |
|---|---:|---:|---|
| best original | 296,350 | 270,328 | — → 97.4% |
| best repaired | 286,741 | 257,853 | 97.9% → 97.8% |
| degraded original | 18,451 | 14,770 | 91.8% → **92.0%** |
| degraded repaired | 159,564 | 147,161 | 98.5% → 98.1% |

The degraded original loses 40% of its splats and gets *better*. Reversible via
the Raw toggle, which still loads the full `_web.ply`.

### Two fixes that were tried and rejected

Both were measured rather than argued, and both made things worse:

- **Culling needle Gaussians.** Median anisotropy is 8:1 and the 99th
  percentile is 307:1, so the streaks looked like the obvious culprit. Removing
  them (aniso > 10, length > 0.3) dropped solid coverage by ~6 points at *every*
  azimuth. Re-fattening the survivors by clamping the condition number recovered
  only ~1.5. The needles are ugly but load-bearing — they carry real coverage.
- **Re-centring the orbit.** The dense-mass centroid sits 0.63 units from the
  current target, and re-centring moves 124,535 → 124,731 splats into the
  frustum. Not the problem.

## 8. Status

Done: SH layout, quaternion handling, orbit-equivalent FOV, Y-up scene
transform, outlier removal, Clean/Raw toggle, bird's-eye reset, upper-hemisphere
restriction, clean production build, no console errors. Camera constrained to
polar 0.10–0.30 rad (max 17.2°, set by eye — see §7), distance 12–24 units, and
**azimuth locked to the measured arc, 185°–395° in viewer coordinates**. Default
view is azimuth 283°, polar 11°, distance 21, tower centred. Leaving the arc
requires an explicit unlock and raises a warning; an azimuth gauge shows
position within it.

Verified in the running viewer, not just in source: the clamp binds across the
wrapped bound (185°–395° passes through, 60°/100°/140°/160° snap to 35°, 184°
snaps to 185°, and every result lands in-arc), unlock reaches the unbuilt side
and raises the warning, re-locking pulls back to a boundary, and a clean load
has no console errors.

**Remaining:**

1. **Live drag validation** of the tightened constraint — built but never
   confirmed interactively across all four assets. The arc bound was verified
   against the bundled OrbitControls source (it normalises both limits and takes
   the wrapped branch, which is what a 5°–215° arc needs) but not yet by drag.
2. **Per-asset arc bounds.** 5°–215° was measured on `best_repaired` and applied
   to all four. The degraded pair has far less geometry and may need its own
   bound; run the probe per asset.
3. **Re-render the previews** from the final PLYs through the viewer's own
   renderer and camera path, so the videos match what the page shows.
4. **Fix the exporter at the source** in `artifixer/gsplat_trainer.py`: document
   that gsplat quaternions are `wxyz`, emit INRIA-compatible SH ordering, add an
   explicit export target (`native-gsplat` / `inria-ply` / `web-viewer`), invert
   the same transform on load, and add an interop test against the JS parser.
   This is the root-cause fix for §5 and belongs in the main repo.
5. **Closing the 225°–355° gap needs more geometry, not viewer work.** The arc
   lock stops the viewer showing that side; it does not reconstruct it. Doing so
   means rendering a second orbit across the gap, repairing those windows with
   Track-B, and retraining — the existing `prepare_cmu_orbit_windows.py` →
   `stitch_cmu_orbit_predictions.py` → `retrain_cmu_orbit_splats.py` path, on
   the H20. Worth being clear that Track-B would be *generating* that side from
   an unobserved viewpoint, so the result is **hallucinated, not
   reconstructed**, and must be labelled as such. Fusing more real flyover
   directions (bridge frames near cuts, `seg03` aligned via GPS/IMU or manual
   correspondences) is the only version of this that produces real geometry.

## 9. Honest framing

The repair model improves rendered appearance **along its 65 trained target
poses**. It does not guarantee a complete roof volume from arbitrary directions.
The reconstruction is a thin, view-supported aerial shell: at unsupported angles
Gaussians go thin, stretched, transparent and sheet-like. A paired video can
therefore look convincing along its exact path while free movement immediately
exposes unsupported geometry.

Aerial footage is also **out of distribution** for Track-B, which trained
entirely on ground-level data (DL3DV walkthroughs, CO3D orbits, Objaverse
objects, SpatialVID driving). Some of what this demo shows is viewpoint transfer,
not repair quality.
