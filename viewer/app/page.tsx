"use client";

import { use, useCallback, useEffect, useRef, useState } from "react";

type AssetKey = "bestOriginal" | "bestRepaired" | "degradedOriginal" | "degradedRepaired";

const assets: Record<AssetKey, { label: string; file: string; cleanFile: string; count: string; cleanCount: string }> = {
  bestOriginal: { label: "Best · Original", file: "/assets/cmu_best_original_web.ply", cleanFile: "/assets/cmu_best_original_sharp.ply", count: "350k splats", cleanCount: "270k splats" },
  bestRepaired: { label: "Best · Repaired", file: "/assets/cmu_best_repaired_web.ply", cleanFile: "/assets/cmu_best_repaired_sharp.ply", count: "350k splats", cleanCount: "258k splats" },
  degradedOriginal: { label: "Degraded · Original", file: "/assets/cmu_degraded_original_web.ply", cleanFile: "/assets/cmu_degraded_original_sharp.ply", count: "24.8k splats", cleanCount: "14.8k splats" },
  degradedRepaired: { label: "Degraded · Repaired", file: "/assets/cmu_degraded_repaired_web.ply", cleanFile: "/assets/cmu_degraded_repaired_sharp.ply", count: "200k splats", cleanCount: "147k splats" },
};

// Only part of the azimuth circle has supported roof geometry, and the bound is
// measured rather than assumed. tools/ortho_splat_probe.py renders the repaired
// splat from the viewer's own angles and reports holes in the central roof
// region; at the maximum tilt this viewer allows (polar 19.5 deg) that is
// 0.4-3.7% across 5..215 deg, against 13-20% at 225..355 deg where the roof
// disintegrates into streaks. Note this is NOT the manifest's stated 330->150
// orbit — the usable arc sits about 35 deg off it and is 210 deg wide.
// The scene is yaw-aligned 180 deg from the frame those measurements were taken
// in, so the arc sits at 185..395 rather than 5..215. See the rotation below for
// why. The arc is the same geometry either way; only the labels moved.
const ARC_MIN_DEG = 185;
const ARC_MAX_DEG = 395;
const DEG = Math.PI / 180;

/** Azimuth as degrees in [0, 360), the frame the arc bounds are written in. */
const toDegrees360 = (radians: number) => {
  const value = (radians * 180) / Math.PI;
  return ((value % 360) + 360) % 360;
};

/** The arc crosses 0 deg, so containment has to unwrap before comparing. */
const arcPosition = (degrees360: number) =>
  degrees360 < ARC_MIN_DEG ? degrees360 + 360 : degrees360;

export default function Home({ searchParams }: { searchParams: Promise<{ asset?: string; clean?: string }> }) {
  const host = useRef<HTMLDivElement>(null);
  const viewer = useRef<any>(null);
  const requestId = useRef(0);
  const params = use(searchParams);
  const requested = params.asset as AssetKey | undefined;
  const active: AssetKey = requested && requested in assets ? requested : "bestOriginal";
  const cleanMode = params.clean !== "0";
  const [status, setStatus] = useState("Preparing viewer…");
  const [progress, setProgress] = useState(0);
  const [isVideoOpen, setVideoOpen] = useState(false);
  const [arcLocked, setArcLocked] = useState(true);
  const [azimuth, setAzimuth] = useState(0);

  const loadAsset = useCallback(async (key: AssetKey) => {
    if (!host.current) return;
    const id = ++requestId.current;
    setStatus(`Loading ${assets[key].label}…`);
    setProgress(3);

    try {
      const GS = await import("@mkkellogg/gaussian-splats-3d");
      if (id !== requestId.current || !host.current) return;
      const next = new GS.Viewer({
        rootElement: host.current,
        cameraUp: [0, 1, 0],
        // Default view: azimuth 103, polar 11, distance 21.
        //   azimuth  - near nadir, azimuth IS the image roll, so it is a free
        //              choice within the arc. 103 deg aligns the frame with the
        //              reconstruction's dominant horizontal axis (PCA on the
        //              splats gives 11.4:1 elongation along viewer XZ
        //              (0.224, 0.975), i.e. 102.9 deg), which fills this very
        //              wide canvas instead of leaving a third of it black.
        //   polar    - 11 deg. The shell is a near-nadir drone pass: 28 deg
        //              already smears and 45 deg disintegrates, so a small tilt
        //              gives depth without streaking.
        //   distance - 21. At a 25.8 deg FOV, 15 units frames only +/-3.4
        //              units, which is a close-up of the courtyard.
        // The target is also panned 2.5 units along image-down so Hammerschlag's
        // tower sits centre-frame; centred on the scene origin it fell off the
        // bottom edge of this very wide canvas.
        initialCameraPosition: [-6.2953, 20.6863, 1.4364],
        initialCameraLookAt: [-2.391, 0.0721, 0.535],
        sharedMemoryForWorkers: false,
        ignoreDevicePixelRatio: true,
        halfPrecisionCovariancesOnGPU: true,
        sphericalHarmonicsDegree: 2,
        inMemoryCompressionLevel: 1,
        antialiased: false,
        maxScreenSpaceSplatSize: 96,
      });
      viewer.current = next;
      // Match the 832x480 orbit camera (fy=1048.97) instead of the viewer's
      // very wide default FOV, which makes rooftop detail appear to vanish.
      if ("fov" in next.camera) {
        next.camera.fov = 25.78;
        next.camera.updateProjectionMatrix();
      }
      await next.addSplatScene(cleanMode ? assets[key].cleanFile : assets[key].file, {
        showLoadingUI: false,
        splatAlphaRemovalThreshold: 2,
        progressiveLoad: true,
        // Center Hammerschlag at the origin and align the reconstructed campus
        // normal with WebGL +Y so normal orbit controls stay above the roof.
        //
        // Yawed 180 deg from the original alignment. Any extra rotation about
        // +Y is still a valid up-alignment (verified: this still sends the
        // campus normal to +Y and the scene centre to the origin), and it is
        // the only way to fix the roll. Near nadir the azimuth IS the image
        // roll, so roll and viewing side are the same knob: the roll that reads
        // right-way-up sits at azimuth 283, but that is on the unbuilt side.
        // Yawing the scene 180 deg moves the *supported* side to those
        // azimuths, giving the correct roll while still looking at real
        // geometry. Hence the arc at 185..395 rather than 5..215.
        position: [-2.30258744, 14.85679040, -0.19041175],
        rotation: [0.38240823, 0.56359569, -0.56190176, 0.46945741],
      }, (pct: number) => {
        if (id === requestId.current) setProgress(Math.round(pct));
      });
      if (id !== requestId.current) return;
      // 0.30 rad is 17.2 deg. Past roughly 20 deg off nadir this aerial shell
      // starts smearing badly (28 deg is visibly streaked, 45 deg disintegrates)
      // even though alpha coverage stays high -- coverage does not measure that.
      next.controls.minPolarAngle = 0.10;
      next.controls.maxPolarAngle = 0.30;
      next.controls.minDistance = 12;
      next.controls.maxDistance = 24;
      next.controls.enableDamping = true;
      next.controls.dampingFactor = 0.08;
      next.controls.update();
      next.start();
      setProgress(100);
      setStatus("Locked to the 210° measured arc · drag to orbit · scroll to zoom");
    } catch (error) {
      console.error(error);
      setStatus("This splat could not be loaded. Try another view or refresh.");
    }
  }, [cleanMode]);

  useEffect(() => {
    void loadAsset(active);
    return () => {
      requestId.current += 1;
      // The viewer owns WebGL workers and cleans them up when this page unloads.
      // Calling its dispose() with a caller-owned root triggers an upstream DOM bug.
    };
  }, [active, loadAsset]);

  // Apply the arc limits whenever the lock changes or a new asset finishes
  // loading. Kept out of loadAsset so toggling the lock never reloads the splat.
  // The arc spans 180 deg, so maxAzimuthAngle exceeds PI; OrbitControls
  // normalises both bounds and takes its wrapped branch, which is the intent.
  useEffect(() => {
    const controls = viewer.current?.controls;
    if (!controls) return;
    if (arcLocked) {
      controls.minAzimuthAngle = ARC_MIN_DEG * DEG;
      controls.maxAzimuthAngle = ARC_MAX_DEG * DEG;
    } else {
      controls.minAzimuthAngle = -Infinity;
      controls.maxAzimuthAngle = Infinity;
    }
    controls.update();
    viewer.current?.forceRenderNextFrame?.();
  }, [arcLocked, progress]);

  // Poll rather than subscribe: the bundled controls do not reliably re-emit
  // 'change' while damping settles, and 150 ms is well under a drag.
  useEffect(() => {
    const timer = window.setInterval(() => {
      const controls = viewer.current?.controls;
      if (!controls?.getAzimuthalAngle) return;
      setAzimuth(toDegrees360(controls.getAzimuthalAngle()));
    }, 150);
    return () => window.clearInterval(timer);
  }, []);

  const choose = (key: AssetKey) => {
    if (key === active) return;
    window.location.search = `asset=${key}&clean=${cleanMode ? 1 : 0}`;
  };

  const toggleClean = () => {
    window.location.search = `asset=${active}&clean=${cleanMode ? 0 : 1}`;
  };

  const showRoof = () => {
    const current = viewer.current;
    if (!current?.camera || !current?.controls) return;
    current.camera.position.set(-6.2953, 20.6863, 1.4364);
    current.camera.up.set(0, 1, 0);
    current.controls.target.set(-2.391, 0.0721, 0.535);
    current.camera.lookAt(current.controls.target);
    current.controls.update();
    current.forceRenderNextFrame();
    setStatus("Bird's-eye reset · azimuth 283° · framed on the long axis");
  };

  const unwrapped = arcPosition(azimuth);
  const insideArc = unwrapped >= ARC_MIN_DEG && unwrapped <= ARC_MAX_DEG;
  const azimuthDegrees = Math.round(azimuth);
  const arcProgress = Math.min(1, Math.max(0,
    (unwrapped - ARC_MIN_DEG) / (ARC_MAX_DEG - ARC_MIN_DEG)));

  return (
    <main>
      <header className="topbar">
        <div>
          <p className="eyebrow">ARTIFIXER · TRACK-B</p>
          <h1>Hammerschlag Hall</h1>
        </div>
        <div className="scope"><span />0:30–1:12 · 210° navigable arc</div>
      </header>

      <section className="viewer-shell" aria-label="Interactive Gaussian splat viewer">
        <div ref={host} className="splat-stage" />
        <div className="corner-note">CMU · 3D GAUSSIAN SPLAT</div>
        <div className="viewer-status">
          <span>{status}</span>
          {progress < 100 && <div className="progress"><i style={{ width: `${progress}%` }} /></div>}
        </div>
        <div className={`arc-gauge ${insideArc ? "" : "outside"}`}>
          <span className="arc-label">{insideArc ? "BUILT ARC" : "UNBUILT SIDE"}</span>
          <div className="arc-track">
            <i style={{ left: `${arcProgress * 100}%` }} />
          </div>
          <span className="arc-degrees">{azimuthDegrees}°</span>
        </div>
        {!insideArc && (
          <div className="arc-warning">
            No camera ever saw this side. The geometry here was never
            reconstructed — expect a missing roof and streaked splats.
          </div>
        )}
        <div className="viewer-actions">
          <button className="roof-button" onClick={showRoof}>⌂ Bird's-eye reset</button>
          <button className={`clean-button ${cleanMode ? "on" : ""}`} onClick={toggleClean}>{cleanMode ? "Clean view" : "Raw splats"}</button>
          <button className={`arc-button ${arcLocked ? "on" : ""}`} onClick={() => setArcLocked(!arcLocked)}>
            {arcLocked ? "🔒 Built arc" : "🔓 Full 360°"}
          </button>
          <button className="tour-button" onClick={() => setVideoOpen(true)}>▶ View paired orbit</button>
        </div>
      </section>

      <section className="controls" aria-label="Choose a reconstruction">
        <div className="pair-group">
          <div className="pair-label"><b>01</b><span>Best reconstruction</span></div>
          <button className={active === "bestOriginal" ? "active" : ""} onClick={() => choose("bestOriginal")}>Original <small>350k</small></button>
          <button className={active === "bestRepaired" ? "active repaired" : ""} onClick={() => choose("bestRepaired")}>Repaired <small>350k</small></button>
        </div>
        <div className="pair-group">
          <div className="pair-label"><b>02</b><span>Artificial degradation</span></div>
          <button className={active === "degradedOriginal" ? "active" : ""} onClick={() => choose("degradedOriginal")}>Original <small>24.8k</small></button>
          <button className={active === "degradedRepaired" ? "active repaired" : ""} onClick={() => choose("degradedRepaired")}>Repaired <small>200k</small></button>
        </div>
      </section>

      <footer>
        <span>{assets[active].label}</span>
        <span>{cleanMode ? assets[active].cleanCount : assets[active].count}</span>
        <span>PLY · {arcLocked ? "210° measured arc" : "unlocked · unbuilt angles visible"}</span>
      </footer>

      {isVideoOpen && (
        <div className="modal" role="dialog" aria-modal="true" aria-label="Paired orbit preview" onClick={() => setVideoOpen(false)}>
          <div className="modal-card" onClick={(event) => event.stopPropagation()}>
            <button className="close" onClick={() => setVideoOpen(false)} aria-label="Close video">×</button>
            <p>LEFT · ORIGINAL&nbsp;&nbsp;&nbsp; RIGHT · REPAIRED · PRE-RETRAIN DIAGNOSTIC</p>
            <video controls autoPlay src={active.startsWith("best") ? "/assets/best_pair_180.mp4" : "/assets/degraded_pair_180.mp4"} />
          </div>
        </div>
      )}
    </main>
  );
}
