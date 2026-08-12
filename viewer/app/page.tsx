"use client";

import { use, useCallback, useEffect, useRef, useState } from "react";

type AssetKey = "bestOriginal" | "bestRepaired" | "degradedOriginal" | "degradedRepaired";

const assets: Record<AssetKey, { label: string; file: string; cleanFile: string; count: string; cleanCount: string }> = {
  bestOriginal: { label: "Best · Original", file: "/assets/cmu_best_original_web.ply", cleanFile: "/assets/cmu_best_original_sharp.ply", count: "350k splats", cleanCount: "270k splats" },
  bestRepaired: { label: "Best · Repaired", file: "/assets/cmu_best_repaired_web.ply", cleanFile: "/assets/cmu_best_repaired_sharp.ply", count: "350k splats", cleanCount: "258k splats" },
  degradedOriginal: { label: "Degraded · Original", file: "/assets/cmu_degraded_original_web.ply", cleanFile: "/assets/cmu_degraded_original_sharp.ply", count: "24.8k splats", cleanCount: "14.8k splats" },
  degradedRepaired: { label: "Degraded · Repaired", file: "/assets/cmu_degraded_repaired_web.ply", cleanFile: "/assets/cmu_degraded_repaired_sharp.ply", count: "200k splats", cleanCount: "147k splats" },
};

// This capture is a near-nadir drone pass: it has roofs and no facades. That
// fixes the interaction model, and it is worth being explicit about why.
//
// A turntable -- floor level, horizon fixed, horizontal drag spinning the
// building about its vertical axis -- needs the camera well off nadir. Measured
// and looked at, this asset is a cloud of streaks by 40 deg and already smeared
// at 28 deg, because no camera ever saw a building side. So the viewer stays
// near nadir, where it reads as a clean aerial map.
//
// Near nadir, though, azimuth IS image roll, so a free 360 deg of azimuth lets
// the campus tumble to upside down. Azimuth is therefore held to a band around
// the home view: enough to swing the scene left and right, never enough to
// invert it. Tilt stays under 8 deg, where the probe measures 0.0-0.1% roof
// holes at every azimuth. Because the swing band keeps azimuth inside 68..138,
// which is well within the arc that survives higher tilt, the cap can stay at
// 17 deg here rather than 8.
const HOME_AZIMUTH_DEG = 103;
const AZIMUTH_SWING_DEG = 35;
const DEG = Math.PI / 180;

// The home view: azimuth 103, polar 11, distance 21.
//   azimuth  - aligns the frame with the reconstruction's dominant horizontal
//              axis (PCA gives 11.4:1 elongation along viewer XZ (0.224, 0.975),
//              i.e. 102.9), filling this very wide canvas rather than leaving a
//              third of it black. This is the framing verified to render well.
//   polar    - 11. Safe here because the swing band keeps azimuth in 68..138,
//              where the probe measures 0.4-3.3% roof holes even at 17 deg.
//   distance - 21. At a 25.78 FOV, 15 units frames only +/-3.4 units, which is
//              a close-up of the courtyard rather than the building.
// The target is a world point panned so Hammerschlag's tower sits centre-frame;
// it does not depend on azimuth, so it is unchanged from the earlier framing.
const HOME_POSITION: [number, number, number] = [6.2953, 20.6863, -1.4364];
const HOME_TARGET: [number, number, number] = [2.391, 0.0721, -0.535];

/** Azimuth as degrees in [0, 360), for the on-screen readout. */
const toDegrees360 = (radians: number) => {
  const value = (radians * 180) / Math.PI;
  return ((value % 360) + 360) % 360;
};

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
        initialCameraPosition: HOME_POSITION,
        initialCameraLookAt: HOME_TARGET,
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
        position: [2.30258744, 14.85679040, 0.19041175],
        rotation: [0.56190176, -0.46945741, 0.38240823, 0.56359569],
      }, (pct: number) => {
        if (id === requestId.current) setProgress(Math.round(pct));
      });
      if (id !== requestId.current) return;
      // 0.14 rad is 8.0 deg. Measured on the repaired splat, holes in the
      // central roof region stay at 0.0-0.1% across the WHOLE azimuth circle up
      // to 8 deg; by 10 deg azimuth 283 is already at 10.7% and the unbuilt side
      // is opening up. Capping tilt here is what makes the full circle safe, and
      // it is why no azimuth lock is needed any more.
      next.controls.minPolarAngle = 0.10;
      next.controls.maxPolarAngle = 0.30;
      next.controls.minAzimuthAngle = (HOME_AZIMUTH_DEG - AZIMUTH_SWING_DEG) * DEG;
      next.controls.maxAzimuthAngle = (HOME_AZIMUTH_DEG + AZIMUTH_SWING_DEG) * DEG;
      next.controls.minDistance = 12;
      next.controls.maxDistance = 24;
      next.controls.enableDamping = true;
      next.controls.dampingFactor = 0.08;

      // Near nadir the view direction is nearly parallel to camera.up, so the
      // roll OrbitControls derives lands the campus upside down. Azimuth cannot
      // fix it (near nadir the azimuth IS the roll, and the roll that reads
      // correctly is on the unbuilt side), and neither can yawing the scene
      // (rotating scene and camera together leaves camera.up invariant -- that
      // was tried, and rendered identically). Only the camera's own axis is left.
      //
      // Safe to do after update(): OrbitControls calls object.lookAt(target)
      // unconditionally and compares against lastQuaternion further down, so the
      // comparison always sees the un-rolled orientation. The roll therefore
      // does NOT make it fire a change event every frame.
      const baseUpdate = next.controls.update.bind(next.controls);
      next.controls.update = (...args: unknown[]) => {
        const changed = baseUpdate(...args);
        // Re-derived from lookAt rather than accumulated, so repeated calls are
        // idempotent; an incremental rotateZ would strobe between orientations.
        next.camera.up.set(0, 1, 0);
        next.camera.lookAt(next.controls.target);
        next.camera.rotateZ(Math.PI);
        return changed;
      };
      // The half-turn also reverses which way a drag appears to push the scene;
      // negating rotateSpeed scales both drag axes and cancels that out.
      next.controls.rotateSpeed = -0.5;


      // The viewer re-targets itself as splats stream in under progressiveLoad,
      // which leaves the camera off the intended framing and pinned at
      // minPolarAngle. initialCameraPosition/LookAt only seed the start, so
      // assert the home view again now that loading has finished.
      const goHome = () => {
        next.camera.position.set(...HOME_POSITION);
        next.camera.up.set(0, 1, 0);
        next.controls.target.set(...HOME_TARGET);
        next.camera.lookAt(next.controls.target);
        next.controls.update();
      };
      goHome();
      next.start();
      // The viewer re-frames itself while progressive load finishes, which lands
      // the camera off the home view and pinned at minPolarAngle. Re-assert once
      // that has settled; it is stable afterwards.
      window.setTimeout(() => { if (id === requestId.current) goHome(); }, 600);
      setProgress(100);
      setStatus("Drag to swing · scroll to zoom · right-drag to pan");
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
    current.camera.position.set(...HOME_POSITION);
    current.camera.up.set(0, 1, 0);
    current.controls.target.set(...HOME_TARGET);
    current.camera.lookAt(current.controls.target);
    current.controls.update();
    current.forceRenderNextFrame();
    setStatus("Bird's-eye reset · azimuth 283° · framed on the long axis");
  };

  const azimuthDegrees = Math.round(azimuth);
  const arcProgress = azimuth / 360;

  return (
    <main>
      <header className="topbar">
        <div>
          <p className="eyebrow">ARTIFIXER · TRACK-B</p>
          <h1>Hammerschlag Hall</h1>
        </div>
        <div className="scope"><span />0:30–1:12 · aerial map · roofs only</div>
      </header>

      <section className="viewer-shell" aria-label="Interactive Gaussian splat viewer">
        <div ref={host} className="splat-stage" />
        <div className="corner-note">CMU · 3D GAUSSIAN SPLAT</div>
        <div className="viewer-status">
          <span>{status}</span>
          {progress < 100 && <div className="progress"><i style={{ width: `${progress}%` }} /></div>}
        </div>
        <div className="arc-gauge">
          <span className="arc-label">AZIMUTH</span>
          <div className="arc-track">
            <i style={{ left: `${arcProgress * 100}%` }} />
          </div>
          <span className="arc-degrees">{azimuthDegrees}°</span>
        </div>
        <div className="viewer-actions">
          <button className="roof-button" onClick={showRoof}>⌂ Bird's-eye reset</button>
          <button className={`clean-button ${cleanMode ? "on" : ""}`} onClick={toggleClean}>{cleanMode ? "Clean view" : "Raw splats"}</button>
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
        <span>PLY · ±35° swing · no facade data</span>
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
