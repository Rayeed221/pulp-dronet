"""
`python -m oaksim slamcheck` - does DepthAI v3 RTABMapVIO/RTABMapSLAM work with simulated
frames on THIS machine?  (Plug the OAK-D Lite in first; it only provides calibration.)

Flies a scripted loop in a textured room, feeds rect + depth + IMU at 10 Hz and prints, every
3 s, the true displacement, RTAB-Map's raw displacement and the error. It also fits the best
rotation between the two trajectories: if the error is small only AFTER that rotation, the
frame convention (local transform / IMU axes) is wrong, not the odometry itself - the fitted
rotation tells which axes are swapped.
"""

from __future__ import annotations

import math

import numpy as np


def _fit_rotation(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Rotation R minimising |R a_i - b_i| (Kabsch, no translation: both start at 0)."""
    H = A.T @ B
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    return Vt.T @ D @ U.T


def _rpy(R: np.ndarray):
    return (math.degrees(math.atan2(R[2, 1], R[2, 2])), math.degrees(-math.asin(max(-1, min(1, R[2, 0])))),
            math.degrees(math.atan2(R[1, 0], R[0, 0])))


def check(seconds: float = 30.0, variants: str = "optical") -> int:
    """variants: comma list of IMU modes to try, or 'all' (optical, none, body_flu, body_frd)."""
    from .rtabmap_bridge import RtabmapBridge
    modes = list(RtabmapBridge.IMU_MODES) if variants == "all" else variants.split(",")
    modes = ["optical", "none", "body_flu", "body_frd"] if variants == "all" else modes
    results = []
    rc = 1
    for m in modes:
        print(f"\n========== IMU mode: {m} ==========")
        r = _check_one(seconds, m)
        if r is None:
            return 1
        results.append((m, r))
        rc = min(rc, r["rc"])
    if len(results) > 1:
        print("\n========== SUMMARY ==========")
        print(f"{'imu mode':10s} {'raw err':>8s} {'aligned':>8s} {'scale':>6s}  fitted rotation (r,p,y deg)  verdict")
        for m, r in results:
            print(f"{m:10s} {r['raw']:8.2f} {r['aligned']:8.2f} {r['scale']:6.2f}  {str(r['rpy']):27s}  {r['verdict']}")
    return rc


def _check_one(seconds: float, imu_mode: str):
    import depthai as dai
    from ..oak.stereo import emulate_depth
    from ..sim.core import SimCore
    from ..world.generator import Scenario
    from .rtabmap_bridge import RtabmapBridge

    print(f"depthai {dai.__version__}  RTABMapVIO={hasattr(dai.node, 'RTABMapVIO')}  "
          f"RTABMapSLAM={hasattr(dai.node, 'RTABMapSLAM')}")
    if getattr(dai, "IS_SIMULATED", False):
        print("FAIL: `depthai` is the sim shim here - run without `oaksim drone`.")
        return None
    devs = dai.Device.getAllAvailableDevices()
    print(f"OAK devices found: {len(devs)}")
    if not devs:
        print("FAIL: plug in the OAK-D Lite (it is only used as the calibration source).")
        return None
    sc = Scenario(name="slamcheck", template="room", seed=11, obstacle_count=10, lighting="bright",
                  textures=True, size=(9.0, 9.0))
    core = SimCore.from_scenario(sc)
    core.fc.set_mode("GUIDED")
    core.fc.arm(True)
    core.fc.takeoff(1.2, core.pos)
    core.step(5.0)
    core.pop_imu()
    br = RtabmapBridge(core, db_path=f"slamcheck_{imu_mode}.db", imu_mode=imu_mode)
    p0, R0 = core.pos.copy(), core.R.copy()
    gt_d, est_d = [], []
    t0, last_print = core.t, -10.0
    try:
        while core.t - t0 < seconds:
            t = core.t - t0
            # 5 s forward, then a slow forward arc: translation first makes frame errors obvious
            yaw = 0.0 if t < 5 else 0.25
            core.fc.set_velocity_body_frd(0.35, 0.0, 0.05 * math.sin(t / 3), yaw)
            core.step(0.1)
            b = core.oak.capture()
            d = emulate_depth(b.gt_depth, b.left, core.oak_spec, core.rng)
            T = br.update(core, b, d, core.pop_imu())
            if T is None or br.raw is None:
                continue
            g = R0.T @ (core.pos - p0)                    # true motion in the take-off body frame
            e = br.raw[:3, 3].copy()                      # RTAB-Map raw (map = take-off base frame)
            gt_d.append(g)
            est_d.append(e)
            if t - last_print >= 3:
                last_print = t
                print(f"t={t:5.1f}s odom={br.n_odom:4d} slam={br.n_slam:4d}  true={np.round(g, 2)}  "
                      f"rtab={np.round(e, 2)}  error={np.linalg.norm(g - e):.2f} m")
    finally:
        br.close()
        core.oak.close()
    if len(est_d) < 5:
        print("FAIL: RTAB-Map produced (almost) no pose. Check the console for RTAB-Map warnings.")
        return {"rc": 1, "raw": float("nan"), "aligned": float("nan"), "scale": 0.0, "rpy": None,
                "verdict": "no pose"}
    G, E = np.array(gt_d), np.array(est_d)
    raw_err = np.linalg.norm(G - E, axis=1)
    moved = float(np.linalg.norm(G[-1]))
    est_moved = float(np.linalg.norm(E[-1]))
    R = _fit_rotation(E, G)
    al_err = np.linalg.norm(G - E @ R.T, axis=1)
    print(f"\ntrue path end {np.round(G[-1], 2)} ({moved:.2f} m from start), "
          f"RTAB-Map end {np.round(E[-1], 2)} ({est_moved:.2f} m)")
    print(f"raw error:     mean {raw_err.mean():.3f} m, final {raw_err[-1]:.3f} m")
    print(f"after fitting a rotation {tuple(round(v, 1) for v in _rpy(R))} deg (roll, pitch, yaw): "
          f"mean {al_err.mean():.3f} m, final {al_err[-1]:.3f} m")
    scale = est_moved / max(moved, 1e-6)
    if est_moved < 0.2 * moved:
        verdict, rc = "not tracking", 1
    elif raw_err.mean() < 0.15 * max(moved, 1.0):
        verdict, rc = "OK", 0
    elif al_err.mean() < 0.15 * max(moved, 1.0):
        verdict, rc = "rotated frame", 2
    else:
        verdict, rc = "poor", 1
    print(f"VERDICT ({imu_mode}): {verdict}   database: slamcheck_{imu_mode}.db")
    return {"rc": rc, "raw": float(raw_err.mean()), "aligned": float(al_err.mean()), "scale": round(scale, 2),
            "rpy": tuple(round(v) for v in _rpy(R)), "verdict": verdict}
