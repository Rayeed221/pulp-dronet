"""
`python -m oaksim slamcheck` - does DepthAI v3 RTABMapVIO/RTABMapSLAM work with simulated
frames on THIS machine?  (Plug the OAK-D Lite in first; it only provides calibration.)

Flies a scripted loop in a textured room, feeds rect + depth + IMU at 10 Hz and prints
message counts and pose error against ground truth every few seconds.
"""

from __future__ import annotations

import math
import time

import numpy as np


def check(seconds: float = 30.0) -> int:
    import depthai as dai
    from ..oak.stereo import emulate_depth
    from ..sim.core import SimCore
    from ..world.generator import Scenario
    from .rtabmap_bridge import RtabmapBridge

    print(f"depthai {dai.__version__}  RTABMapVIO={hasattr(dai.node, 'RTABMapVIO')}  "
          f"RTABMapSLAM={hasattr(dai.node, 'RTABMapSLAM')}")
    if getattr(dai, "IS_SIMULATED", False):
        print("FAIL: `depthai` is the sim shim here - run without `oaksim drone`.")
        return 1
    devs = dai.Device.getAllAvailableDevices()
    print(f"OAK devices found: {len(devs)}")
    if not devs:
        print("FAIL: plug in the OAK-D Lite (it is only used as the calibration source).")
        return 1
    sc = Scenario(name="slamcheck", template="room", seed=11, obstacle_count=10, lighting="bright",
                  textures=True, size=(9.0, 9.0))
    core = SimCore.from_scenario(sc)
    core.fc.set_mode("GUIDED")
    core.fc.arm(True)
    core.fc.takeoff(1.2, core.pos)
    core.step(5.0)
    core.pop_imu()
    br = RtabmapBridge(core, db_path="slamcheck.db")
    t0, last_print = core.t, 0.0
    errs = []
    try:
        while core.t - t0 < seconds:
            t = core.t - t0
            # gentle square-ish loop: forward + slow yaw
            core.fc.set_velocity_body_frd(0.35, 0.0, 0.05 * math.sin(t / 3), 0.25)
            core.step(0.1)
            b = core.oak.capture()
            d = emulate_depth(b.gt_depth, b.left, core.oak_spec, core.rng)
            T = br.update(core, b, d, core.pop_imu())
            if T is not None:
                errs.append(float(np.linalg.norm(T[:3, 3] - core.pos)))
            if t - last_print > 3:
                last_print = t
                e = f"{errs[-1]:.3f} m" if errs else "no pose yet"
                print(f"t={t:5.1f}s  odom msgs={br.n_odom:4d}  slam msgs={br.n_slam:4d}  pose error={e}")
    finally:
        br.close()
        core.oak.close()
    if not errs:
        print("FAIL: RTAB-Map produced no pose. Check the console for RTAB-Map warnings.")
        return 1
    print(f"OK: {len(errs)} poses, mean error {np.mean(errs):.3f} m, final {errs[-1]:.3f} m "
          f"(database: slamcheck.db - open it in the RTAB-Map desktop app)")
    return 0
