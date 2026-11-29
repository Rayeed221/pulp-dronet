"""
The simulator process: physics + FC + MAVLink + virtual OAK-D Lite link.

    python -m oaksim sim --world worlds/room.yaml --viewer --preview --takeoff 1.2
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from ..fc.controller import MODE_NAMES
from ..fc.mavlink_server import MavlinkEndpoint
from ..oak.link import OakDeviceServer
from ..oak.stereo import emulate_depth
from ..world.generator import Scenario
from .core import SimCore


def imu_to_optical(samples: list) -> list:
    """Body FLU -> OAK camera optical frame (x right, y down, z forward), the frame sim_dai's
    IMU node reports in (= an IMU whose extrinsics to CAM_B are identity)."""
    out = []
    for t, a, g in samples:
        out.append([t, [-a[1], -a[2], a[0]], [-g[1], -g[2], g[0]]])
    return out


def _preview(core: SimCore, b) -> None:
    import cv2
    d = emulate_depth(b.gt_depth, b.left, core.oak_spec, core.rng)
    dv = cv2.applyColorMap(cv2.convertScaleAbs(d, alpha=255 / 6000.0), cv2.COLORMAP_JET)
    dv[d == 0] = 0
    lr = cv2.cvtColor(np.hstack([b.left, b.right]), cv2.COLOR_GRAY2BGR)
    top = cv2.resize(lr, (960, 300))
    bot = cv2.resize(dv, (480, 300))
    T = core.telemetry()
    info = np.zeros((300, 480, 3), np.uint8)
    lines = [f"t={T['t']:.1f}s  mode={MODE_NAMES.get(T['mode'], T['mode'])}  "
             f"{'ARMED' if T['armed'] else 'disarmed'}",
             f"pos NED = {np.round(T['pos_ned'], 2)}",
             f"vel NED = {np.round(T['vel_ned'], 2)}",
             f"yaw = {np.degrees(T['yaw']):.0f} deg   batt = {T['battery_v']:.2f} V ({T['soc']*100:.0f}%)",
             f"collisions = {len(core.collisions)}",
             f"depth centre (emulated) = {d[195:205, 315:325].mean()/1000:.2f} m"]
    for i, l in enumerate(lines):
        cv2.putText(info, l, (10, 30 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 230), 1)
    cv2.imshow("oaksim - simulated OAK-D Lite (left | right / depth | status)",
               np.vstack([top, np.hstack([bot, info])]))
    cv2.waitKey(1)


def run_sim(world: Path, viewer: bool = False, preview: bool = False, takeoff: Optional[float] = None,
            gcs_port: int = 5760, companion_port: int = 5763, oak_port: int = 7600,
            wind: float = 0.0, duration: Optional[float] = None, rgb: bool = False,
            log_path: Optional[Path] = None, bind: str = "127.0.0.1") -> dict:
    sc = Scenario.load(world)
    core = SimCore.from_scenario(sc, base_dir=Path(world).resolve().parent, wind=wind)
    print(f"World      : {sc.name} ({sc.template}, seed {sc.seed}) - {len(core.info['objects'])} objects")
    eps = [MavlinkEndpoint(gcs_port, core.fc, core.telemetry, "gcs", host=bind),
           MavlinkEndpoint(companion_port, core.fc, core.telemetry, "companion", host=bind)]
    for e in eps:
        e.start()
    print(f"MAVLink    : GCS tcp:{bind}:{gcs_port}   companion tcp:{bind}:{companion_port}")
    oak = OakDeviceServer(host=bind, port=oak_port)
    oak.start()
    print(f"OAK-D Lite : virtual device on {bind}:{oak_port} "
          f"({core.oak_spec.width}x{core.oak_spec.height} @ {core.oak_spec.fps:.0f} fps)")

    if takeoff:
        core.fc.set_mode("GUIDED")
        core.fc.arm(True)
        core.fc.takeoff(takeoff, core.pos)
        print(f"Pilot      : armed in GUIDED, taking off to {takeoff} m")

    v = None
    if viewer:
        import mujoco.viewer
        v = mujoco.viewer.launch_passive(core.model, core.data, show_left_ui=False,
                                         show_right_ui=False)
        v.cam.type = 1                      # mjCAMERA_TRACKING
        v.cam.trackbodyid = core.body_id
        v.cam.distance, v.cam.elevation = 2.5, -20

    frame_dt = 1.0 / core.oak_spec.fps
    next_frame = next_view = next_status = 0.0
    t_wall0 = time.perf_counter()
    rtf = 1.0
    last_sim, last_wall = 0.0, t_wall0
    print("Running. Ctrl+C to stop.\n")
    try:
        while True:
            if v is not None:
                with v.lock():
                    core.step_realtime()
            else:
                core.step_realtime()
            t = core.t
            if t >= next_frame and (oak.clients > 0 or preview):
                b = core.oak.capture(want_rgb=rgb or oak.want_rgb)
                b.imu["samples"] = imu_to_optical(core.pop_imu())
                oak.publish(b)
                if preview:
                    _preview(core, b)
                next_frame = t + frame_dt
            if v is not None and time.perf_counter() >= next_view:
                if not v.is_running():
                    break
                v.sync()
                next_view = time.perf_counter() + 1 / 60
            if time.perf_counter() >= next_status:
                now_w = time.perf_counter()
                rtf = (t - last_sim) / max(1e-6, now_w - last_wall) if next_status else 1.0
                last_sim, last_wall = t, now_w
                T = core.telemetry()
                p = T["pos_ned"]
                print(f"\rt={t:6.1f}s RTF={rtf:4.2f} {MODE_NAMES.get(T['mode'], '?'):9s} "
                      f"{'ARMED' if T['armed'] else 'idle '} N={p[0]:+6.2f} E={p[1]:+6.2f} "
                      f"alt={-p[2]:5.2f} batt={T['battery_v']:5.2f}V oak_clients={oak.clients} "
                      f"hits={len(core.collisions)}   ", end="", flush=True)
                next_status = time.perf_counter() + 1.0
            if duration and time.perf_counter() - t_wall0 > duration:
                break
            time.sleep(0.0005)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        for e in eps:
            e.stop()
        oak.stop()
        if v is not None:
            v.close()
        if preview:
            import cv2
            cv2.destroyAllWindows()
    summary = {"world": sc.name, "sim_time_s": round(core.t, 2), "collisions": core.collisions,
               "battery_v": round(core.fc.s.battery_v, 2)}
    if log_path:
        Path(log_path).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary
