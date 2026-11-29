"""
Search-and-rescue mission runner (in-process: physics, OAK rendering, SLAM, mapping,
victim detection and the explorer in one loop - deterministic and fast).

    python -m oaksim sar --world worlds/buildings/apartment_3f.yaml --slam simvio --minutes 6
    python -m oaksim sar --world ... --slam rtabmap --rtabmap-db runs/sar/mission.db   # OAK plugged in

Outputs in --out:  metrics.json, events.log, map_floor<k>.png, mission_map.png, (video.mp4)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np

from ..oak.stereo import emulate_depth
from ..sim.core import SimCore
from ..slam.base import T_from, make_backend
from ..mapping.voxel import VoxelMap
from ..world.generator import Scenario
from .detector import OracleDetector
from .explorer import ClassicSAR, Explorer
from .planner import Planner


def _bounds(sc: Scenario, info: dict):
    if "building" in info:
        B = info["building"]
        hw = B["width"] / 2
        return ([min(-4.0, sc.spawn[0] - 1.5), -hw - 1.0, 0.0],
                [B["length"] + 1.0, hw + 1.0, B["floors"] * B["floor_height"] + 0.6])
    sx, sy = sc.size
    return ([-sx / 2 - 1, -sy / 2 - 1, 0.0], [sx / 2 + 1, sy / 2 + 1, sc.height + 0.5])


def _gt_cells(info: dict, res: float = 0.2):
    """Cells (x, y, floor) that a complete search should have seen, from the GT room list."""
    if "building" not in info:
        return None
    B = info["building"]
    cells = []
    for r in B["rooms"]:
        xs = np.arange(r["x0"] + 0.3, r["x1"] - 0.3, res)
        ys = np.arange(r["y0"] + 0.3, r["y1"] - 0.3, res)
        for x in xs:
            for y in ys:
                cells.append((x, y, r["floor"]))
    return np.array(cells)


def run_sar(world: Path, slam: str = "simvio", minutes: float = 6.0, out: Optional[Path] = None,
            perception_hz: float = 5.0, seed: int = 0, viewer: bool = False, video: bool = False,
            preview: bool = False, rtabmap_db: Optional[str] = None, cam_pitch_deg: float = -12.0,
            policy: Optional[str] = None, log=print) -> dict:
    import cv2
    world = Path(world)
    sc = Scenario.load(world)
    from ..oak.spec import OakSpec
    # SAR mount: camera tilted down so victims on the floor are visible from ~2 m
    core = SimCore.from_scenario(sc, base_dir=world.resolve().parent,
                                 oak=OakSpec(mount_pitch_deg=cam_pitch_deg))
    info = core.info
    out = Path(out or f"runs/sar_{sc.name}_{time.strftime('%Y%m%d_%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    spec = core.oak_spec
    K = [[spec.fx, 0, (spec.width - 1) / 2], [0, spec.fx, (spec.height - 1) / 2], [0, 0, 1]]
    H = info.get("building", {}).get("floor_height", sc.height)
    nfloors = info.get("building", {}).get("floors", 1)

    # ---- take off (pilot) -------------------------------------------------------
    core.fc.set_mode("GUIDED")
    core.fc.arm(True)
    core.fc.takeoff(1.2, core.pos)
    core.step(5.0)
    home = core.pos.copy()

    det = OracleDetector(core, seed=seed)
    body_T_cam = np.linalg.inv(T_from(core.R, core.pos)) @ det.gt_cam()
    kw = {"db_path": rtabmap_db} if slam == "rtabmap" else {}
    backend = make_backend(slam, core, seed=seed, **kw)
    vm = VoxelMap(*_bounds(sc, info), res=0.2)
    planner = Planner(vm, inflate_xy=0.35, inflate_z=0.3, floor_height=H)
    area = None
    if "building" in info:
        B = info["building"]
        area = (0.0, -B["width"] / 2, B["length"], B["width"] / 2)
    if policy:
        from .learned import LearnedSAR
        pol = LearnedSAR(policy, floor_height=H, home=home, mission_s=minutes * 60.0)
    else:
        pol = ClassicSAR(H)
    explorer = Explorer(planner, pol, home, mission_s=minutes * 60.0, log=log, search_area=area)

    v = None
    if viewer:
        import mujoco.viewer
        v = mujoco.viewer.launch_passive(core.model, core.data, show_left_ui=False, show_right_ui=False)
        v.cam.type, v.cam.trackbodyid = 1, core.body_id
        v.cam.distance, v.cam.elevation = 3.0, -25
    vw = None
    if video:
        vw = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), perception_hz, (640, 400))

    gt_traj, est_traj = [], []
    est_T = T_from(core.R, core.pos)
    depth = None
    depth_ahead = None
    dt_ctrl = 0.1
    next_perc = 0.0
    t_wall = time.time()
    t0 = core.t
    imu_since = []
    floor_done = False
    log(f"[sar] world {sc.name}: {nfloors} floor(s), {len(info.get('building', {}).get('victims', []))} "
        f"victims hidden, slam={slam}, budget {minutes:.1f} min")
    try:
        while True:
            t = core.t - t0
            imu_since += core.pop_imu()
            if t >= next_perc:
                b = core.oak.capture()
                depth = emulate_depth(b.gt_depth, b.left, spec, core.rng)
                T_new = backend.update(core, b, depth, imu_since)
                imu_since = []
                if T_new is not None:
                    est_T = T_new
                wTc = est_T @ body_T_cam
                vm.integrate(depth, K, wTc)
                vm.carve(est_T[:3, 3])
                det.update(t, b.left, b.gt_depth, depth, K, wTc)
                h, w = depth.shape
                roi = depth[h // 2 - 30:h // 2 + 30, w // 2 - 50:w // 2 + 50]
                vals = roi[roi > 0]
                depth_ahead = float(np.percentile(vals, 10)) / 1000 if vals.size > 50 else None
                gt_traj.append(core.pos.tolist())
                est_traj.append(est_T[:3, 3].tolist())
                if vw is not None:
                    f = cv2.cvtColor(b.left, cv2.COLOR_GRAY2BGR)
                    cv2.putText(f, f"{explorer.state}  t={t:5.1f}s  victims={len(det.confirmed())}",
                                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    vw.write(f)
                if preview:
                    img = vm.slice_image(est_T[2, 3])
                    col = np.array([[90, 90, 90], [235, 235, 235], [20, 20, 20]], np.uint8)[img]
                    col = cv2.resize(col.transpose(1, 0, 2)[::-1], None, fx=3, fy=3,
                                     interpolation=cv2.INTER_NEAREST)
                    cv2.imshow("SAR map (current height)", col)
                    cv2.imshow("OAK left", b.left)
                    cv2.waitKey(1)
                next_perc = t + 1.0 / perception_hz

            cmd = explorer.step(t, est_T, depth_ahead, det, floor_done)
            if explorer.state == "LAND":
                core.fc.set_mode("LAND")
                core.step(8.0)
                break
            core.fc.set_velocity_body_frd(*cmd)
            if v is not None:
                with v.lock():
                    core.step(dt_ctrl)
                v.sync()
            else:
                core.step(dt_ctrl)
            if t > minutes * 60 + 90:
                log("[sar] hard time limit")
                break
            if core.fc.soc < 0.08:
                log("[sar] battery critical - landing")
                core.fc.set_mode("LAND")
                core.step(10.0)
                break
    except KeyboardInterrupt:
        log("[sar] interrupted")
    finally:
        if vw is not None:
            vw.release()
        if v is not None:
            v.close()
        slam_info = backend.info()
        backend.close()
        core.oak.close()

    metrics = _metrics(core, info, vm, det, np.array(gt_traj), np.array(est_traj), home, H)
    metrics.update({"world": sc.name, "slam": slam, "policy": pol.name, "slam_info": slam_info, "mission_s": round(core.t - t0, 1),
                    "wall_s": round(time.time() - t_wall, 1), "events": explorer.events[-40:]})
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "events.log").write_text("\n".join(explorer.events), encoding="utf-8")
    _render_maps(out, vm, info, det, np.array(gt_traj), np.array(est_traj), H, nfloors)
    log(f"\n[sar] coverage {metrics['coverage_pct']}% | victims {metrics['victims_found']}/"
        f"{metrics['victims_total']} (false {metrics['false_victims']}) | floors {metrics['floors_reached']} | "
        f"collisions {metrics['collisions']} | pose RMSE {metrics['pose_rmse_m']} m | "
        f"home {'yes' if metrics['returned_home'] else 'no'} -> {out}")
    return metrics


def _metrics(core, info, vm, det, gt, est, home, H):
    m = {}
    cells = _gt_cells(info, vm.res)
    if cells is not None and len(cells):
        st = vm.state()
        known = 0
        per_floor = {}
        for f in np.unique(cells[:, 2]).astype(int):
            c = cells[cells[:, 2] == f]
            hit = 0
            for z in (f * H + 0.9, f * H + 1.3, f * H + 1.7):
                P = np.column_stack([c[:, 0], c[:, 1], np.full(len(c), z)])
                ijk = vm.idx(P)
                ok = vm.inside(ijk)
                k = np.zeros(len(c), bool)
                k[ok] = st[tuple(ijk[ok].T)] != -1
                hit = np.maximum(hit, k)
            per_floor[int(f)] = round(100 * float(np.mean(hit)), 1)
            known += int(np.sum(hit))
        m["coverage_pct"] = round(100 * known / len(cells), 1)
        m["coverage_per_floor"] = per_floor
    else:
        m["coverage_pct"] = round(100 * float((vm.state() != -1).mean()), 1)
    victims = info.get("building", {}).get("victims", [])
    found, used = [], set()
    for tr in det.confirmed():
        best, bd = None, 1.5
        for v in victims:
            dd = float(np.linalg.norm(np.array(v["pos"]) - tr.pos))
            if dd < bd and v["id"] not in used:
                best, bd = v, dd
        if best is not None:
            used.add(best["id"])
            found.append({"id": best["id"], "floor": best["floor"], "room": best["room_name"],
                          "pose": best["pose"], "pos_error_m": round(bd, 2), "time_s": round(tr.confirmed_t, 1)})
    # confirmed tracks that sit on an already-found victim are duplicates, not false alarms
    dup = 0
    for tr in det.confirmed():
        near = [v for v in victims if np.linalg.norm(np.array(v["pos"]) - tr.pos) < 2.0]
        if near and not any(abs(f["time_s"] - round(tr.confirmed_t, 1)) < 1e-6 for f in found):
            dup += 1
    m["victims_total"] = len(victims)
    m["victims_found"] = len(found)
    m["duplicate_reports"] = dup
    m["false_victims"] = len(det.confirmed()) - len(found) - dup
    m["victims"] = found
    m["missed"] = [{"id": v["id"], "floor": v["floor"], "room": v["room_name"], "pose": v["pose"]}
                   for v in victims if v["id"] not in used]
    m["collisions"] = len(core.collisions)
    m["contact_time_s"] = round(core.contact_time, 1)
    m["collision_log"] = core.collisions[:15]
    if len(gt):
        err = np.linalg.norm(gt - est, axis=1)
        m["pose_rmse_m"] = round(float(np.sqrt(np.mean(err ** 2))), 3)
        m["pose_max_err_m"] = round(float(err.max()), 3)
        m["path_length_m"] = round(float(np.sum(np.linalg.norm(np.diff(gt, axis=0), axis=1))), 1)
        m["floors_reached"] = sorted({int(z // H) for z in gt[:, 2] if z > 0.5})
    else:
        m.update(pose_rmse_m=None, pose_max_err_m=None, path_length_m=0, floors_reached=[])
    m["returned_home"] = bool(np.linalg.norm(core.pos[:2] - home[:2]) < 1.5 and core.landed())
    m["battery_used_pct"] = round(100 * (1 - core.fc.soc), 1)
    return m


def _render_maps(out, vm, info, det, gt, est, H, nfloors):
    import cv2
    S = 8
    col = np.array([[110, 110, 110], [240, 240, 240], [25, 25, 25]], np.uint8)
    tiles = []

    def px(x, y):
        return int((x - vm.bmin[0]) / vm.res * S), int((vm.shape[1] - (y - vm.bmin[1]) / vm.res) * S)

    for f in range(nfloors):
        z = f * H + 1.2
        img = col[vm.slice_image(z)]
        img = cv2.resize(img.transpose(1, 0, 2)[::-1], None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
        for r in info.get("building", {}).get("rooms", []):
            if r["floor"] == f:
                cv2.rectangle(img, px(r["x0"], r["y1"]), px(r["x1"], r["y0"]), (0, 200, 255), 1)
        for traj, c in ((gt, (0, 170, 0)), (est, (0, 140, 255))):
            pts = [px(p[0], p[1]) for p in traj if f * H <= p[2] < (f + 1) * H]
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(img, a, b, c, 2)
        for v in info.get("building", {}).get("victims", []):
            if v["floor"] == f:
                x, y = px(v["pos"][0], v["pos"][1])
                cv2.drawMarker(img, (x, y), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 26, 4)
        for tr in det.confirmed():
            if f * H - 0.5 <= tr.pos[2] < (f + 1) * H - 0.5:
                cv2.circle(img, px(tr.pos[0], tr.pos[1]), 16, (0, 200, 0), 3)
        cv2.putText(img, f"floor {f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2)
        cv2.imwrite(str(out / f"map_floor{f}.png"), img)
        tiles.append(img)
    if tiles:
        legend = np.full((40, tiles[0].shape[1], 3), 255, np.uint8)
        cv2.putText(legend, "green: true path  orange: SLAM estimate  red X: victim  green O: found  yellow: rooms",
                    (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        cv2.imwrite(str(out / "mission_map.png"), np.vstack(tiles + [legend]))
