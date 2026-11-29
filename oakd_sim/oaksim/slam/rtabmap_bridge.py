"""
DepthAI v3 RTABMapVIO + RTABMapSLAM driven by the simulator.

How it works
  * Uses the REAL `depthai` package (run the SAR mission in the simulator process, not
    through `oaksim drone`, so `import depthai` is the real library).
  * The RTAB-Map nodes are host nodes, but on start-up they read the camera calibration
    from the pipeline's device (verified: with no device, RTABMapVIO::initialize crashes
    in DeviceBase::getCalibration). So an OAK must be plugged in - it only provides
    calibration; all images and IMU come from the simulator.
  * To make the device calibration match the simulated camera exactly, the bridge reads
    the device calibration and overrides - for this session only, nothing is flashed -
    CAM_B/CAM_C intrinsics (sim pinhole, no distortion), the 7.5 cm baseline and
    IMU->CAM_B extrinsics (identity: the sim IMU is reported in the camera optical frame).
  * The internal Sync sub-nodes are switched to run on the host.
  * The local transform base_link -> camera optical frame is set from the OAK mount on the
    drone, so RTAB-Map's output is the drone body pose (ROS: x fwd, y left, z up = FLU).

Outputs used: slam.transform (map->base with loop closures), odom.transform (VIO only),
slam.occupancyGridMap (2-D grid image). The .db file can be opened in RTAB-Map's
desktop viewer (`--rtabmap-db mission.db`).
"""

from __future__ import annotations

import math
import time
from datetime import timedelta
from pathlib import Path
from typing import Optional

import numpy as np

from .base import SlamBackend, T_from, rot_rpy


def _quat_to_R(qx, qy, qz, qw) -> np.ndarray:
    x, y, z, w = qx, qy, qz, qw
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class RtabmapBridge(SlamBackend):
    name = "rtabmap"

    IMU_MODES = ("calib", "optical", "body_flu", "body_frd", "none")
    # Rotation base_link -> camera optical (ROS convention); see slamcheck: RTAB-Map's output
    # turned out to have this rotation applied a second time, so `fix` undoes it.
    R_BO = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])

    def __init__(self, core, db_path: Optional[str] = None, params: Optional[dict] = None,
                 log=print, imu_mode: str = "calib", output_fix: str = "slam_fixed"):
        import depthai as dai
        if getattr(dai, "IS_SIMULATED", False):
            raise RuntimeError("rtabmap backend needs the real depthai package, but `depthai` "
                               "resolves to the sim shim. Run `python -m oaksim sar ...` directly, "
                               "not through `oaksim drone`.")
        for n in ("RTABMapVIO", "RTABMapSLAM"):
            if not hasattr(dai.node, n):
                raise RuntimeError(f"this depthai build ({dai.__version__}) has no node.{n}")
        self.dai, self.log, self.core = dai, log, core
        if imu_mode not in self.IMU_MODES:
            raise ValueError(f"imu_mode must be one of {self.IMU_MODES}")
        self.imu_mode = imu_mode
        self.output_fix = output_fix          # slam | odom | slam_fixed | odom_fixed
        self.R_imu_from_cam = np.eye(3)
        spec = core.oak_spec
        self.W, self.H = spec.width, spec.height
        self.K = [[spec.fx, 0.0, (self.W - 1) / 2.0], [0.0, spec.fx, (self.H - 1) / 2.0], [0.0, 0.0, 1.0]]

        devs = dai.Device.getAllAvailableDevices()
        if not devs:
            raise RuntimeError("RTAB-Map nodes need an OAK connected (calibration source). "
                               "Plug in the OAK-D Lite or use --slam simvio.")
        self.device = dai.Device()
        calib = self.device.readCalibration()
        B, C = dai.CameraBoardSocket.CAM_B, dai.CameraBoardSocket.CAM_C
        I3 = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]
        for sock in (B, C):
            calib.setCameraIntrinsics(sock, self.K, self.W, self.H)
            calib.setDistortionCoefficients(sock, [0.0] * 14)
        calib.setCameraExtrinsics(B, C, I3, [-spec.baseline_m * 100.0, 0.0, 0.0],
                                  [-spec.baseline_m * 100.0, 0.0, 0.0])
        calib.setImuExtrinsics(B, I3, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        calib.setStereoLeft(B, I3)
        calib.setStereoRight(C, I3)
        self.device.setCalibration(calib)          # session only - never flashed
        log(f"[rtabmap] calibration source: {self.device.getDeviceName()} (overridden to sim camera)")
        # read back what the host nodes will actually use
        try:
            cb = self.device.getCalibration()
            Kd = np.array(cb.getCameraIntrinsics(B, self.W, self.H))
            Ri = np.array(cb.getImuToCameraExtrinsics(B, False))
            # Ri maps IMU coordinates -> CAM_B optical; samples must be expressed in the IMU frame
            self.R_imu_from_cam = Ri[:3, :3].T
            self.calib_readback = {"fx": round(float(Kd[0, 0]), 2), "cx": round(float(Kd[0, 2]), 2),
                                   "cy": round(float(Kd[1, 2]), 2),
                                   "baseline_cm": round(float(cb.getBaselineDistance(C, B)), 2),
                                   "imu_to_camB_rotation": np.round(Ri[:3, :3], 3).tolist()}
            log(f"[rtabmap] device now reports: {self.calib_readback}  (sim fx={spec.fx:.2f})")
        except Exception as exc:
            self.calib_readback = {"error": str(exc)}
            log(f"[rtabmap] could not read calibration back: {exc}")

        p = dai.Pipeline(self.device)
        odom = p.create(dai.node.RTABMapVIO)
        slam = p.create(dai.node.RTABMapSLAM)
        base = {"RGBD/CreateOccupancyGrid": "true", "Grid/3D": "true",
                "Rtabmap/SaveWMState": "true", "Grid/RangeMax": "6"}
        base.update(params or {})
        # no "Odom/ResetCountdown": a reset snaps the pose back to the origin (seen in slamcheck)
        odom.setParams({})
        slam.setParams(base)
        if db_path:
            slam.setDatabasePath(str(Path(db_path).resolve()))
            slam.setSaveDatabaseOnClose(True)
        # base_link -> camera optical (ROS convention: roll=-90, yaw=-90), plus mount pitch
        mx, my, mz = spec.mount_pos
        lt = dai.TransformData(mx + 0.0095, my + spec.baseline_m / 2, mz,
                               -math.pi / 2 - math.radians(spec.mount_pitch_deg), 0.0, -math.pi / 2)
        odom.setLocalTransform(lt)
        slam.setLocalTransform(lt)
        odom.transform.link(slam.odom)
        odom.passthroughRect.link(slam.rect)
        odom.passthroughDepth.link(slam.depth)
        self.q_rect = odom.rect.createInputQueue()
        self.q_depth = odom.depth.createInputQueue()
        self.q_imu = odom.imu.createInputQueue()
        self.q_odom = odom.transform.createOutputQueue(8, False)
        self.q_slam = slam.transform.createOutputQueue(8, False)
        self.q_grid = slam.occupancyGridMap.createOutputQueue(2, False)
        for n in p.getAllNodes():
            if n.getName() == "Sync" and hasattr(n, "setRunOnHost"):
                n.setRunOnHost(True)
        p.start()
        self.pipeline = p
        self.seq = 0
        self.imu_seq = 0
        self.last_map_T_base: Optional[np.ndarray] = None
        self.last_odom: Optional[np.ndarray] = None
        self.grid = None
        self.grid_origin = None
        self.world_T_map = T_from(core.R, core.pos)     # map frame = take-off body pose
        self.align = np.eye(4)                          # optional frame correction (see check.py)
        self.raw = None
        self.n_slam = self.n_odom = 0
        log("[rtabmap] RTABMapVIO -> RTABMapSLAM running on host")

    # ------------------------------------------------------------------
    def _ts(self, t: float):
        ts = self.dai.Timestamp()
        ts.sec, ts.nsec = int(t), int((t - int(t)) * 1e9)
        return ts

    def _frame(self, img: np.ndarray, typ, t: float):
        dai = self.dai
        f = dai.ImgFrame()
        f.setCvFrame(img, typ)
        f.setTimestamp(timedelta(seconds=t))
        f.setTimestampDevice(timedelta(seconds=t))
        f.setSequenceNum(self.seq)
        tf = dai.ImgTransformation(self.W, self.H)
        tf.setIntrinsicMatrix(self.K)
        tf.setSourceSize(self.W, self.H)
        f.setTransformation(tf)
        return f

    def _send_imu(self, samples: list) -> None:
        dai = self.dai
        if self.imu_mode == "none":
            return
        for t, a, g in samples:
            if self.imu_mode in ("optical", "calib"):   # body FLU -> camera optical (x r, y d, z f)
                ao, go = (-a[1], -a[2], a[0]), (-g[1], -g[2], g[0])
                if self.imu_mode == "calib":            # -> the IMU frame the device calibration declares
                    ao = tuple(self.R_imu_from_cam @ np.array(ao))
                    go = tuple(self.R_imu_from_cam @ np.array(go))
            elif self.imu_mode == "body_frd":
                ao, go = (a[0], -a[1], -a[2]), (g[0], -g[1], -g[2])
            else:                                       # body_flu: as simulated
                ao, go = tuple(a), tuple(g)
            pk = dai.IMUPacket()
            for rep, v in ((pk.acceleroMeter, ao), (pk.gyroscope, go)):
                rep.x, rep.y, rep.z = (float(c) for c in v)
                rep.timestamp = self._ts(t)
                rep.tsDevice = self._ts(t)
                rep.sequence = self.imu_seq
            m = dai.IMUData()
            m.packets = [pk]
            m.setTimestamp(timedelta(seconds=t))
            m.setTimestampDevice(timedelta(seconds=t))
            m.setSequenceNum(self.imu_seq)
            self.imu_seq += 1
            self.q_imu.send(m)

    @staticmethod
    def _T(td) -> np.ndarray:
        tr = td.getTranslation()
        q = td.getQuaternion()
        return T_from(_quat_to_R(q.qx, q.qy, q.qz, q.qw), [tr.x, tr.y, tr.z])

    def update(self, core, bundle, depth_mm, imu):
        dai = self.dai
        self._send_imu(imu)
        t = bundle.t
        self.q_rect.send(self._frame(bundle.left, dai.ImgFrame.Type.GRAY8, t))
        self.q_depth.send(self._frame(depth_mm, dai.ImgFrame.Type.RAW16, t))
        self.seq += 1
        deadline = time.time() + 0.05
        while time.time() < deadline:
            got = False
            while self.q_odom.has():
                self.last_odom = self._T(self.q_odom.get())
                self.n_odom += 1
                got = True
            while self.q_slam.has():
                self.last_map_T_base = self._T(self.q_slam.get())
                self.n_slam += 1
                got = True
            if got:
                break
            time.sleep(0.002)
        while self.q_grid.has():
            md = self.q_grid.get()                  # dai.MapData: .map (ImgFrame) + minX/minY origin
            try:
                self.grid = md.map.getCvFrame()
                self.grid_origin = (float(md.minX), float(md.minY))
            except Exception:
                pass
        src = self.last_odom if self.output_fix.startswith("odom") else self.last_map_T_base
        if src is None:
            src = self.last_odom if self.last_odom is not None else self.last_map_T_base
        if src is None:
            return None
        T = self.fixed(src) if self.output_fix.endswith("fixed") else src
        self.raw = T
        return self.world_T_map @ self.align @ T

    def fixed(self, T: np.ndarray) -> np.ndarray:
        """Undo the extra base->optical rotation found in RTAB-Map's output."""
        C = np.eye(4)
        C[:3, :3] = self.R_BO.T
        return C @ T @ C.T

    def info(self):
        return {"odom_msgs": self.n_odom, "slam_msgs": self.n_slam}

    def close(self):
        try:
            self.pipeline.stop()
        finally:
            self.device.close()
