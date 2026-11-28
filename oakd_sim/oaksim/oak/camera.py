"""
OakRig: renders what the OAK-D Lite sees.

capture() returns a FrameBundle with
    left, right : uint8 640x400 mono (OV9282-like: luminance, noise, gamma)
    gt_depth    : float32 metres, planar Z along the LEFT optical axis
    rgb         : uint8 BGR (only if requested)
    imu         : accel / gyro (body FLU) with noise
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import mujoco
import numpy as np

from .spec import OakSpec


@dataclass
class FrameBundle:
    seq: int
    t: float
    left: np.ndarray
    right: np.ndarray
    gt_depth: np.ndarray
    rgb: Optional[np.ndarray] = None
    imu: dict = field(default_factory=dict)


class OakRig:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, spec: OakSpec,
                 rng: Optional[np.random.Generator] = None, noise_std: float = 2.0):
        self.m, self.d, self.spec = model, data, spec
        self.rng = rng or np.random.default_rng(0)
        self.noise_std = noise_std
        self._r_mono = mujoco.Renderer(model, spec.height, spec.width)
        self._r_rgb = None
        self._seq = 0
        self.fog = False               # SimCore enables it for foggy scenarios
        self.cam = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, n)
                    for n in ("cam_left", "cam_right", "cam_rgb")}
        self._accel = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "accel")]
        self._gyro = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "gyro")]

    def _render(self, r: mujoco.Renderer, cam: str, depth: bool = False) -> np.ndarray:
        if depth:
            r.enable_depth_rendering()
        r.update_scene(self.d, camera=self.cam[cam])
        if self.fog:
            r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
        out = r.render()
        if depth:
            r.disable_depth_rendering()
        return out

    def _mono(self, rgb: np.ndarray) -> np.ndarray:
        y = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
        if self.noise_std > 0:
            y = y + self.rng.normal(0.0, self.noise_std, y.shape)
        return np.clip(y, 0, 255).astype(np.uint8)

    def capture(self, want_rgb: bool = False) -> FrameBundle:
        left = self._mono(self._render(self._r_mono, "cam_left"))
        right = self._mono(self._render(self._r_mono, "cam_right"))
        depth = self._render(self._r_mono, "cam_left", depth=True).astype(np.float32)
        rgb = None
        if want_rgb:
            if self._r_rgb is None:
                self._r_rgb = mujoco.Renderer(self.m, self.spec.rgb_height, self.spec.rgb_width)
            rgb = self._render(self._r_rgb, "cam_rgb")[..., ::-1].copy()      # -> BGR
        acc = self.d.sensordata[self._accel:self._accel + 3] + self.rng.normal(0, 0.05, 3)
        gyr = self.d.sensordata[self._gyro:self._gyro + 3] + self.rng.normal(0, 0.003, 3)
        self._seq += 1
        return FrameBundle(self._seq, float(self.d.time), left, right, depth, rgb,
                           {"accel": acc.tolist(), "gyro": gyr.tolist()})

    def close(self) -> None:
        self._r_mono.close()
        if self._r_rgb is not None:
            self._r_rgb.close()
