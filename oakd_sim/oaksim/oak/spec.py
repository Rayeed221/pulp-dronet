"""
OAK-D Lite camera rig specification.

Defaults follow the OAK-D Lite datasheet values used by run_dronet_oak.py:
  * 2x OV9282 global-shutter mono, used in 640x400 (binned) GRAY8 mode
  * stereo baseline 7.5 cm, HFOV ~73 deg
  * RGB IMX214 in the middle (rendered at a reduced size here)

If you have your own device, replace hfov_deg / baseline_m with the values from
your calibration (`python -c "import depthai as dai; d=dai.Device(); print(d.readCalibration().getCameraIntrinsics(dai.CameraBoardSocket.CAM_B, 640, 400))"`).
MuJoCo cameras use square pixels and a vertical FOV, which is derived from HFOV.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class OakSpec:
    width: int = 640
    height: int = 400
    hfov_deg: float = 73.0
    baseline_m: float = 0.075
    fps: float = 30.0
    rgb_width: int = 640
    rgb_height: int = 360
    rgb_hfov_deg: float = 69.0
    # mount on the drone body (MuJoCo body frame, FLU, metres)
    mount_pos: tuple = (0.10, 0.0, 0.02)
    mount_pitch_deg: float = 0.0       # + = camera tilted up
    # StereoDepth emulation
    max_disparity_px: float = 95.0     # OAK default (no extended disparity)
    max_range_m: float = 15.0
    subpixel: bool = False

    @property
    def fovy_deg(self) -> float:
        t = math.tan(math.radians(self.hfov_deg) / 2) * self.height / self.width
        return math.degrees(2 * math.atan(t))

    @property
    def rgb_fovy_deg(self) -> float:
        t = math.tan(math.radians(self.rgb_hfov_deg) / 2) * self.rgb_height / self.rgb_width
        return math.degrees(2 * math.atan(t))

    @property
    def fx(self) -> float:
        return (self.width / 2) / math.tan(math.radians(self.hfov_deg) / 2)

    @property
    def min_depth_m(self) -> float:
        return self.fx * self.baseline_m / self.max_disparity_px
