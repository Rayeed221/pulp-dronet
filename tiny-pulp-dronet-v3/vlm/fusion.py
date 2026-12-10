#-----------------------------------------------------------------------------#
# File:    vlm/fusion.py                                                      #
# Fuse the fast, reactive PULP-Dronet CNN (steering + collision, ~19-139 fps) #
# with the slow, semantic Qwen3.5-0.8B VLM (~0.5-5 Hz).                       #
#                                                                             #
# Safety principle: the CNN stays in charge of collision avoidance.           #
#   - The VLM can only REDUCE the forward speed (speed scale in [0, 1]).      #
#   - The VLM can add a BOUNDED yaw bias (|bias| <= max_yaw_bias).            #
#   - A VLM answer older than `max_age_s` is ignored.                         #
#   - The VLM can request stop / land (always the conservative direction).    #
# The same rules are implemented in the drone firmware (apply_vlm_copilot in  #
# drone-applications/crazyflie-dronet-app/src/app_dronet.c).                  #
#-----------------------------------------------------------------------------#

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Optional

from .scene import SceneUnderstanding


@dataclass
class FusionConfig:
    max_forward: float = 0.5          # [m/s] same as MAX_FORWARD_INDEX on the drone
    yaw_scaling: float = 90.0         # [deg/s] same as YAW_SCALING on the drone
    critical_prob_coll: float = 0.7   # emergency brake threshold (CNN)
    max_yaw_bias: float = 0.5         # same as VLM_MAX_YAW_BIAS on the drone
    turn_bias: float = 0.4            # yaw bias for "turn_left/right" advice
    goal_bias: float = 0.25           # yaw bias toward a visible goal
    slow_down_scale: float = 0.5      # speed scale for "slow_down" advice
    blocked_scale: float = 0.6        # speed scale when the VLM says the path is not clear
    max_age_s: float = 3.0            # ignore VLM answers older than this
    min_confidence: float = 0.3       # ignore VLM answers less confident than this
    allow_land: bool = True           # let the VLM request a landing


@dataclass
class FusedCommand:
    steer_cnn: float                  # CNN steering [-1, 1]
    coll_cnn: float                   # CNN collision probability [0, 1]
    yaw_bias: float                   # VLM yaw bias [-max_yaw_bias, max_yaw_bias]
    speed_scale: float                # VLM speed scale [0, 1]
    forward_velocity: float           # final forward velocity [m/s]
    yaw_rate: float                   # final yaw-rate [deg/s], + = left
    land: bool = False
    vlm_used: bool = False
    reason: str = ""

    def to_dict(self):
        return asdict(self)


class DronetVLMFusion:
    def __init__(self, cfg: Optional[FusionConfig] = None):
        self.cfg = cfg or FusionConfig()

    def vlm_inputs(self, scene: Optional[SceneUnderstanding], scene_time: Optional[float] = None,
                   now: Optional[float] = None):
        """Translate a VLM scene understanding into (yaw_bias, speed_scale, land, reason)."""
        c = self.cfg
        if scene is None:
            return 0.0, 1.0, False, "no VLM answer yet"
        now = time.time() if now is None else now
        if scene_time is not None and (now - scene_time) > c.max_age_s:
            return 0.0, 1.0, False, f"VLM answer too old ({now - scene_time:.1f}s)"
        if scene.confidence < c.min_confidence:
            return 0.0, 1.0, False, f"VLM not confident ({scene.confidence:.2f})"

        bias, scale, land, why = 0.0, 1.0, False, []
        a = scene.suggested_action
        if a == "turn_left":
            bias += c.turn_bias; why.append("VLM: turn left")
        elif a == "turn_right":
            bias -= c.turn_bias; why.append("VLM: turn right")
        elif a == "slow_down":
            scale = min(scale, c.slow_down_scale); why.append("VLM: slow down")
        elif a == "stop":
            scale = 0.0; why.append("VLM: stop")
        elif a == "land" and c.allow_land:
            scale = 0.0; land = True; why.append("VLM: land")

        if scene.path_clear is False:
            scale = min(scale, c.blocked_scale); why.append("VLM: path blocked")
            # steer toward the free space if the VLM saw one
            if a not in ("turn_left", "turn_right"):
                if scene.free_space == "left":
                    bias += c.turn_bias * 0.5
                elif scene.free_space == "right":
                    bias -= c.turn_bias * 0.5

        if scene.goal_visible and scene.goal_direction in ("left", "right"):
            bias += c.goal_bias if scene.goal_direction == "left" else -c.goal_bias
            why.append(f"goal on the {scene.goal_direction}")

        bias = max(-c.max_yaw_bias, min(c.max_yaw_bias, bias))
        scale = max(0.0, min(1.0, scale))
        return bias, scale, land, ", ".join(why) or "VLM: go forward"

    def fuse(self, steer: float, coll: float, scene: Optional[SceneUnderstanding] = None,
             scene_time: Optional[float] = None, now: Optional[float] = None) -> FusedCommand:
        """Compute the final command, mirroring the on-board controller."""
        c = self.cfg
        # --- PULP-Dronet on-board logic (linear mode) ---
        forward = max(0.0, (1.0 - coll) * c.max_forward)
        if forward < (1.0 - c.critical_prob_coll) * c.max_forward:
            forward = 0.0  # emergency brake
        yaw = steer * c.yaw_scaling
        # --- VLM co-pilot ---
        bias, scale, land, reason = self.vlm_inputs(scene, scene_time, now)
        vlm_used = (bias != 0.0 or scale != 1.0 or land)
        return FusedCommand(
            steer_cnn=float(steer), coll_cnn=float(coll), yaw_bias=bias, speed_scale=scale,
            forward_velocity=forward * scale, yaw_rate=yaw + bias * c.yaw_scaling,
            land=land, vlm_used=vlm_used, reason=reason)
