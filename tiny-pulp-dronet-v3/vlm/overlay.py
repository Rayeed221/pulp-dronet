#-----------------------------------------------------------------------------#
# File:    vlm/overlay.py                                                     #
# Draw the camera frame + PULP-Dronet outputs + VLM understanding (OpenCV).   #
#-----------------------------------------------------------------------------#

from __future__ import annotations

import math
import textwrap
from typing import Optional

import numpy as np
from PIL import Image

from .fusion import FusedCommand
from .scene import SceneUnderstanding

GREEN, RED, YELLOW, WHITE, CYAN, GRAY = (0, 200, 0), (0, 0, 255), (0, 220, 255), (255, 255, 255), (255, 200, 0), (150, 150, 150)


def render(image: Image.Image, steer: Optional[float] = None, coll: Optional[float] = None,
           scene: Optional[SceneUnderstanding] = None, cmd: Optional[FusedCommand] = None,
           summary: str = "", status: str = "", goal: Optional[str] = None,
           scale: int = 2, panel_w: int = 460) -> np.ndarray:
    import cv2
    frame = np.array(image.convert("RGB"))[:, :, ::-1].copy()
    h, w = frame.shape[:2]
    frame = cv2.resize(frame, (w * scale, h * scale), interpolation=cv2.INTER_LINEAR)
    h, w = frame.shape[:2]

    # --- CNN outputs on the frame ---
    if steer is not None:
        cx, cy, L = w // 2, h - 30, 80
        ang = -steer * math.pi / 2  # + steer = left
        ex, ey = int(cx - L * math.sin(-ang)), int(cy - L * math.cos(ang))
        cv2.arrowedLine(frame, (cx, cy), (ex, ey), GREEN, 3, tipLength=0.25)
        cv2.putText(frame, f"steer {steer:+.2f}", (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREEN, 2)
    if coll is not None:
        bar_h = int((h - 20) * coll)
        color = RED if coll > 0.7 else (YELLOW if coll > 0.4 else GREEN)
        cv2.rectangle(frame, (w - 22, h - 10 - bar_h), (w - 8, h - 10), color, -1)
        cv2.rectangle(frame, (w - 22, 10), (w - 8, h - 10), WHITE, 1)
        cv2.putText(frame, f"coll {coll:.2f}", (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    if cmd is not None and cmd.yaw_bias:
        cx, cy = w // 2, h - 30
        ex = int(cx - 120 * cmd.yaw_bias)
        cv2.arrowedLine(frame, (cx, cy - 6), (ex, cy - 6), CYAN, 2, tipLength=0.3)

    # --- side panel with the VLM understanding ---
    panel = np.zeros((max(h, 480), panel_w, 3), np.uint8)
    y = [22]

    def put(text, color=WHITE, size=0.5, width=52, bold=1):
        for ln in textwrap.wrap(str(text), width) or [""]:
            if y[0] > panel.shape[0] - 8:
                return
            cv2.putText(panel, ln, (10, y[0]), cv2.FONT_HERSHEY_SIMPLEX, size, color, bold)
            y[0] += int(22 * size / 0.5)

    put("PULP-Dronet + Qwen3.5-0.8B co-pilot", CYAN, 0.55, bold=2)
    if goal:
        put(f"Goal: {goal}", YELLOW)
    y[0] += 4
    if scene is not None:
        put(f"Scene: {scene.scene}   (conf {scene.confidence:.2f}, {scene.latency_s:.1f}s)", GREEN)
        put(f"Sees: {scene.description}")
        if scene.obstacles:
            put("Obstacles: " + ", ".join(f"{o['name']} ({o['position']}, {o['distance']})" for o in scene.obstacles[:4]))
        put(f"Free space: {scene.free_space}   path clear: {scene.path_clear}")
        if goal:
            put(f"Goal visible: {scene.goal_visible}  direction: {scene.goal_direction}", YELLOW)
        put(f"VLM advice: {scene.suggested_action}", CYAN, 0.55, bold=2)
    else:
        put("Waiting for the VLM...", GRAY)
    y[0] += 6
    if cmd is not None:
        put(f"Command: fwd {cmd.forward_velocity:.2f} m/s, yaw {cmd.yaw_rate:+.0f} deg/s", GREEN, 0.5, bold=2)
        put(f"(speed x{cmd.speed_scale:.2f}, yaw bias {cmd.yaw_bias:+.2f}) {cmd.reason}", GRAY, 0.45, width=58)
    if summary:
        y[0] += 6
        put("Where it is going:", YELLOW)
        put(summary, WHITE, 0.45, width=58)
    if status:
        y[0] = panel.shape[0] - 10
        cv2.putText(panel, status[:70], (10, y[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GRAY, 1)

    if frame.shape[0] < panel.shape[0]:
        pad = np.zeros((panel.shape[0] - frame.shape[0], frame.shape[1], 3), np.uint8)
        frame = np.vstack([frame, pad])
    return np.hstack([frame, panel])
