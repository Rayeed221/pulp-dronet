"""
In-process DroNet reflex (same math as run_dronet_oak.py) for recording / evaluation
without the network link. Uses the ONNX model, the OAK crop geometry and the
emulated StereoDepth.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

# preprocessing constants copied from run_dronet_oak.py (OV9282 640x400 binned)
CROP_X0, CROP_Y0, CROP_X1, CROP_Y1 = 122, 36, 517, 364
MODEL_INPUT_SIZE = 200
DEPTH_ROI_FRAC = 0.15
DEPTH_COLLISION_MM = 2000


def crop_for_model(left: np.ndarray) -> np.ndarray:
    import cv2
    c = left[CROP_Y0:CROP_Y1, CROP_X0:CROP_X1]
    return cv2.resize(c, (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), interpolation=cv2.INTER_LINEAR)


def center_depth_mm(depth: np.ndarray, frac: float = DEPTH_ROI_FRAC) -> float:
    h, w = depth.shape
    rh, rw = int(h * frac), int(w * frac)
    roi = depth[(h - rh) // 2:(h + rh) // 2, (w - rw) // 2:(w + rw) // 2]
    v = roi[roi > 0]
    return float(np.median(v)) if v.size else 0.0


def _halves_bias(a: np.ndarray, b: np.ndarray, thresh: float) -> float:
    av, bv = a[a > 0], b[b > 0]
    if av.size == 0 or bv.size == 0:
        return 0.0
    am, bm = float(np.median(av)), float(np.median(bv))
    if am + bm < 1.0:
        return 0.0
    bias = (bm - am) / (am + bm)
    return 0.0 if abs(bias) < thresh else float(np.clip(bias, -1, 1))


def biases(depth: np.ndarray, frac: float = DEPTH_ROI_FRAC) -> tuple[float, float]:
    """(lateral, vertical) exactly like get_horizontal_bias / get_vertical_bias in
    run_dronet_oak.py: + = go right / go down."""
    h, w = depth.shape
    rh, rw = int(h * frac), int(w * frac)
    y0, x0 = (h - rh) // 2, (w - rw) // 2
    roi = depth[y0:y0 + rh, x0:x0 + rw]
    lat = _halves_bias(roi[:, : rw // 2], roi[:, rw // 2:], 0.05)
    ver = _halves_bias(roi[: rh // 2], roi[rh // 2:], 0.08)
    return lat, ver


class DroNetONNX:
    def __init__(self, onnx_path: Path, scale: float = 1 / 255.0):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.outs = [o.name for o in self.sess.get_outputs()]
        self.scale = scale

    def __call__(self, crop200: np.ndarray) -> tuple[float, float]:
        x = (crop200.astype(np.float32) * self.scale)[None, None].astype(np.float16).astype(np.float32)
        res = dict(zip(self.outs, self.sess.run(self.outs, {self.inp: x})))
        steer = float(np.asarray(res.get("steer", list(res.values())[0])).flat[0])
        coll = float(np.asarray(res.get("coll", list(res.values())[-1])).flat[0])
        return float(np.clip(steer, -1, 1)), float(np.clip(coll, 0, 1))


def find_dronet_onnx(explicit: Optional[str] = None) -> Path:
    here = Path(__file__).resolve()
    cands = [Path(explicit)] if explicit else []
    cands.append(here.parents[3] / "tiny-pulp-dronet-v3" / "oak_d_lite_dronet" / "dronet_tiny.onnx")
    for c in cands:
        if c.exists():
            return c
    raise FileNotFoundError("dronet_tiny.onnx not found - pass --onnx path/to/model.onnx")
