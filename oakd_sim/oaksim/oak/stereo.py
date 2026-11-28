"""
StereoDepth emulation.

Two modes:
  emulated  ground-truth depth -> disparity -> OAK-like artefacts -> depth (fast)
            * integer disparity quantisation (subpixel off), sub-pixel jitter
            * holes where the left image has no texture (block matching fails)
            * holes on depth discontinuities (occlusion / left-right check)
            * invalid closer than min depth (max disparity 95 px) or past max range
  sgbm      real block matching on the rendered left/right pair (cv2.StereoSGBM)
            - slower, but artefacts come from an actual algorithm

Output: uint16 millimetres, 0 = invalid  (same as depthai StereoDepth.depth).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .spec import OakSpec


def emulate_depth(gt_depth_m: np.ndarray, left: np.ndarray, spec: OakSpec,
                  rng: Optional[np.random.Generator] = None,
                  jitter_px: float = 0.15, texture_thresh: float = 2.5) -> np.ndarray:
    import cv2
    rng = rng or np.random.default_rng()
    f, B = spec.fx, spec.baseline_m
    z = np.where(gt_depth_m > 1e-3, gt_depth_m, np.inf)
    disp = (f * B / z).astype(np.float32)
    disp = disp + rng.normal(0.0, jitter_px, disp.shape)
    if not spec.subpixel:
        disp = np.round(disp)
    else:
        disp = np.round(disp * 8) / 8
    valid = (disp >= 1.0) & (disp <= spec.max_disparity_px)
    # textureless regions: local std of the left image (7x7)
    lf = left.astype(np.float32)
    mu = cv2.blur(lf, (7, 7))
    var = cv2.blur(lf * lf, (7, 7)) - mu * mu
    valid &= np.sqrt(np.maximum(var, 0)) > texture_thresh
    # occlusion edges: big disparity jumps
    gx = np.abs(cv2.Sobel(np.nan_to_num(disp, posinf=0).astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))
    valid &= gx < 8.0 * 4
    with np.errstate(divide="ignore"):
        depth = np.where(valid, f * B / np.maximum(disp, 1e-6), 0.0)
    depth[depth > spec.max_range_m] = 0.0
    return (depth * 1000.0).astype(np.uint16)


class SGBMStereo:
    def __init__(self, spec: OakSpec):
        import cv2
        self.spec = spec
        nd = int(np.ceil(spec.max_disparity_px / 16) * 16)
        self.sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=7,
                                          P1=8 * 49, P2=32 * 49, uniquenessRatio=10,
                                          speckleWindowSize=100, speckleRange=2,
                                          disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def __call__(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        disp = self.sgbm.compute(left, right).astype(np.float32) / 16.0
        valid = disp > 0.5
        depth = np.zeros_like(disp)
        depth[valid] = self.spec.fx * self.spec.baseline_m / disp[valid]
        depth[depth > self.spec.max_range_m] = 0
        return (depth * 1000).astype(np.uint16)
