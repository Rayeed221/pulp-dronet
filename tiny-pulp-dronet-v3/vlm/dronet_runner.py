#-----------------------------------------------------------------------------#
# File:    vlm/dronet_runner.py                                               #
# Run the PULP-Dronet v3 / Tiny-PULP-Dronet v3 CNN in PyTorch on the ground   #
# station, so that its outputs can be combined with the VLM.                  #
# (When flying, the same outputs can be read from the drone over the radio:   #
#  log group DRONET_LOG, see vlm/crazyflie_link.py.)                          #
#-----------------------------------------------------------------------------#

from __future__ import annotations

import os
import sys
from typing import Optional, Tuple

import numpy as np
from PIL import Image

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

PRESETS = {
    # name: (block_type, depth_mult, bypass, weights)
    "pulp": ("ResBlock", 1.0, True, os.path.join(_ROOT, "model", "pulp-dronet-v3-resblock-1.0.pth")),
    "tiny": ("Depthwise", 0.125, False, os.path.join(_ROOT, "model", "tiny-pulp-dronet-v3-dw-pw-0.125.pth")),
}


def preprocess(image: Image.Image, size: int = 200):
    """Same pre-processing as testing.py: grayscale, CenterCrop(200), ToTensor ([0,1])."""
    import torch
    if image.mode != "L":
        image = image.convert("L")
    w, h = image.size
    if w < size or h < size:  # e.g. a webcam frame smaller than 200px: upscale first
        s = size / float(min(w, h))
        image = image.resize((int(round(w * s)), int(round(h * s))), Image.BILINEAR)
        w, h = image.size
    left, top = int(round((w - size) / 2.0)), int(round((h - size) / 2.0))
    image = image.crop((left, top, left + size, top + size))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, None]  # 1x1x200x200


def _ensure_nemo_stub(dronet_module):
    """model/dronet_v3.py uses nemo.quant.pact.PACT_IntegerAdd for the bypass sum.
    In full precision that is a plain addition with no weights: if NEMO is not
    installed on the ground station, provide an equivalent float module."""
    if hasattr(dronet_module, "nemo"):
        return
    import types
    import torch.nn as nn

    class PACT_IntegerAdd(nn.Module):
        def forward(self, *xs):
            out = xs[0]
            for x in xs[1:]:
                out = out + x
            return out

    nemo = types.SimpleNamespace(quant=types.SimpleNamespace(pact=types.SimpleNamespace(PACT_IntegerAdd=PACT_IntegerAdd)))
    dronet_module.nemo = nemo


class DronetRunner:
    def __init__(self, preset: str = "pulp", weights: Optional[str] = None, block_type: Optional[str] = None,
                 depth_mult: Optional[float] = None, bypass: Optional[bool] = None, device: str = "cpu"):
        import torch
        import model.dronet_v3 as dronet_module
        _ensure_nemo_stub(dronet_module)
        from model.dronet_v3 import dronet, ResBlock, Depthwise_Separable, Inverted_Linear_Bottleneck

        p_block, p_depth, p_bypass, p_weights = PRESETS.get(preset, PRESETS["pulp"])
        block_type = block_type or p_block
        depth_mult = depth_mult if depth_mult is not None else p_depth
        bypass = p_bypass if bypass is None else bypass
        weights = weights or p_weights
        blocks = {"ResBlock": ResBlock, "Depthwise": Depthwise_Separable, "IRLB": Inverted_Linear_Bottleneck}

        ckpt = torch.load(weights, map_location="cpu")
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        # try the requested bypass setting first, then the other one
        last_err = None
        for byp in (bypass, not bypass):
            net = dronet(depth_mult=depth_mult, block_class=blocks[block_type], bypass=byp)
            try:
                net.load_state_dict(ckpt)
                break
            except RuntimeError as e:
                last_err = e
                net = None
        if net is None:
            raise RuntimeError(f"Could not load {weights}: {last_err}")
        self.net = net.to(device).eval()
        self.device = device
        self.name = f"{block_type}-{depth_mult}"
        self._torch = torch

    def predict(self, image: Image.Image) -> Tuple[float, float]:
        """Return (steering in [-1, 1] (+ = left), probability of collision in [0, 1])."""
        torch = self._torch
        x = preprocess(image).to(self.device)
        with torch.no_grad():
            steer, coll = self.net(x)
        return float(steer.item()), float(coll.item())
