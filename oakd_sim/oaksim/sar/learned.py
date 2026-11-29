"""
Learned search policy: a small MLP that scores each frontier candidate from the shared
scale-free features (see fastenv.candidate_features). Inference is plain numpy, so the
simulator / companion computer needs no PyTorch. Trained by training/train_sar_policy.py.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .explorer import SearchPolicy
from .fastenv import candidate_features


class MLPScorer:
    def __init__(self, path):
        w = np.load(path)
        self.layers = [(w[f"W{i}"], w[f"b{i}"]) for i in range(len([k for k in w.files if k.startswith("W")]))]

    def __call__(self, feats: np.ndarray) -> np.ndarray:
        x = feats.astype(np.float32)
        for i, (W, b) in enumerate(self.layers):
            x = x @ W + b
            if i < len(self.layers) - 1:
                x = np.tanh(x)
        return x[:, 0]


class LearnedSAR(SearchPolicy):
    name = "learned"

    def __init__(self, path, floor_height: float = 3.0, home=None, mission_s: float = 480.0):
        self.scorer = MLPScorer(path)
        self.H, self.home, self.mission_s = floor_height, home, mission_s
        self.path = str(path)

    def choose(self, frontiers, ctx):
        if not frontiers:
            return None
        area = ctx.get("search_area")
        outside = []
        for f in frontiers:
            if area is None:
                outside.append(0.0)
            else:
                x, y = f.centroid[0], f.centroid[1]
                outside.append(0.0 if (area[0] - 0.3 <= x <= area[2] + 0.3 and
                                       area[1] - 0.3 <= y <= area[3] + 0.3) else 1.0)
        home = self.home if self.home is not None else np.zeros(3)
        home_d = [float(np.linalg.norm(f.goal - home)) for f in frontiers]
        t_left = max(0.0, 1.0 - ctx.get("t", 0.0) / self.mission_s)
        feats = candidate_features([f.size for f in frontiers], [f.cost for f in frontiers],
                                   [f.up for f in frontiers], outside, home_d, t_left,
                                   ctx.get("floor_frac", 0.5), self.H)
        s = self.scorer(feats)
        return frontiers[int(np.argmax(s))]
