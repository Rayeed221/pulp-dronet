"""
Generate a demo scene (warehouse hall with pillars, shelves and a partition) so
the simulator can be tried without your own scan:

    python make_demo_ply.py demo_hall.ply
    python fly_ply.py demo_hall.ply --start -12 0 1.5 --goal 12 0 1.5

Units are metres, Z-up.
"""

import sys

import numpy as np

from ply_io import save_ply


def plane(x0, x1, y0, y1, z0, z1, step, color, noise=0.004, rng=None):
    n = lambda a, b: np.linspace(a, b, max(2, int((b - a) / step) + 1))
    g = np.meshgrid(n(x0, x1), n(y0, y1), n(z0, z1), indexing="ij")
    p = np.stack([a.ravel() for a in g], 1)
    p += rng.normal(0, noise, p.shape)
    shade = rng.uniform(0.85, 1.0, (len(p), 1))
    return p, np.clip(np.array(color) * shade, 0, 255).astype(np.uint8)


def box(cx, cy, w, d, h, step, color, rng):
    parts = [plane(cx - w / 2, cx + w / 2, cy - d / 2, cy - d / 2, 0, h, step, color, rng=rng),
             plane(cx - w / 2, cx + w / 2, cy + d / 2, cy + d / 2, 0, h, step, color, rng=rng),
             plane(cx - w / 2, cx - w / 2, cy - d / 2, cy + d / 2, 0, h, step, color, rng=rng),
             plane(cx + w / 2, cx + w / 2, cy - d / 2, cy + d / 2, 0, h, step, color, rng=rng),
             plane(cx - w / 2, cx + w / 2, cy - d / 2, cy + d / 2, h, h, step, color, rng=rng)]
    return parts


def main(out="demo_hall.ply", step=0.05):
    rng = np.random.default_rng(1)
    L, W, H = 30.0, 16.0, 4.5
    parts = [
        plane(-L / 2, L / 2, -W / 2, W / 2, 0, 0, step, (120, 120, 125), rng=rng),      # floor
        plane(-L / 2, L / 2, -W / 2, W / 2, H, H, step * 1.5, (200, 200, 205), rng=rng),  # ceiling
        plane(-L / 2, L / 2, -W / 2, -W / 2, 0, H, step, (180, 160, 130), rng=rng),     # walls
        plane(-L / 2, L / 2, W / 2, W / 2, 0, H, step, (180, 160, 130), rng=rng),
        plane(-L / 2, -L / 2, -W / 2, W / 2, 0, H, step, (150, 170, 190), rng=rng),
        plane(L / 2, L / 2, -W / 2, W / 2, 0, H, step, (150, 170, 190), rng=rng),
    ]
    for x in (-6, 0, 6):                                  # pillars
        for y in (-4, 4):
            parts += box(x, y, 0.6, 0.6, H, step, (90, 110, 200), rng)
    parts += box(-9, 0, 1.0, 6.0, 2.2, step, (200, 120, 60), rng)    # shelf row
    parts += box(8, 1.5, 4.0, 0.3, 3.0, step, (110, 190, 110), rng)  # partition panel
    pts = np.concatenate([p for p, _ in parts]).astype(np.float32)
    cols = np.concatenate([c for _, c in parts])
    save_ply(out, pts, cols)
    print(f"wrote {out}: {len(pts):,} points, hall {L}x{W}x{H} m")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "demo_hall.ply")
