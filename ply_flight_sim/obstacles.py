"""
Obstacle models that can be inserted into the drone's view.

Every model is a point cloud centred on the origin (z-up, metres) that is later
translated to where it is inserted.  Built-in primitives are generated
procedurally; ``custom`` loads any .ply file (rescaled to a requested height).
"""

from __future__ import annotations

import numpy as np

from ply_io import load_ply

SPACING = 0.03  # surface sampling step of obstacle points [m]


def _grid(a, b, step):
    n = max(2, int(np.ceil((b - a) / step)) + 1)
    return np.linspace(a, b, n)


def _box_surface(sx, sy, sz, step, color):
    xs, ys, zs = _grid(-sx / 2, sx / 2, step), _grid(-sy / 2, sy / 2, step), _grid(-sz / 2, sz / 2, step)
    faces = []
    for x in (-sx / 2, sx / 2):
        Y, Z = np.meshgrid(ys, zs)
        faces.append(np.stack([np.full(Y.size, x), Y.ravel(), Z.ravel()], 1))
    for y in (-sy / 2, sy / 2):
        X, Z = np.meshgrid(xs, zs)
        faces.append(np.stack([X.ravel(), np.full(X.size, y), Z.ravel()], 1))
    for z in (-sz / 2, sz / 2):
        X, Y = np.meshgrid(xs, ys)
        faces.append(np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1))
    p = np.concatenate(faces)
    return p, np.tile(np.array(color, np.uint8), (len(p), 1))


def _cylinder(radius, height, step, color):
    zs = _grid(-height / 2, height / 2, step)
    n = max(8, int(2 * np.pi * radius / step))
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    Z, A = np.meshgrid(zs, ang)
    p = np.stack([radius * np.cos(A).ravel(), radius * np.sin(A).ravel(), Z.ravel()], 1)
    return p, np.tile(np.array(color, np.uint8), (len(p), 1))


def _sphere(radius, step, color):
    n = max(200, int(4 * np.pi * radius ** 2 / step ** 2))
    i = np.arange(n) + 0.5
    phi, theta = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    p = radius * np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)
    return p, np.tile(np.array(color, np.uint8), (len(p), 1))


def make_obstacle(kind: str, size: float = 1.0, ply_path: str | None = None,
                  step: float = SPACING):
    """
    kind: box | wall | pole | sphere | person | custom
    size: characteristic size in metres (box edge, sphere diameter, pole/person/
          wall height, or - for ``custom`` - the model's largest extent).
    Returns (points[N,3] float32, colors[N,3] uint8) centred at the origin.
    """
    red, orange, blue, green = (220, 40, 40), (255, 140, 0), (40, 90, 220), (60, 190, 90)
    if kind == "box":
        p, c = _box_surface(size, size, size, step, orange)
    elif kind == "wall":      # 1.5*size wide, `size` tall, 15 cm thick
        p, c = _box_surface(size * 1.5, 0.15, size, step, red)
    elif kind == "pole":      # `size` tall, 20 cm diameter
        p, c = _cylinder(0.10, size, step, red)
    elif kind == "sphere":
        p, c = _sphere(size / 2, step, blue)
    elif kind == "person":
        body, bc = _cylinder(0.22, size * 0.75, step, green)
        body[:, 2] -= size * 0.125
        head, hc = _sphere(size * 0.11, step, (240, 200, 160))
        head[:, 2] += size * 0.5 - size * 0.11
        p, c = np.concatenate([body, head]), np.concatenate([bc, hc])
    elif kind == "custom":
        if not ply_path:
            raise ValueError("custom obstacle needs a .ply path")
        p, c = load_ply(ply_path, mesh_spacing=step)
        p = p.astype(np.float64)
        ext = (p.max(0) - p.min(0)).max()
        p = (p - (p.max(0) + p.min(0)) / 2) * (size / max(ext, 1e-9))
        if c is None:
            c = np.tile(np.array(red, np.uint8), (len(p), 1))
        # voxel-thin so the density matches the built-in primitives
        key = np.floor(p / step).astype(np.int64)
        _, idx = np.unique(key, axis=0, return_index=True)
        p, c = p[idx], c[idx]
    else:
        raise ValueError(f"unknown obstacle kind: {kind}")
    return p.astype(np.float32), c


KINDS = ["box", "wall", "pole", "sphere", "person", "custom"]

DEFAULT_SIZE = {"box": 1.0, "wall": 2.0, "pole": 2.5, "sphere": 1.0, "person": 1.75, "custom": 1.0}
