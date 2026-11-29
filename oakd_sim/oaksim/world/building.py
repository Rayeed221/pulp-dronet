"""
Multi-storey building generator for search-and-rescue missions.

Layout of every floor (MuJoCo frame: x along the building, y to the LEFT):

      y=+W/2 ┌──────────┬──────┬──────┬──────┐
             │ STAIRWELL│ room │ room │ room │      rooms are grouped into flats
      y=+c   ├─door─────┴─door─┴─door─┴─door┤
  entrance ► │            corridor            │
      y=-c   ├─door──┬─door──┬─door──┬─door─┤
             │ room  │ room  │ room  │ room │
      y=-W/2 └───────┴───────┴───────┴──────┘
            x=0                              x=L

Stairwell: U-shaped, 17-18 cm risers, half-landing at the far end, floor landing
next to the corridor door, open shaft above the flights. Every floor has the
same stairwell, so a drone can climb flight A -> half-landing -> flight B.

Disaster options: rubble piles, blocked doors, a blocked stair landing, a
collapsed ceiling slab, darkness and smoke (scenario.lighting / scenario.fog).

Ground truth for scoring is returned in `info["building"]`:
    floors, floor_height, rooms [{id, floor, name, x0,x1,y0,y1}], doors,
    stair_path [[x,y,z], ...] (flight centre-lines at 1.0 m above the steps),
    victims [{id, floor, room, pos, pose}], blocked [...]
"""

from __future__ import annotations

import math

WALL_T = 0.12
SLAB_T = 0.2
DOOR_W = 1.0
DOOR_H = 2.1
CORR_HALF = 0.85          # corridor 1.7 m wide
STAIR_X0, STAIR_X1 = 0.3, 5.3
FLIGHT_X0, FLIGHT_X1 = 1.5, 4.2     # flights run between these x
STAIR_W = 2.6                        # stairwell depth (y)

ROOM_NAMES_FLAT = ["living room", "bedroom", "kitchen", "bathroom", "bedroom"]
ROOM_NAMES_OFFICE = ["office", "meeting room", "office", "storage", "toilet"]


def _box(b, kind, x0, x1, y0, y1, z0, z1, mat=None, label=None, group=None, rgba=None, radius=0.0):
    if x1 - x0 < 1e-3 or y1 - y0 < 1e-3 or z1 - z0 < 1e-3:
        return None
    return b.add(kind, "box", ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
                 ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2), mat=mat, label=label or kind,
                 radius=radius, group=group, rgba=rgba)


def _wall_x(b, y, x0, x1, z0, h, doors=(), mat=None, label="wall", group=None, windows=()):
    """Wall along x at fixed y, with door gaps [(xc, w)] and window gaps [(xc, w)]."""
    t = WALL_T / 2
    cuts = sorted([(xc - w / 2, xc + w / 2, "door") for xc, w in doors] +
                  [(xc - w / 2, xc + w / 2, "win") for xc, w in windows])
    x = x0
    for a, c, kind in cuts:
        _box(b, "wall", x, a, y - t, y + t, z0, z0 + h, mat, label, group)
        if kind == "door":
            _box(b, "lintel", a, c, y - t, y + t, z0 + DOOR_H, z0 + h, mat, label, group)
        else:                                   # window: sill + lintel
            _box(b, "sill", a, c, y - t, y + t, z0, z0 + 0.9, mat, label, group)
            _box(b, "lintel", a, c, y - t, y + t, z0 + 2.2, z0 + h, mat, label, group)
        x = c
    _box(b, "wall", x, x1, y - t, y + t, z0, z0 + h, mat, label, group)


def _wall_y(b, x, y0, y1, z0, h, doors=(), mat=None, label="wall", group=None, windows=()):
    t = WALL_T / 2
    cuts = sorted([(yc - w / 2, yc + w / 2, "door") for yc, w in doors] +
                  [(yc - w / 2, yc + w / 2, "win") for yc, w in windows])
    y = y0
    for a, c, kind in cuts:
        _box(b, "wall", x - t, x + t, y, a, z0, z0 + h, mat, label, group)
        if kind == "door":
            _box(b, "lintel", x - t, x + t, a, c, z0 + DOOR_H, z0 + h, mat, label, group)
        else:
            _box(b, "sill", x - t, x + t, a, c, z0, z0 + 0.9, mat, label, group)
            _box(b, "lintel", x - t, x + t, a, c, z0 + 2.2, z0 + h, mat, label, group)
        y = c
    _box(b, "wall", x - t, x + t, y, y1, z0, z0 + h, mat, label, group)


def _split(rng, x0, x1, min_w=2.8, max_w=4.8):
    """Split [x0, x1] into room widths."""
    cuts = [x0]
    x = x0
    while x1 - x > max_w:
        w = rng.uniform(min_w, max_w)
        if x1 - (x + w) < min_w:
            w = (x1 - x) / 2
        x += w
        cuts.append(x)
    cuts.append(x1)
    return cuts


def _victim(b, vid, x, y, z, pose, yaw, label):
    """Humanoid made of capsules/spheres; geoms are named victim<id>_*."""
    rng = b.rng
    skin = rng.choice(["0.55 0.38 0.28 1", "0.42 0.28 0.2 1", "0.72 0.55 0.42 1"])
    cloth = f"{rng.uniform(0.1, 0.9):.2f} {rng.uniform(0.1, 0.9):.2f} {rng.uniform(0.1, 0.9):.2f} 1"
    c, s = math.cos(yaw), math.sin(yaw)

    def P(fx, fy, fz):                         # body-local -> world
        return (x + c * fx - s * fy, y + s * fx + c * fy, z + fz)

    parts = []
    if pose == "lying":                        # along local x, on the floor
        parts = [("torso", "capsule", P(0, 0, 0.13), (0.14, 0.28), (0, math.pi / 2, yaw), cloth),
                 ("head", "sphere", P(0.52, 0, 0.11), (0.1,), None, skin),
                 ("leg_l", "capsule", P(-0.6, 0.09, 0.08), (0.07, 0.36), (0, math.pi / 2, yaw), cloth),
                 ("leg_r", "capsule", P(-0.6, -0.09, 0.08), (0.07, 0.36), (0, math.pi / 2, yaw), cloth),
                 ("arm_l", "capsule", P(0.1, 0.24, 0.07), (0.05, 0.25), (0, math.pi / 2, yaw + 0.3), skin)]
    elif pose == "sitting":                    # against a wall, legs forward
        parts = [("torso", "capsule", P(0, 0, 0.42), (0.15, 0.22), None, cloth),
                 ("head", "sphere", P(0, 0, 0.85), (0.1,), None, skin),
                 ("leg_l", "capsule", P(0.35, 0.1, 0.08), (0.07, 0.3), (0, math.pi / 2, yaw), cloth),
                 ("leg_r", "capsule", P(0.35, -0.1, 0.08), (0.07, 0.3), (0, math.pi / 2, yaw), cloth)]
    else:                                      # trapped: lying, half under debris
        parts = [("torso", "capsule", P(0, 0, 0.13), (0.14, 0.28), (0, math.pi / 2, yaw), cloth),
                 ("head", "sphere", P(0.52, 0, 0.11), (0.1,), None, skin),
                 ("arm_l", "capsule", P(0.35, 0.3, 0.07), (0.05, 0.25), (0, math.pi / 2, yaw + 0.8), skin)]
        _box(b, "debris", x - 0.9, x - 0.1, y - 0.45, y + 0.45, z, z + 0.35,
             rgba="0.45 0.43 0.4 1", label="debris on victim", radius=0.5)
    for name, gtype, pos, size, euler, rgba in parts:
        b.add(f"victim{vid}_{name}_", gtype, pos, size, euler=euler, rgba=rgba,
              label=f"victim {vid}", radius=0.0)


def build_building(b) -> None:
    sc, rng = b.sc, b.rng
    nf, H = sc.floors, sc.floor_height
    L, W = sc.building_length, sc.building_width
    office = sc.building_kind == "office"
    gt = {"floors": nf, "floor_height": H, "length": L, "width": W, "kind": sc.building_kind,
          "rooms": [], "doors": [], "stair_path": [], "victims": [], "blocked": []}
    ext = b.material(base=(0.62, 0.6, 0.55), repeat=(L / 2, 2))
    inner_mats = [b.material(repeat=(2, 1)) for _ in range(4)]
    floor_mat = b.material(base=(0.5, 0.45, 0.4), kind="checker", repeat=(L / 1.5, W / 1.5))
    step_mat = b.material(base=(0.6, 0.58, 0.55), kind="checker", repeat=(1, 1))
    hw = W / 2
    stair_y0, stair_y1 = CORR_HALF, CORR_HALF + STAIR_W
    sy_a = (stair_y0 + 0.08, stair_y0 + STAIR_W / 2 - 0.06)        # flight A strip (upward, +x)
    sy_b = (stair_y0 + STAIR_W / 2 + 0.06, stair_y1 - 0.08)        # flight B strip (upward, -x)
    n_steps = max(8, int(round((H / 2) / 0.175)))
    rise = (H / 2) / n_steps
    tread = (FLIGHT_X1 - FLIGHT_X0) / n_steps

    # rooms layout shared by all floors (same structure, different furniture)
    left_cuts = _split(rng, STAIR_X1, L)                      # left side after the stairwell
    right_cuts = _split(rng, 0.0, L)
    door_side = []                                              # (x centre, side) per room

    for f in range(nf):
        z0 = f * H
        g_slab = 2                                              # hidden in top/cutaway previews
        # ---- floor slab (ground floor = plane; upper floors = slab with stair hole)
        if f > 0:
            hole_x0, hole_x1 = FLIGHT_X0, STAIR_X1
            _box(b, "slab", 0, hole_x0, -hw, hw, z0 - SLAB_T, z0, floor_mat, "floor slab", g_slab)
            _box(b, "slab", hole_x1, L, -hw, hw, z0 - SLAB_T, z0, floor_mat, "floor slab", g_slab)
            _box(b, "slab", hole_x0, hole_x1, -hw, stair_y0, z0 - SLAB_T, z0, floor_mat, "floor slab", g_slab)
            _box(b, "slab", hole_x0, hole_x1, stair_y1, hw, z0 - SLAB_T, z0, floor_mat, "floor slab", g_slab)
        # ---- exterior walls (windows every ~3 m; entrance door on ground floor at x=0)
        wins_x = [(x, 1.2) for x in [i * 3.0 + 1.5 for i in range(int(L // 3))] if 0.8 < x < L - 0.8]
        _wall_x(b, hw, 0, L, z0, H, mat=ext, label="exterior wall", windows=[w for w in wins_x if w[0] > STAIR_X1 + 0.8])
        _wall_x(b, -hw, 0, L, z0, H, mat=ext, label="exterior wall", windows=wins_x, group=2)
        _wall_y(b, L, -hw, hw, z0, H, mat=ext, label="exterior wall", windows=[(-hw / 2, 1.2)])
        _wall_y(b, 0.0, -hw, hw, z0, H, mat=ext, label="exterior wall",
                doors=[(0.0, 1.4)] if f == 0 else [], windows=[] if f == 0 else [(-hw / 2, 1.0)])
        if f == 0:
            gt["doors"].append({"floor": 0, "pos": [0.0, 0.0, 1.0], "kind": "entrance"})

        # ---- corridor walls with doors
        left_doors = [(STAIR_X0 + 0.8, DOOR_W)]                           # stairwell door
        gt["doors"].append({"floor": f, "pos": [STAIR_X0 + 0.8, CORR_HALF, z0 + 1.0], "kind": "stairwell"})
        for x0, x1 in zip(left_cuts[:-1], left_cuts[1:]):
            left_doors.append((x0 + min(1.0, (x1 - x0) / 2), DOOR_W))
        right_doors = [(x0 + min(1.0, (x1 - x0) / 2), DOOR_W) for x0, x1 in zip(right_cuts[:-1], right_cuts[1:])]
        mat_c = rng.choice(inner_mats)
        _wall_x(b, CORR_HALF, 0, L, z0, H, doors=left_doors, mat=mat_c, label="corridor wall")
        _wall_x(b, -CORR_HALF, 0, L, z0, H, doors=right_doors, mat=mat_c, label="corridor wall")
        # stairwell end wall
        _wall_y(b, STAIR_X1, CORR_HALF, hw, z0, H, mat=mat_c, label="stairwell wall")
        # room partitions
        for side, cuts in ((1, left_cuts), (-1, right_cuts)):
            for x in cuts[1:-1]:
                ya, yb = (CORR_HALF, hw) if side > 0 else (-hw, -CORR_HALF)
                inner = [((ya + yb) / 2, 0.9)] if rng.random() < 0.4 else []     # connecting door
                _wall_y(b, x, ya, yb, z0, H, doors=inner, mat=rng.choice(inner_mats), label="room wall")
        # ---- rooms metadata + furniture
        names = ROOM_NAMES_OFFICE if office else ROOM_NAMES_FLAT
        for side, cuts in ((1, left_cuts), (-1, right_cuts)):
            for k, (x0, x1) in enumerate(zip(cuts[:-1], cuts[1:])):
                y0, y1 = (CORR_HALF, hw) if side > 0 else (-hw, -CORR_HALF)
                rid = f"F{f}_{'L' if side > 0 else 'R'}{k}"
                name = names[(k + (side < 0)) % len(names)]
                gt["rooms"].append({"id": rid, "floor": f, "name": name, "x0": round(x0, 2),
                                    "x1": round(x1, 2), "y0": round(y0, 2), "y1": round(y1, 2)})
                _furnish(b, name, x0, x1, y0, y1, z0, side)
        gt["rooms"].append({"id": f"F{f}_C", "floor": f, "name": "corridor", "x0": 0, "x1": L,
                            "y0": -CORR_HALF, "y1": CORR_HALF})
        gt["rooms"].append({"id": f"F{f}_S", "floor": f, "name": "stairwell", "x0": STAIR_X0,
                            "x1": STAIR_X1, "y0": stair_y0, "y1": stair_y1})

        # ---- stairs from this floor to the next
        if f < nf - 1:
            for i in range(n_steps):                         # flight A (+x)
                xa = FLIGHT_X0 + i * tread
                top = z0 + (i + 1) * rise
                _box(b, "step", xa, xa + tread, sy_a[0], sy_a[1], top - rise - 0.12, top, step_mat, "stair step")
            # half landing
            _box(b, "landing", FLIGHT_X1, STAIR_X1 - 0.06, stair_y0 + 0.06, stair_y1 - 0.06,
                 z0 + H / 2 - 0.2, z0 + H / 2, step_mat, "half landing")
            for i in range(n_steps):                         # flight B (-x)
                xb = FLIGHT_X1 - (i + 1) * tread
                top = z0 + H / 2 + (i + 1) * rise
                _box(b, "step", xb, xb + tread, sy_b[0], sy_b[1], top - rise - 0.12, top, step_mat, "stair step")
            # stringer wall between the flights
            _box(b, "stair_wall", FLIGHT_X0, FLIGHT_X1, stair_y0 + STAIR_W / 2 - 0.05,
                 stair_y0 + STAIR_W / 2 + 0.05, z0, z0 + H * 0.5, step_mat, "stair stringer")
            # flight centre-lines 1.0 m above the steps (drone path)
            ya, yb = sum(sy_a) / 2, sum(sy_b) / 2
            gt["stair_path"] += [[round(STAIR_X0 + 0.5, 2), round(ya, 2), round(z0 + 1.0, 2)],
                                 [FLIGHT_X0, round(ya, 2), round(z0 + 1.0, 2)],
                                 [FLIGHT_X1, round(ya, 2), round(z0 + H / 2 + 1.0, 2)],
                                 [round((FLIGHT_X1 + STAIR_X1) / 2, 2), round((ya + yb) / 2, 2), round(z0 + H / 2 + 1.0, 2)],
                                 [FLIGHT_X1, round(yb, 2), round(z0 + H / 2 + 1.0, 2)],
                                 [FLIGHT_X0, round(yb, 2), round(z0 + H + 1.0, 2)],
                                 [round(STAIR_X0 + 0.5, 2), round(ya, 2), round(z0 + H + 1.0, 2)]]
        # interior light per floor (dim) - MuJoCo has a light budget, keep it small
        b.extra_lights.append((L / 2, 0.0, z0 + H - 0.3))

    # ---- roof
    _box(b, "roof", 0, L, -hw, hw, nf * H - SLAB_T, nf * H + 0.1, ext, "roof", 2)

    # ---- damage
    dmg = sc.damage
    rooms = [r for r in gt["rooms"] if r["name"] not in ("corridor", "stairwell")]
    for _ in range(int(round(dmg * len(rooms) * 0.6))):           # rubble piles
        r = rng.choice(rooms)
        x = rng.uniform(r["x0"] + 0.6, r["x1"] - 0.6)
        y = rng.uniform(r["y0"] + 0.6, r["y1"] - 0.6)
        z0 = r["floor"] * H
        for _k in range(rng.randint(3, 7)):
            s = rng.uniform(0.15, 0.4)
            b.add("rubble", "box", (x + rng.uniform(-0.5, 0.5), y + rng.uniform(-0.5, 0.5), z0 + s),
                  (s, s * rng.uniform(0.5, 1.5), s), euler=(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5),
                                                          rng.uniform(0, 3)),
                  rgba="0.5 0.48 0.45 1", label="rubble")
    if dmg > 0.3:                                                   # blocked doors
        for _ in range(int(dmg * 4)):
            r = rng.choice(rooms)
            xd = r["x0"] + min(1.0, (r["x1"] - r["x0"]) / 2)
            yd = CORR_HALF if r["y0"] > 0 else -CORR_HALF
            z0 = r["floor"] * H
            _box(b, "blocker", xd - 0.6, xd + 0.6, yd - 0.25, yd + 0.25, z0, z0 + 1.6,
                 rgba="0.4 0.32 0.25 1", label="collapsed debris in doorway", radius=0.6)
            gt["blocked"].append({"room": r["id"], "kind": "door"})
    if dmg > 0.6 and nf > 1:                                       # collapsed ceiling slab (tilted)
        r = rng.choice([r for r in rooms if r["floor"] < nf - 1] or rooms)
        z0 = r["floor"] * H
        cx, cy = (r["x0"] + r["x1"]) / 2, (r["y0"] + r["y1"]) / 2
        b.add("collapsed_slab", "box", (cx, cy, z0 + H * 0.45), ((r["x1"] - r["x0"]) / 2 - 0.2, 1.0, 0.1),
              euler=(0.6, 0, 0), rgba="0.55 0.53 0.5 1", label="collapsed ceiling", radius=1.0)
        gt["blocked"].append({"room": r["id"], "kind": "collapsed ceiling"})

    # ---- victims
    cand = [r for r in rooms if r["x1"] - r["x0"] > 1.6]
    for vid in range(sc.victims):
        r = rng.choice(cand)
        pose = rng.choices(["lying", "sitting", "trapped"], [0.5, 0.3, 0.2 + dmg * 0.3])[0]
        z0 = r["floor"] * H
        x = rng.uniform(r["x0"] + 0.9, r["x1"] - 0.9)
        y = rng.uniform(r["y0"] + 0.7, r["y1"] - 0.7)
        yaw = rng.uniform(0, 2 * math.pi)
        _victim(b, vid, x, y, z0, pose, yaw, r["name"])
        gt["victims"].append({"id": vid, "floor": r["floor"], "room": r["id"], "room_name": r["name"],
                              "pos": [round(x, 2), round(y, 2), round(z0 + 0.2, 2)], "pose": pose})
    b.building = gt


def _furnish(b, name, x0, x1, y0, y1, z0, side):
    rng = b.rng
    wall_y = y1 - 0.4 if side > 0 else y0 + 0.4          # far wall
    def item(kind, w, d, h, label, at_wall=True):
        if x1 - x0 < w + 0.6:
            return
        x = rng.uniform(x0 + w / 2 + 0.2, x1 - w / 2 - 0.2)
        y = (wall_y - math.copysign(d / 2 - 0.3, side)) if at_wall else rng.uniform(y0 + d / 2 + 0.6,
                                                                                    y1 - d / 2 - 0.6)
        _box(b, kind, x - w / 2, x + w / 2, y - d / 2, y + d / 2, z0, z0 + h, label=label, radius=max(w, d) / 2)
    if name == "bedroom":
        item("bed", 1.6, 2.0, 0.55, "bed")
        item("wardrobe", 1.2, 0.6, 2.0, "wardrobe")
    elif name == "living room":
        item("sofa", 2.0, 0.9, 0.85, "sofa")
        item("table", 1.0, 0.6, 0.45, "coffee table", at_wall=False)
    elif name == "kitchen":
        item("counter", 2.4, 0.6, 0.9, "kitchen counter")
        item("fridge", 0.7, 0.7, 1.8, "fridge")
    elif name == "bathroom":
        item("tub", 1.6, 0.75, 0.6, "bathtub")
    elif name in ("office", "meeting room"):
        item("desk", 1.6, 0.8, 0.75, "desk", at_wall=False)
        item("cabinet", 1.0, 0.5, 1.4, "filing cabinet")
    else:
        item("shelf", 1.5, 0.5, 2.0, "shelf")
