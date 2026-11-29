"""
Procedural world factory: Scenario (YAML/dict) -> MJCF world with the drone.

Templates:  empty | room | corridor | forest | warehouse | dhaka_alley
Every template honours `seed`, `size`, `obstacles.count`, randomised
textures/lighting, a clear spawn zone, extra `objects`, and imported `meshes`
(e.g. an OBJ from your DJI photogrammetry pipeline).

    scenario = Scenario.load("worlds/room.yaml")
    xml, info = build_world(scenario)
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from ..drone.model import DroneSpec, drone_mjcf
from ..oak.spec import OakSpec

TEMPLATES = ("empty", "room", "corridor", "forest", "warehouse", "dhaka_alley", "building")


@dataclass
class Scenario:
    name: str = "unnamed"
    template: str = "room"
    seed: int = 0
    size: tuple = (10.0, 10.0)          # x (north) by y extent, metres
    height: float = 3.0
    obstacle_count: int = 6
    textures: bool = True                # random textures (needed for realistic stereo)
    lighting: str = "random"             # random | bright | dim | dark
    fog: bool = False
    spawn: tuple = (0.0, 0.0, 0.0)       # x, y, yaw_deg  (MuJoCo frame, y = left)
    clear_radius: float = 1.3            # no obstacles this close to spawn
    goal: Optional[tuple] = None         # x, y, z  (optional, for eval)
    objects: list = field(default_factory=list)   # extra primitives, see README
    meshes: list = field(default_factory=list)    # [{file, pos, euler, scale, texture}]
    corridor_width: float = 2.4
    corridor_length: float = 24.0
    # --- template "building" (multi-storey search & rescue) ---
    floors: int = 3
    floor_height: float = 3.0
    building_length: float = 20.0
    building_width: float = 10.0
    building_kind: str = "apartment"      # apartment | office
    victims: int = 3
    damage: float = 0.3                   # 0 intact .. 1 heavily damaged

    # -- io ---------------------------------------------------------------------
    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        d = dict(d or {})
        obs = d.pop("obstacles", None)
        if isinstance(obs, dict) and "count" in obs:
            d["obstacle_count"] = obs["count"]
        elif isinstance(obs, int):
            d["obstacle_count"] = obs
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown scenario keys: {sorted(unknown)}")
        s = cls(**d)
        s.validate()
        return s

    @classmethod
    def load(cls, path) -> "Scenario":
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f))

    def save(self, path) -> None:
        import yaml
        d = asdict(self)
        for k in ("size", "spawn", "goal"):
            if d[k] is not None:
                d[k] = list(d[k])
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(d, f, sort_keys=False, allow_unicode=True)

    def validate(self) -> None:
        if self.template not in TEMPLATES:
            raise ValueError(f"template must be one of {TEMPLATES}")
        sx, sy = self.size
        if not (2 <= sx <= 200 and 2 <= sy <= 200):
            raise ValueError("size must be between 2 and 200 m")
        if not (1.5 <= self.height <= 30):
            raise ValueError("height must be 1.5-30 m")
        if not (0 <= self.obstacle_count <= 400):
            raise ValueError("obstacle_count must be 0-400")
        if self.lighting not in ("random", "bright", "dim", "dark"):
            raise ValueError("lighting must be random|bright|dim|dark")
        if self.template == "building":
            if not (1 <= self.floors <= 8):
                raise ValueError("floors must be 1-8")
            if not (2.6 <= self.floor_height <= 4.5):
                raise ValueError("floor_height must be 2.6-4.5 m")
            if not (10 <= self.building_length <= 60 and 7 <= self.building_width <= 20):
                raise ValueError("building_length 10-60 m, building_width 7-20 m")
            if self.building_kind not in ("apartment", "office"):
                raise ValueError("building_kind must be apartment|office")
            if not (0 <= self.victims <= 20 and 0.0 <= self.damage <= 1.0):
                raise ValueError("victims 0-20, damage 0-1")
            if tuple(self.spawn) == (0.0, 0.0, 0.0):
                self.spawn = (-2.5, 0.0, 0.0)       # outside the entrance, facing in
        self.size = (float(sx), float(sy))
        self.spawn = tuple(float(v) for v in self.spawn)
        if len(self.spawn) != 3:
            raise ValueError("spawn = [x, y, yaw_deg]")


# ---------------------------------------------------------------------------
class _Builder:
    def __init__(self, sc: Scenario):
        self.sc = sc
        self.rng = random.Random(sc.seed)
        self.assets: list[str] = []
        self.geoms: list[str] = []
        self.objects: list[dict] = []    # metadata: name, kind, pos, radius (for eval / describe)
        self._mat = 0
        self._n = 0
        self.building = None
        self.extra_lights: list[tuple] = []

    # -- materials --------------------------------------------------------------
    def material(self, base=None, kind=None, repeat=(2, 2)) -> str:
        r = self.rng
        base = base or (r.uniform(0.2, 0.9), r.uniform(0.2, 0.9), r.uniform(0.2, 0.9))
        name = f"mat{self._mat}"
        self._mat += 1
        if self.sc.textures:
            kind = kind or r.choice(["checker", "gradient", "flat_noise", "checker"])
            c2 = tuple(max(0.0, min(1.0, c * r.uniform(0.35, 0.8))) for c in base)
            rgb1 = " ".join(f"{c:.3f}" for c in base)
            rgb2 = " ".join(f"{c:.3f}" for c in c2)
            if kind == "flat_noise":
                tex = (f'<texture name="tex{name}" type="2d" builtin="flat" width="256" height="256" '
                       f'rgb1="{rgb1}" rgb2="{rgb2}" mark="random" random="{r.uniform(0.05, 0.3):.2f}" '
                       f'markrgb="{rgb2}"/>')
            else:
                tex = (f'<texture name="tex{name}" type="2d" builtin="{kind}" width="256" height="256" '
                       f'rgb1="{rgb1}" rgb2="{rgb2}"/>')
            self.assets.append(tex)
            self.assets.append(f'<material name="{name}" texture="tex{name}" '
                               f'texrepeat="{repeat[0]} {repeat[1]}" texuniform="true" '
                               f'specular="{r.uniform(0, 0.3):.2f}"/>')
        else:
            self.assets.append(f'<material name="{name}" rgba="{base[0]:.3f} {base[1]:.3f} {base[2]:.3f} 1"/>')
        return name

    # -- primitives ------------------------------------------------------------
    def add(self, kind: str, gtype: str, pos, size, mat=None, euler=None, label=None,
            radius=None, rgba=None, group=None):
        self._n += 1
        name = f"{kind}{self._n}"
        attrs = (f'name="{name}" type="{gtype}" pos="{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}" '
                 f'size="{" ".join(f"{s:.3f}" for s in size)}"')
        if euler:
            attrs += f' euler="{euler[0]:.3f} {euler[1]:.3f} {euler[2]:.3f}"'
        if group is not None:          # group 2 = overhead (hidden in top-view previews)
            attrs += f' group="{group}"'
        if rgba:
            attrs += f' rgba="{rgba}"'
        else:
            attrs += f' material="{mat or self.material()}"'
        self.geoms.append(f"<geom {attrs}/>")
        if radius is None:                       # horizontal footprint radius
            if gtype == "box":
                radius = math.hypot(size[0], size[1])
            elif gtype == "ellipsoid":
                radius = max(size[0], size[1])
            else:                                # sphere / cylinder / capsule
                radius = size[0]
        self.objects.append({"name": name, "kind": label or kind,
                             "pos": [round(pos[0], 3), round(pos[1], 3), round(pos[2], 3)],
                             "radius": round(radius, 3)})
        return name

    def wall(self, x0, y0, x1, y1, h, t=0.1, mat=None, label="wall"):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        L = math.hypot(x1 - x0, y1 - y0) / 2
        yaw = math.atan2(y1 - y0, x1 - x0)
        self.add("wall", "box", (cx, cy, h / 2), (L, t / 2, h / 2), mat=mat,
                 euler=(0, 0, yaw), label=label, radius=0)

    def free_spot(self, xlim, ylim, r, tries=200):
        sx, sy, _ = self.sc.spawn
        for _ in range(tries):
            x = self.rng.uniform(*xlim)
            y = self.rng.uniform(*ylim)
            if math.hypot(x - sx, y - sy) < self.sc.clear_radius + r:
                continue
            if all(math.hypot(x - o["pos"][0], y - o["pos"][1]) > r + o["radius"] + 0.5
                   for o in self.objects if o["radius"] > 0):
                return x, y
        return None


# ---------------------------------------------------------------------------
# templates
# ---------------------------------------------------------------------------
def _room(b: _Builder):
    sx, sy = b.sc.size
    h = b.sc.height
    hx, hy = sx / 2, sy / 2
    wm = b.material(repeat=(4, 2))
    for w in ((-hx, -hy, hx, -hy), (hx, -hy, hx, hy), (hx, hy, -hx, hy), (-hx, hy, -hx, -hy)):
        b.wall(*w, h, mat=wm if b.rng.random() < 0.6 else None)
    b.add("ceiling", "box", (0, 0, h + 0.05), (hx, hy, 0.05), label="ceiling", radius=0, group=2)
    kinds = ["pillar", "box", "shelf", "chair", "plant"]
    for _ in range(b.sc.obstacle_count):
        k = b.rng.choice(kinds)
        r = {"pillar": 0.35, "box": 0.5, "shelf": 0.8, "chair": 0.35, "plant": 0.3}[k]
        spot = b.free_spot((-hx + r + 0.3, hx - r - 0.3), (-hy + r + 0.3, hy - r - 0.3), r)
        if not spot:
            continue
        x, y = spot
        if k == "pillar":
            b.add("pillar", "cylinder", (x, y, h / 2), (r, h / 2), label="pillar")
        elif k == "box":
            s = b.rng.uniform(0.25, 0.5)
            hz = b.rng.uniform(0.3, 1.2)
            b.add("box", "box", (x, y, hz), (s, s, hz), euler=(0, 0, b.rng.uniform(0, 3.14)),
                  label="stack of boxes")
        elif k == "shelf":
            b.add("shelf", "box", (x, y, 1.0), (0.8, 0.2, 1.0), euler=(0, 0, b.rng.uniform(0, 3.14)),
                  label="shelf")
        elif k == "chair":
            b.add("chair", "box", (x, y, 0.45), (0.25, 0.25, 0.45), label="chair")
        else:
            b.add("plant", "cylinder", (x, y, 0.4), (0.2, 0.4), label="plant pot")
            b.add("plant", "sphere", (x, y, 1.0), (0.35,), rgba="0.1 0.5 0.15 1", label="plant")


def _corridor(b: _Builder):
    L, W, h = b.sc.corridor_length, b.sc.corridor_width, b.sc.height
    sx = b.sc.spawn[0]
    x0, x1 = sx - 1.5, sx - 1.5 + L
    wm = b.material(repeat=(8, 2))
    b.wall(x0, W / 2, x1, W / 2, h, mat=wm)
    b.wall(x0, -W / 2, x1, -W / 2, h, mat=wm)
    b.wall(x0, -W / 2, x0, W / 2, h)
    b.wall(x1, -W / 2, x1, W / 2, h, label="end wall")
    b.add("ceiling", "box", ((x0 + x1) / 2, 0, h + 0.05), (L / 2, W / 2, 0.05), label="ceiling", radius=0, group=2)
    for _ in range(b.sc.obstacle_count):
        r = 0.3
        spot = b.free_spot((x0 + 2, x1 - 1), (-W / 2 + r + 0.1, W / 2 - r - 0.1), r)
        if not spot:
            continue
        x, y = spot
        k = b.rng.choice(["box", "pillar", "door_frame", "hanging_light"])
        if k == "box":
            hz = b.rng.uniform(0.3, 1.0)
            b.add("box", "box", (x, y, hz), (0.3, 0.3, hz), label="box")
        elif k == "pillar":
            b.add("pillar", "cylinder", (x, y, h / 2), (0.25, h / 2), label="pillar")
        elif k == "door_frame":                 # narrowing: two jambs + header
            gap = b.rng.uniform(0.9, 1.4)
            jw = (W - gap) / 2
            b.add("jamb", "box", (x, W / 2 - jw / 2, h / 2), (0.1, jw / 2, h / 2), label="door frame",
                  radius=0)
            b.add("jamb", "box", (x, -W / 2 + jw / 2, h / 2), (0.1, jw / 2, h / 2), label="door frame",
                  radius=0)
            b.add("header", "box", (x, 0, h - 0.25), (0.1, W / 2, 0.25), label="door header", radius=0)
            b.objects[-1]["radius"] = 0.0
        else:
            b.add("lamp", "box", (x, y, h - 0.6), (0.3, 0.3, 0.05), label="hanging light")


def _forest(b: _Builder):
    sx, sy = b.sc.size
    hx, hy = sx / 2, sy / 2
    bark = b.material(base=(0.35, 0.25, 0.15), kind="gradient")
    n = b.sc.obstacle_count if b.sc.obstacle_count else int(sx * sy / 8)
    for _ in range(n):
        r = b.rng.uniform(0.12, 0.35)
        spot = b.free_spot((-hx, hx), (-hy, hy), r)
        if not spot:
            continue
        x, y = spot
        th = b.rng.uniform(4, 9)
        b.add("trunk", "cylinder", (x, y, th / 2), (r, th / 2), mat=bark, label="tree")
        g = b.rng.uniform(0.25, 0.55)
        b.add("canopy", "ellipsoid", (x, y, th + 0.5), (b.rng.uniform(1.2, 2.2),) * 2 + (1.5,),
              rgba=f"0.1 {g:.2f} 0.1 1", label="tree canopy", radius=0, group=2)
    for _ in range(int(n / 3)):                  # bushes and rocks at flight height
        spot = b.free_spot((-hx, hx), (-hy, hy), 0.5)
        if spot:
            b.add("bush", "ellipsoid", (spot[0], spot[1], 0.4), (0.6, 0.5, 0.5),
                  rgba="0.15 0.4 0.1 1", label="bush")


def _warehouse(b: _Builder):
    sx, sy = b.sc.size
    h = max(b.sc.height, 5.0)
    hx, hy = sx / 2, sy / 2
    wm = b.material(base=(0.6, 0.6, 0.62), repeat=(10, 3))
    for w in ((-hx, -hy, hx, -hy), (hx, -hy, hx, hy), (hx, hy, -hx, hy), (-hx, hy, -hx, -hy)):
        b.wall(*w, h, mat=wm)
    rack = b.material(base=(0.9, 0.45, 0.1), kind="checker")
    aisle = b.rng.uniform(2.0, 3.0)
    y = -hy + 1.5
    row = 0
    while y < hy - 1.5:
        if abs(y - b.sc.spawn[1]) > 1.5:
            gaps = b.rng.randint(1, 2)
            seg_x = -hx + 1.5
            while seg_x < hx - 2:
                seg_len = b.rng.uniform(3, 7)
                x1 = min(seg_x + seg_len, hx - 1.5)
                b.add("rack", "box", ((seg_x + x1) / 2, y, 1.6), ((x1 - seg_x) / 2, 0.5, 1.6),
                      mat=rack, label="pallet rack", radius=0)
                for _ in range(b.rng.randint(1, 4)):
                    bx = b.rng.uniform(seg_x + 0.4, x1 - 0.4)
                    b.add("crate", "box", (bx, y, 3.4), (0.35, 0.35, 0.2), label="crate on rack", radius=0)
                seg_x = x1 + b.rng.uniform(1.5, 2.5) * (gaps > 0)
            row += 1
        y += aisle + 1.0
    for _ in range(b.sc.obstacle_count):          # forklifts / pallets in aisles
        spot = b.free_spot((-hx + 1, hx - 1), (-hy + 1, hy - 1), 0.6)
        if spot:
            b.add("pallet", "box", (spot[0], spot[1], 0.4), (0.6, 0.5, 0.4), label="pallet stack")


def _dhaka_alley(b: _Builder):
    L = b.sc.corridor_length
    W = max(3.0, b.sc.corridor_width)
    sx = b.sc.spawn[0]
    x = sx - 2.0
    side_mats = [b.material(repeat=(3, 6)) for _ in range(4)]
    while x < sx - 2 + L:                         # buildings both sides
        bw = b.rng.uniform(3, 7)
        for side in (1, -1):
            bh = b.rng.uniform(6, 15)
            b.add("building", "box", (x + bw / 2, side * (W / 2 + 2.5), bh / 2), (bw / 2, 2.5, bh / 2),
                  mat=b.rng.choice(side_mats), label="building", radius=0, group=2)
            if b.rng.random() < 0.5:              # shop awning / balcony sticking out
                z = b.rng.uniform(2.5, 4)
                b.add("awning", "box", (x + bw / 2, side * (W / 2 - 0.35), z), (bw / 2 - 0.3, 0.35, 0.05),
                      label="shop awning", radius=0)
            if b.rng.random() < 0.4:              # rooftop water tank
                b.add("tank", "cylinder", (x + bw / 2, side * (W / 2 + 1.5), bh + 0.7), (0.6, 0.7),
                      rgba="0.1 0.1 0.12 1", label="water tank", radius=0)
        x += bw + b.rng.uniform(0, 0.3)
    xp = sx + 1.0
    while xp < sx + L - 3:                        # electric poles + sagging wires
        side = b.rng.choice((1, -1))
        py = side * (W / 2 - 0.2)
        b.add("pole", "cylinder", (xp, py, 4.0), (0.1, 4.0), rgba="0.5 0.5 0.5 1", label="electric pole",
              radius=0.1)
        for k in range(b.rng.randint(2, 5)):      # wires crossing the street
            z = b.rng.uniform(2.4, 5.0)
            sag = b.rng.uniform(0.1, 0.5)
            b.geoms.append(f'<geom name="wire{b._n}_{k}" type="capsule" fromto="{xp:.2f} {py:.2f} {z:.2f} '
                           f'{xp + b.rng.uniform(-1, 1):.2f} {-py:.2f} {z - sag:.2f}" size="0.01" '
                           f'rgba="0.05 0.05 0.05 1"/>')
            b.objects.append({"name": f"wire{b._n}_{k}", "kind": "power line",
                              "pos": [xp, 0.0, z], "radius": 0.0})
        xp += b.rng.uniform(5, 9)
    for _ in range(b.sc.obstacle_count):          # rickshaws, stalls, people-sized blocks
        spot = b.free_spot((sx + 2, sx + L - 3), (-W / 2 + 0.5, W / 2 - 0.5), 0.5)
        if not spot:
            continue
        k = b.rng.choice(["rickshaw", "stall", "person", "kite"])
        if k == "rickshaw":
            b.add("rickshaw", "box", (spot[0], spot[1], 0.9), (0.9, 0.5, 0.9),
                  rgba="0.85 0.2 0.25 1", label="rickshaw")
        elif k == "stall":
            b.add("stall", "box", (spot[0], spot[1], 0.6), (0.6, 0.6, 0.6), label="tea stall")
        elif k == "person":
            b.add("person", "capsule", (spot[0], spot[1], 0.9), (0.2, 0.65), label="person")
        else:
            b.add("kite", "box", (spot[0], spot[1], b.rng.uniform(2, 4)), (0.3, 0.02, 0.3),
                  euler=(0.3, 0.5, 0), rgba="0.95 0.8 0.1 1", label="kite stuck on a wire")


def _building(b: "_Builder"):
    from .building import build_building
    build_building(b)


_TEMPLATE_FN = {"room": _room, "corridor": _corridor, "forest": _forest,
                "warehouse": _warehouse, "dhaka_alley": _dhaka_alley, "empty": lambda b: None,
                "building": _building}


# ---------------------------------------------------------------------------
def _lights(b: _Builder) -> str:
    mode = b.sc.lighting
    if mode == "random":
        mode = b.rng.choice(["bright", "dim", "bright", "dark"])
    level = {"bright": 0.9, "dim": 0.5, "dark": 0.25}[mode]
    amb = {"bright": 0.35, "dim": 0.2, "dark": 0.08}[mode]
    d = b.rng.uniform(-0.6, 0.6)
    lights = [f'<light name="sun" directional="true" pos="0 0 20" dir="{d:.2f} {d/2:.2f} -1" '
              f'diffuse="{level} {level} {level*0.95:.2f}" specular="0.1 0.1 0.1" castshadow="true"/>']
    sx, sy = b.sc.size
    for i in range(b.rng.randint(1, 4)):
        lx, ly = b.rng.uniform(-sx / 3, sx / 3), b.rng.uniform(-sy / 3, sy / 3)
        lights.append(f'<light name="lamp{i}" pos="{lx:.2f} {ly:.2f} {b.sc.height - 0.2:.2f}" '
                      f'dir="0 0 -1" diffuse="{level*0.4:.2f} {level*0.4:.2f} {level*0.35:.2f}" '
                      f'attenuation="1 0.1 0.02" cutoff="70" castshadow="false"/>')
    for i, (lx, ly, lz) in enumerate(b.extra_lights[:6]):
        lights.append(f'<light name="room{i}" pos="{lx:.2f} {ly:.2f} {lz:.2f}" dir="0 0 -1" '
                      f'diffuse="{level*0.35:.2f} {level*0.35:.2f} {level*0.3:.2f}" attenuation="1 0.15 0.03" '
                      f'cutoff="85" castshadow="false"/>')
    b.ambient = amb
    return "\n    ".join(lights)


def _extra_objects(b: _Builder):
    for i, o in enumerate(b.sc.objects):
        t = o.get("type", "box")
        if t not in ("box", "cylinder", "sphere", "capsule", "ellipsoid"):
            raise ValueError(f"objects[{i}].type '{t}' not supported")
        pos = o.get("pos", [0, 0, 0.5])
        size = o.get("size", [0.3, 0.3, 0.5])
        need = {"box": 3, "ellipsoid": 3, "cylinder": 2, "capsule": 2, "sphere": 1}[t]
        if len(size) < need or any(v <= 0 for v in size[:need]):
            raise ValueError(f"objects[{i}] ({t}) needs {need} positive size values, got {size}")
        b.add(o.get("name", "object"), t, pos, size, euler=o.get("euler"),
              rgba=o.get("rgba"), label=o.get("label", o.get("name", "object")))


def _meshes(b: _Builder, base_dir: Path):
    out = []
    for i, m in enumerate(b.sc.meshes):
        f = Path(m["file"])
        if not f.is_absolute():
            f = (base_dir / f).resolve()
        if not f.exists():
            raise FileNotFoundError(f"mesh file not found: {f}")
        sc = m.get("scale", 1.0)
        sc = " ".join(str(sc) for _ in range(3)) if not isinstance(sc, (list, tuple)) else " ".join(map(str, sc))
        b.assets.append(f'<mesh name="mesh{i}" file="{f.as_posix()}" scale="{sc}"/>')
        mat = ""
        if m.get("texture"):
            tf = Path(m["texture"])
            tf = tf if tf.is_absolute() else (base_dir / tf).resolve()
            b.assets.append(f'<texture name="mtex{i}" type="2d" file="{tf.as_posix()}"/>')
            b.assets.append(f'<material name="mmat{i}" texture="mtex{i}"/>')
            mat = f'material="mmat{i}"'
        pos = " ".join(map(str, m.get("pos", [0, 0, 0])))
        eul = " ".join(map(str, m.get("euler", [0, 0, 0])))
        out.append(f'<geom name="scan{i}" type="mesh" mesh="mesh{i}" pos="{pos}" euler="{eul}" {mat}/>')
        b.objects.append({"name": f"scan{i}", "kind": m.get("label", "scanned mesh"),
                          "pos": m.get("pos", [0, 0, 0]), "radius": 0.0})
    b.geoms.extend(out)


def build_world(sc: Scenario, drone: Optional[DroneSpec] = None, oak: Optional[OakSpec] = None,
                base_dir: Optional[Path] = None) -> tuple[str, dict]:
    sc.validate()
    drone, oak = drone or DroneSpec(), oak or OakSpec()
    b = _Builder(sc)
    floor = b.material(base=(0.45, 0.42, 0.38), kind="checker", repeat=(sc.size[0] / 2, sc.size[1] / 2))
    _TEMPLATE_FN[sc.template](b)
    _extra_objects(b)
    _meshes(b, base_dir or Path.cwd())
    lights = _lights(b)
    sx, sy, yaw = sc.spawn
    body, actuators, sensors = drone_mjcf(drone, oak, pos=(sx, sy, 0.08), yaw_deg=yaw)
    ext = max(sc.size) + (sc.corridor_length if sc.template in ("corridor", "dhaka_alley") else 0)
    if sc.template == "building":
        ext = max(ext, sc.building_length + 10)
    fog = (f'<map fogstart="{ext/4:.1f}" fogend="{ext:.1f}"/>' if sc.fog else "")
    xml = f"""<mujoco model="oaksim_{sc.name}">
  <compiler angle="radian" inertiafromgeom="false" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="1280" offheight="800"/>
    <quality shadowsize="2048"/>
    <headlight ambient="{b.ambient:.2f} {b.ambient:.2f} {b.ambient:.2f}" diffuse="0.2 0.2 0.2" specular="0 0 0"/>
    {fog}
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.7 0.9" rgb2="0.95 0.95 1" width="256" height="256"/>
    {chr(10).join("    " + a for a in b.assets)}
  </asset>
  <worldbody>
    {lights}
    <geom name="floor" type="plane" size="{ext:.1f} {ext:.1f} 0.1" material="{floor}"/>
    {chr(10).join("    " + g for g in b.geoms)}
    {body}
  </worldbody>
  <actuator>{actuators}
  </actuator>
  <sensor>{sensors}
  </sensor>
</mujoco>"""
    info = {"scenario": asdict(sc), "objects": b.objects}
    if b.building is not None:
        info["building"] = b.building
    return xml, info


def random_scenario(template: Optional[str] = None, seed: Optional[int] = None) -> Scenario:
    r = random.Random(seed)
    t = template or r.choice([t for t in TEMPLATES if t != "empty"])
    sc = Scenario(name=f"{t}_{seed}", template=t, seed=seed if seed is not None else r.randint(0, 10**6),
                  size=(r.uniform(8, 16), r.uniform(8, 16)), obstacle_count=r.randint(3, 12),
                  lighting="random", fog=r.random() < 0.15)
    if t == "forest":
        sc.size = (r.uniform(20, 40), r.uniform(20, 40))
        sc.obstacle_count = 0
    if t == "warehouse":
        sc.size = (r.uniform(20, 35), r.uniform(16, 30))
        sc.height = 7.0
    return sc
