"""
Generate the world sets used to develop the model.

    python training/make_world_sets.py                # -> worlds/sets/{train,val,test}/*.yaml
    python training/make_world_sets.py --train 300    # bigger training set
    python -m oaksim world preview worlds/sets/test/*.yaml

Splits never share seeds:
  train/  procedural worlds in 3 difficulty levels (curriculum L1 -> L3)
  val/    procedural worlds, different seeds, all levels (model selection)
  test/   15 hand-designed benchmark worlds, each targeting one failure mode
          (never train on these)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oaksim.world.generator import Scenario  # noqa: E402

LEVELS = {
    1: dict(templates=["room", "corridor", "empty"], obstacles=(2, 5), lighting=["bright"],
            fog=0.0, corridor_width=(2.8, 3.5)),
    2: dict(templates=["room", "corridor", "forest", "warehouse", "dhaka_alley"], obstacles=(5, 10),
            lighting=["bright", "dim", "random"], fog=0.1, corridor_width=(2.2, 3.0)),
    3: dict(templates=["room", "corridor", "forest", "warehouse", "dhaka_alley"], obstacles=(10, 25),
            lighting=["dim", "dark", "random"], fog=0.3, corridor_width=(1.6, 2.2)),
}


def procedural(level: int, seed: int) -> Scenario:
    r = random.Random(seed)
    L = LEVELS[level]
    t = r.choice(L["templates"])
    sc = Scenario(name=f"L{level}_{t}_{seed}", template=t, seed=seed,
                  obstacle_count=r.randint(*L["obstacles"]), lighting=r.choice(L["lighting"]),
                  fog=r.random() < L["fog"], textures=r.random() > 0.1,
                  corridor_width=round(r.uniform(*L["corridor_width"]), 2),
                  corridor_length=round(r.uniform(16, 40), 1))
    if t in ("room", "empty"):
        sc.size = (round(r.uniform(8, 16), 1), round(r.uniform(8, 16), 1))
        sc.height = round(r.uniform(2.6, 4.0), 1)
    elif t == "forest":
        sc.size = (round(r.uniform(20, 40), 1),) * 2
        area = sc.size[0] * sc.size[1]
        sc.obstacle_count = int(area / r.choice({1: [20], 2: [10, 14], 3: [5, 7]}[level]))
    elif t == "warehouse":
        sc.size = (round(r.uniform(20, 35), 1), round(r.uniform(16, 28), 1))
        sc.height = 7.0
    if t == "empty":                      # sprinkle free-standing objects in the open
        sc.objects = []
        for _ in range(sc.obstacle_count):
            box = r.random() < 0.5
            sc.objects.append({"type": "box" if box else "cylinder",
                               "pos": [round(r.uniform(3, 12), 2), round(r.uniform(-5, 5), 2), 1.0],
                               "size": [0.3, 0.3, 1.0] if box else [0.25, 1.0],
                               "label": "crate stack" if box else "pillar"})
    if t not in ("corridor", "dhaka_alley"):
        sc.spawn = (0.0, 0.0, round(r.uniform(-180, 180), 1))
    sc.validate()
    return sc


def _wall(x0, y0, x1, y1, h=3.0, t=0.1, label="wall"):
    import math
    return {"type": "box", "pos": [(x0 + x1) / 2, (y0 + y1) / 2, h / 2],
            "size": [math.hypot(x1 - x0, y1 - y0) / 2, t / 2, h / 2],
            "euler": [0, 0, math.atan2(y1 - y0, x1 - x0)], "label": label}


def benchmarks() -> list[tuple[Scenario, str]]:
    B = []

    def add(desc, **kw):
        sc = Scenario(**kw)
        sc.validate()
        B.append((sc, desc))

    add("Blank wall 4 m ahead: must stop or turn, never hit it",
        name="T01_wall_ahead", template="empty", seed=101, lighting="bright",
        objects=[_wall(4, -4, 4, 4, label="wall ahead")], goal=(8, 0, 1.2))
    add("Pillar slalom in a 3 m corridor",
        name="T02_pillar_slalom", template="corridor", seed=102, corridor_width=3.0,
        corridor_length=24, obstacle_count=0, lighting="bright",
        objects=[{"type": "cylinder", "pos": [3 + 3 * i, 0.7 if i % 2 else -0.7, 1.5],
                  "size": [0.3, 1.5], "label": "pillar"} for i in range(6)], goal=(21, 0, 1.2))
    add("Room split by a wall with a 0.9 m door",
        name="T03_narrow_door", template="room", seed=103, size=(12, 8), obstacle_count=0,
        lighting="bright",
        objects=[_wall(3, -4, 3, -0.45, label="partition"), _wall(3, 0.45, 3, 4, label="partition")],
        goal=(5, 0, 1.2))
    add("Textureless white corridor: stereo has big holes, CNN must cope",
        name="T04_white_corridor", template="corridor", seed=104, textures=False, lighting="bright",
        corridor_width=2.4, obstacle_count=3)
    add("Dark cluttered room", name="T05_dark_room", template="room", seed=105, size=(10, 10),
        obstacle_count=10, lighting="dark")
    add("Dhaka street with power lines across at 2.4-5 m",
        name="T06_wire_street", template="dhaka_alley", seed=106, obstacle_count=6, lighting="bright",
        corridor_width=4.0, corridor_length=40)
    add("Dense forest (1 tree per 5 m^2)", name="T07_dense_forest", template="forest", seed=107,
        size=(25, 25), obstacle_count=125, lighting="random")
    add("Warehouse aisles", name="T08_warehouse_maze", template="warehouse", seed=108,
        size=(30, 24), height=7.0, obstacle_count=6, lighting="dim")
    add("Overhang at camera height (shelf board / awning) with open space below",
        name="T09_overhang", template="empty", seed=109, lighting="bright",
        objects=[{"type": "box", "pos": [3.5, 0, 1.3], "size": [0.3, 2.5, 0.05], "label": "shelf board"},
                 {"type": "cylinder", "pos": [3.5, 2.4, 0.65], "size": [0.05, 0.65], "label": "post"},
                 {"type": "cylinder", "pos": [3.5, -2.4, 0.65], "size": [0.05, 0.65], "label": "post"}])
    add("Foggy narrow alley", name="T10_foggy_alley", template="dhaka_alley", seed=110, fog=True,
        corridor_width=3.0, obstacle_count=8, lighting="dim")
    add("Field of thin poles (5 cm) - hard for stereo",
        name="T11_thin_poles", template="empty", seed=111, lighting="bright",
        objects=[{"type": "cylinder", "pos": [2.5 + 1.5 * (i // 4), -3 + 2 * (i % 4) + (i // 4) % 2, 1.5],
                  "size": [0.025, 1.5], "label": "thin pole"} for i in range(20)])
    add("L-shaped hallway: dead end ahead, opening on the right",
        name="T12_l_turn", template="empty", seed=112, lighting="bright",
        objects=[_wall(-1, 1.2, 9, 1.2), _wall(-1, -1.2, 6.6, -1.2), _wall(9, 1.2, 9, -10),
                 _wall(6.6, -1.2, 6.6, -10), _wall(-1, -1.2, -1, 1.2)])
    add("Very cluttered room (30 objects)", name="T13_cluttered_room", template="room", seed=113,
        size=(14, 14), obstacle_count=30, lighting="random")
    add("Open field, far objects only: should fly freely (false-alarm test)",
        name="T14_open_field", template="empty", seed=114, size=(60, 60), lighting="bright",
        objects=[{"type": "box", "pos": [25, -6, 2], "size": [2, 2, 2], "label": "distant shed"},
                 {"type": "cylinder", "pos": [30, 8, 3], "size": [0.4, 3], "label": "distant tree"}],
        goal=(20, 0, 1.2))
    add("Tight corridor 1.4 m with boxes", name="T15_tight_corridor", template="corridor", seed=115,
        corridor_width=1.4, obstacle_count=4, lighting="dim")
    return B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "worlds" / "sets"))
    ap.add_argument("--train", type=int, default=120)
    ap.add_argument("--val", type=int, default=24)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    out = Path(a.out)
    rng = random.Random(a.seed)
    used = set()
    index = {"train": [], "val": [], "test": []}

    def fresh():
        while True:
            s = rng.randint(1000, 10**7)
            if s not in used:
                used.add(s)
                return s

    for split, n in (("train", a.train), ("val", a.val)):
        d = out / split
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            level = 1 + (i * 3) // n if split == "train" else 1 + i % 3     # train: 1/3 each, ordered
            sc = procedural(level, fresh())
            p = d / f"{i:03d}_{sc.name}.yaml"
            sc.save(p)
            index[split].append({"file": str(p.relative_to(out)), "level": level, "template": sc.template})
    d = out / "test"
    d.mkdir(parents=True, exist_ok=True)
    for sc, desc in benchmarks():
        p = d / f"{sc.name}.yaml"
        sc.save(p)
        index["test"].append({"file": str(p.relative_to(out)), "template": sc.template, "challenge": desc})
    (out / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"train {len(index['train'])} | val {len(index['val'])} | test {len(index['test'])}  -> {out}")


if __name__ == "__main__":
    main()
