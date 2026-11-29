"""
Generate multi-storey search-and-rescue buildings.

    python training/make_building_sets.py            # -> worlds/buildings/{train,val,test}/*.yaml
    python -m oaksim world preview worlds/buildings/test/*.yaml

train/  procedural apartments + offices, 1-4 floors, damage 0-0.8, varied light/smoke
val/    same distribution, unseen seeds
test/   8 hand-picked missions, each with a specific difficulty (never train on these)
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


def procedural(seed: int) -> Scenario:
    r = random.Random(seed)
    floors = r.choices([1, 2, 3, 4], [0.25, 0.35, 0.25, 0.15])[0]
    sc = Scenario(name=f"bld_{seed}", template="building", seed=seed, floors=floors,
                  building_kind=r.choice(["apartment", "apartment", "office"]),
                  building_length=round(r.uniform(14, 26), 1), building_width=round(r.uniform(8.5, 12), 1),
                  floor_height=round(r.uniform(2.8, 3.3), 2), victims=r.randint(1, 2 + floors),
                  damage=round(r.uniform(0.0, 0.8), 2), lighting=r.choice(["bright", "dim", "dark", "random"]),
                  fog=r.random() < 0.2, textures=r.random() > 0.1)
    sc.validate()
    return sc


TEST = [
    ("B01_two_storey_flat", "Two-storey apartment, intact, good light - the reference mission",
     dict(floors=2, building_kind="apartment", victims=3, damage=0.0, lighting="bright")),
    ("B02_dark_three_storey", "Three storeys, no power (dark) - LED + stereo only",
     dict(floors=3, building_kind="apartment", victims=4, damage=0.2, lighting="dark")),
    ("B03_smoky_office", "Damaged office with smoke: stereo holes, VIO drift",
     dict(floors=2, building_kind="office", victims=3, damage=0.7, lighting="dim", fog=True)),
    ("B04_four_storey_long", "Four storeys, 26 m long - battery and return-home planning",
     dict(floors=4, building_kind="apartment", victims=5, damage=0.3, building_length=26.0)),
    ("B05_blocked_doors", "Several doorways blocked by debris - must find other ways in",
     dict(floors=2, building_kind="apartment", victims=3, damage=0.9, lighting="bright")),
    ("B06_big_office_floor", "Single wide office floor, 6 victims - search pattern efficiency",
     dict(floors=1, building_kind="office", victims=6, damage=0.2, building_length=30.0,
          building_width=14.0)),
    ("B07_trapped_victims", "Victims under debris (partially hidden)",
     dict(floors=2, building_kind="apartment", victims=4, damage=1.0, lighting="dim")),
    ("B08_tall_storeys", "3.6 m storeys - longer stair flights",
     dict(floors=3, building_kind="office", victims=3, damage=0.3, floor_height=3.6)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "worlds" / "buildings"))
    ap.add_argument("--train", type=int, default=60)
    ap.add_argument("--val", type=int, default=12)
    ap.add_argument("--seed", type=int, default=4242)
    a = ap.parse_args()
    out = Path(a.out)
    rng = random.Random(a.seed)
    used = set()
    index = {"train": [], "val": [], "test": []}
    for split, n in (("train", a.train), ("val", a.val)):
        d = out / split
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            s = rng.randint(1000, 10**7)
            while s in used:
                s = rng.randint(1000, 10**7)
            used.add(s)
            sc = procedural(s)
            p = d / f"{i:03d}_{sc.name}_{sc.floors}f.yaml"
            sc.save(p)
            index[split].append({"file": str(p.relative_to(out)), "floors": sc.floors,
                                 "kind": sc.building_kind, "victims": sc.victims, "damage": sc.damage})
    d = out / "test"
    d.mkdir(parents=True, exist_ok=True)
    for k, (name, desc, kw) in enumerate(TEST):
        sc = Scenario(name=name, template="building", seed=9000 + k, **kw)
        sc.validate()
        p = d / f"{name}.yaml"
        sc.save(p)
        index["test"].append({"file": str(p.relative_to(out)), "challenge": desc, "floors": sc.floors,
                              "victims": sc.victims})
    (out / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"train {len(index['train'])} | val {len(index['val'])} | test {len(index['test'])} -> {out}")


if __name__ == "__main__":
    main()
