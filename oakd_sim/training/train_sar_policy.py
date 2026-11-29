"""
Train the search policy (which frontier / floor to search next) in the fast SAR env.

    pip install -r requirements-train.txt
    python training/train_sar_policy.py --episodes 4000          # ~30-45 min on a desktop CPU
    python -m oaksim sar --world worlds/buildings/test/B01_two_storey_flat.yaml --policy runs/sar_policy/policy.npz

Stage 1  imitation: copy the classic rule (fast warm start)
Stage 2  REINFORCE with a running baseline: reward = new area seen + 10 per victim found
         - time; missions end when the drone must head home.
Every --eval-every episodes the policy is compared with the classic rule on the val buildings;
the best one is saved as policy.npz (+ metrics.json).
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oaksim.sar.fastenv import N_FEAT, FastSAR, classic_choice  # noqa: E402
from oaksim.world.generator import Scenario  # noqa: E402


def run_episode(env, choose, seed):
    env.rng.seed(seed)
    env.reset()
    total, done, steps = 0.0, False, 0
    while not done and steps < 80:
        f = env.features()
        if len(f) == 0:
            break
        _, r, done = env.step(choose(f))
        total += r
        steps += 1
    return {"reward": total, "coverage": env.coverage(), "victims": len(env.found),
            "victims_total": len(env.victims), "floors": len(env.reached_floor), "nfloors": env.nf}


def evaluate(envs, choose, seeds=2):
    rs = [run_episode(e, choose, 1000 + s) for e in envs for s in range(seeds)]
    return {"coverage": float(np.mean([r["coverage"] for r in rs])),
            "victim_rate": float(sum(r["victims"] for r in rs) / max(1, sum(r["victims_total"] for r in rs))),
            "floor_rate": float(np.mean([r["floors"] / r["nfloors"] for r in rs])),
            "reward": float(np.mean([r["reward"] for r in rs]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=str(ROOT / "worlds" / "buildings" / "train" / "*.yaml"))
    ap.add_argument("--val", default=str(ROOT / "worlds" / "buildings" / "val" / "*.yaml"))
    ap.add_argument("--episodes", type=int, default=4000)
    ap.add_argument("--imitation", type=int, default=300, help="episodes of behaviour cloning first")
    ap.add_argument("--budget", type=float, default=600.0, help="mission seconds")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--out", default=str(ROOT / "runs" / "sar_policy"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch
    import torch.nn as nn

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train_files, val_files = sorted(glob.glob(a.train)), sorted(glob.glob(a.val))
    if not train_files:
        sys.exit(f"no training worlds at {a.train} - run training/make_building_sets.py first")
    print(f"building {len(train_files)} train + {len(val_files)} val envs ...")
    tenvs = [FastSAR(Scenario.load(f), budget_s=a.budget) for f in train_files]
    venvs = [FastSAR(Scenario.load(f), budget_s=a.budget) for f in val_files] or tenvs[:4]
    print(f"envs ready in {time.time() - t0:.0f}s")

    net = nn.Sequential(nn.Linear(N_FEAT, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)

    def scores(f):
        return net(torch.from_numpy(f)).squeeze(-1)

    def greedy(f):
        with torch.no_grad():
            return int(torch.argmax(scores(f)))

    base = evaluate(venvs, classic_choice)
    print(f"classic rule on val: {json.dumps({k: round(v, 3) for k, v in base.items()})}")
    hist = [{"episode": 0, "classic": base}]
    best = -1e9

    def save(tag, m):
        Ws = [l for l in net if isinstance(l, nn.Linear)]
        np.savez(out / "policy.npz", **{f"W{i}": l.weight.detach().numpy().T for i, l in enumerate(Ws)},
                 **{f"b{i}": l.bias.detach().numpy() for i, l in enumerate(Ws)})
        (out / "metrics.json").write_text(json.dumps({"best": m, "classic": base, "history": hist,
                                                      "saved_at": tag}, indent=2))

    # ---- stage 1: imitation of the classic rule
    for ep in range(a.imitation):
        env = random.choice(tenvs)
        env.rng.seed(ep)
        env.reset()
        done, steps, loss_sum = False, 0, 0.0
        while not done and steps < 80:
            f = env.features()
            if len(f) == 0:
                break
            y = classic_choice(f)
            logits = scores(f)
            loss = nn.functional.cross_entropy(logits[None], torch.tensor([y]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            # explore a bit off the teacher so states are diverse
            act = y if random.random() > 0.2 else random.randrange(len(f))
            _, _, done = env.step(act)
            steps += 1
    m = evaluate(venvs, greedy)
    print(f"after imitation: {json.dumps({k: round(v, 3) for k, v in m.items()})}")
    hist.append({"episode": a.imitation, "learned": m})
    save("imitation", m)
    best = m["coverage"] + m["victim_rate"]

    # ---- stage 2: REINFORCE with baseline
    baseline = None
    for ep in range(1, a.episodes + 1):
        env = random.choice(tenvs)
        env.rng.seed(10_000 + ep)
        env.reset()
        logps, rews = [], []
        done, steps = False, 0
        while not done and steps < 80:
            f = env.features()
            if len(f) == 0:
                break
            dist = torch.distributions.Categorical(logits=scores(f))
            act = dist.sample()
            logps.append(dist.log_prob(act))
            _, r, done = env.step(int(act))
            rews.append(r)
            steps += 1
        if not rews:
            continue
        G = np.cumsum(rews[::-1])[::-1].copy()
        R = float(G[0])
        baseline = R if baseline is None else 0.95 * baseline + 0.05 * R
        adv = torch.tensor(G - baseline, dtype=torch.float32) / 20.0
        loss = -(torch.stack(logps) * adv).sum()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if ep % a.eval_every == 0:
            m = evaluate(venvs, greedy)
            hist.append({"episode": a.imitation + ep, "learned": m})
            score = m["coverage"] + m["victim_rate"]
            tag = ""
            if score > best:
                best = score
                save(f"episode {ep}", m)
                tag = "  <- saved"
            print(f"ep {ep:5d}  return~{baseline:6.1f}  val {json.dumps({k: round(v, 3) for k, v in m.items()})}"
                  f"  ({time.time() - t0:.0f}s){tag}")
    print(f"\nbest policy: {out / 'policy.npz'}   classic: cov {base['coverage']:.3f} victims {base['victim_rate']:.3f}")


if __name__ == "__main__":
    main()
