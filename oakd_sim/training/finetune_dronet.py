"""
Fine-tune tiny-PULP-DroNet v3 on a simulator dataset (python -m oaksim record ...)
and export an OAK-ready ONNX.

    python training/finetune_dronet.py --data data/sim_dataset --epochs 15
    # -> runs/dronet_ft_<time>/best.pth, dronet_ft.onnx, metrics.json

Then:
    python -m oaksim eval worlds/*.yaml --onnx runs/.../dronet_ft.onnx      # test in sim
    set OAKSIM_ONNX=runs\\...\\dronet_ft.onnx & python -m oaksim drone -- python run_dronet_oak.py
    python ../tiny-pulp-dronet-v3/oak_d_lite_dronet/convert_to_blob.py      # for the real OAK
      (point it at the new ONNX)

Loss = MSE(steer) + BCE(collision), the same as PULP-DroNet's custom_loss_v3.
Validation is split by episode so the val set contains unseen worlds.
Optionally mix in real OAK frames with --extra-data (same CSV format).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
DEFAULT_DRONET = HERE.parents[2] / "tiny-pulp-dronet-v3"


def _install_nemo_shim():
    """PULP-DroNet's ResBlock uses NEMO's PACT_IntegerAdd for the bypass. In float (non-quantised)
    mode that is a plain sum, so a tiny stand-in lets the full model train and export to ONNX
    without installing NEMO."""
    import types
    import torch.nn as nn
    if "nemo" in sys.modules:
        return

    class PACT_IntegerAdd(nn.Module):
        def forward(self, *xs):
            out = xs[0]
            for x in xs[1:]:
                out = out + x
            return out

    nemo, q, p = (types.ModuleType(n) for n in ("nemo", "nemo.quant", "nemo.quant.pact"))
    p.PACT_IntegerAdd = PACT_IntegerAdd
    q.pact, nemo.quant = p, q
    sys.modules.update({"nemo": nemo, "nemo.quant": q, "nemo.quant.pact": p})


def load_rows(root: Path) -> list[dict]:
    rows = []
    with open(root / "labels.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["path"] = str(root / "images" / r["image"])
            r["group"] = f"{root.name}:{r['episode']}"
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, nargs="+", help="dataset folder(s) with labels.csv")
    ap.add_argument("--extra-data", nargs="*", default=[], help="real OAK frames, same format")
    ap.add_argument("--dronet-root", default=str(DEFAULT_DRONET))
    ap.add_argument("--arch", default="tiny", choices=["tiny", "resblock"],
                    help="tiny = dw-pw 0.125 (32 KB blob); resblock = full PULP-DroNet v3 ResBlock 1.0 "
                         "(321k params, ~40x larger - still easy for the MyriadX VPU)")
    ap.add_argument("--weights", default=None, help="start weights (default: the matching .pth in model/)")
    ap.add_argument("--scratch", action="store_true", help="train from random init")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import cv2
    import torch
    import torch.nn as nn

    sys.path.insert(0, a.dronet_root)
    _install_nemo_shim()
    import model.dronet_v3 as dv3                                     # noqa: E402

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))

    rows = []
    for d in a.data + a.extra_data:
        rows += load_rows(Path(d))
    groups = sorted({r["group"] for r in rows})
    random.shuffle(groups)
    n_val = max(1, int(len(groups) * a.val_frac)) if len(groups) > 1 else 0
    val_g = set(groups[:n_val])
    train = [r for r in rows if r["group"] not in val_g]
    val = [r for r in rows if r["group"] in val_g] or train[: max(1, len(train) // 5)]
    pos = sum(int(r["collision"]) for r in train)
    print(f"{len(rows)} frames from {len(groups)} episodes -> train {len(train)} "
          f"(collision=1: {pos}), val {len(val)}")

    cache = {}

    def img(path):
        if path not in cache:
            cache[path] = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        return cache[path]

    def batch(rs, augment):
        X = np.zeros((len(rs), 1, 200, 200), np.float32)
        Y = np.zeros((len(rs), 2), np.float32)
        for i, r in enumerate(rs):
            x = img(r["path"]).astype(np.float32)
            s = float(r["steer"])
            if augment:
                x = x * random.uniform(0.6, 1.4) + random.uniform(-30, 30)        # exposure
                x = (x - x.mean()) * random.uniform(0.7, 1.3) + x.mean()          # contrast
                x = x + np.random.normal(0, random.uniform(0, 6), x.shape)        # sensor noise
                if random.random() < 0.5:                                        # mirror world
                    x, s = x[:, ::-1], -s
            X[i, 0] = np.clip(x, 0, 255) / 255.0
            Y[i] = (s, float(r["collision"]))
        return torch.from_numpy(X), torch.from_numpy(Y)

    if a.arch == "tiny":
        net = dv3.dronet(depth_mult=0.125, block_class=dv3.Depthwise_Separable, bypass=False)
        default_w = "tiny-pulp-dronet-v3-dw-pw-0.125.pth"
    else:
        dv3.nemo = sys.modules["nemo"]
        net = dv3.dronet(depth_mult=1.0, block_class=dv3.ResBlock, bypass=True)
        default_w = "pulp-dronet-v3-resblock-1.0.pth"
    if not a.scratch:
        w = Path(a.weights) if a.weights else Path(a.dronet_root) / "model" / default_w
        st = torch.load(str(w), map_location="cpu")
        st = st.get("state_dict", st) if isinstance(st, dict) else st
        net.load_state_dict({k.replace("module.", ""): v for k, v in st.items()})
        print(f"start weights: {w}")
    net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    mse = nn.MSELoss()
    pw = (len(train) - pos) / max(1, pos)
    bce_w = lambda y: torch.where(y > 0.5, torch.full_like(y, min(pw, 5.0)), torch.ones_like(y))

    def evaluate():
        net.eval()
        se, tp, fp, fn, tn = [], 0, 0, 0, 0
        with torch.no_grad():
            for i in range(0, len(val), 64):
                X, Y = batch(val[i:i + 64], False)
                X, Y = X.to(dev), Y.to(dev)
                s, c = net(X)
                se += ((s - Y[:, 0]) ** 2).tolist()
                p, y = c > 0.5, Y[:, 1] > 0.5
                tp += int((p & y).sum()); fp += int((p & ~y).sum())
                fn += int((~p & y).sum()); tn += int((~p & ~y).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        return {"steer_rmse": float(np.sqrt(np.mean(se))), "coll_acc": (tp + tn) / max(1, len(val)),
                "coll_f1": f1, "false_alarm_rate": fp / max(1, fp + tn)}

    out = Path(a.out or f"runs/dronet_ft_{time.strftime('%Y%m%d_%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    m0 = evaluate()
    print(f"before fine-tuning: {m0}")
    # The start weights are NOT a candidate: when continuing from an earlier round, its
    # training episodes can land in this val split and inflate its score, so it would
    # "win" every time and the new data would be thrown away (seen in DAgger round 1).
    best = -float("inf")
    hist = [{"epoch": 0, **m0}]
    for ep in range(1, a.epochs + 1):
        net.train()
        random.shuffle(train)
        tot = 0.0
        for i in range(0, len(train), a.batch):
            X, Y = batch(train[i:i + a.batch], True)
            X, Y = X.to(dev), Y.to(dev)
            s, c = net(X)
            loss = mse(s, Y[:, 0]) + nn.functional.binary_cross_entropy(c, Y[:, 1], weight=bce_w(Y[:, 1]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(X)
        sched.step()
        m = evaluate()
        score = m["coll_f1"] - m["steer_rmse"] - m["false_alarm_rate"]
        hist.append({"epoch": ep, "train_loss": tot / len(train), **m})
        print(f"epoch {ep:3d}  loss {tot/len(train):.4f}  val {json.dumps({k: round(v, 3) for k, v in m.items()})}")
        if score > best:
            best = score
            torch.save(net.state_dict(), out / "best.pth")
    net.load_state_dict(torch.load(out / "best.pth", map_location="cpu"))
    net = net.cpu().eval()
    onnx_path = out / f"dronet_{a.arch}_ft.onnx"
    torch.onnx.export(net, torch.zeros(1, 1, 200, 200), str(onnx_path), input_names=["input"],
                      output_names=["steer", "coll"], opset_version=12, do_constant_folding=True,
                      dynamo=False)
    (out / "metrics.json").write_text(json.dumps({"history": hist, "before": m0}, indent=2))
    print(f"\nsaved {out/'best.pth'} and {onnx_path}")
    print(f"test it:  python -m oaksim eval worlds/*.yaml --onnx {onnx_path}")


if __name__ == "__main__":
    main()
