#-----------------------------------------------------------------------------#
# File:    vlm_offline.py                                                     #
# Run Qwen3.5-0.8B (+ PULP-Dronet) on recorded data: images, folders, videos, #
# or the PULP-Dronet v3 dataset.                                              #
#                                                                             #
# Modes:                                                                      #
#   describe  : free-text description of each frame                           #
#   navigate  : structured JSON scene understanding + fused command           #
#   explain   : the VLM explains the PULP-Dronet decision on each frame       #
#   label     : semantic auto-labels (scene, obstacle, risk, caption) -> CSV  #
#   collision : VLM collision yes/no (use with --eval on the dataset)         #
#                                                                             #
# Examples:                                                                   #
#   python vlm_offline.py --input dataset/testing --dataset --mode navigate \ #
#          --limit 200 --eval --video out/vlm_nav.mp4                         #
#   python vlm_offline.py --input my_flight.mp4 --mode describe --every_n 15  #
#   python vlm_offline.py --input dataset/training --dataset --partition train\
#          --mode label --csv dataset_vlm_labels.csv                          #
#-----------------------------------------------------------------------------#

import argparse
import csv
import json
import os
import time

from tqdm import tqdm

from vlm import prompts
from vlm.backends import add_backend_args, backend_from_args
from vlm.copilot import VLMCopilot
from vlm.fusion import DronetVLMFusion, FusionConfig
from vlm.scene import extract_json, _to_bool
from vlm.sources import DatasetSource, open_source


def create_parser():
    p = argparse.ArgumentParser(description="Offline PULP-Dronet + Qwen3.5-0.8B analysis")
    p.add_argument("--input", required=True, help="image | folder | video | dataset folder (with --dataset)")
    p.add_argument("--dataset", action="store_true", help="--input is a PULP-Dronet v3 dataset (uses labels)")
    p.add_argument("--partition", default="test", help="dataset partition: train | valid | test | all")
    p.add_argument("--mode", default="navigate", choices=["describe", "navigate", "explain", "label", "collision"])
    p.add_argument("--goal", default=None)
    p.add_argument("--every_n", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dronet", default="host", choices=["host", "none"])
    p.add_argument("--dronet_preset", default="pulp", choices=["pulp", "tiny"])
    p.add_argument("--dronet_weights", default=None)
    p.add_argument("--out", default="vlm_output.jsonl", help="JSON-lines output")
    p.add_argument("--csv", default=None, help="Also write a CSV (useful with --mode label)")
    p.add_argument("--video", default=None, help="Save an annotated .mp4")
    p.add_argument("--eval", action="store_true", help="Compare VLM / Dronet / fused collision with dataset labels")
    p.add_argument("--context", action="store_true",
                   help="Give the previous frame description to the VLM (small models may copy it)")
    add_backend_args(p)
    return p


def collision_from_answer(mode, scene, raw):
    """Extract a boolean collision judgement from the VLM answer."""
    if mode == "navigate" and scene is not None:
        if scene.path_clear is not None:
            return not scene.path_clear
        return scene.suggested_action in ("stop", "land")
    obj = extract_json(raw) or {}
    for k in ("collision", "collision_risk"):
        if k in obj:
            return _to_bool(obj[k])
    if "path_clear" in obj:
        clear = _to_bool(obj["path_clear"])
        return None if clear is None else not clear
    return None


class BinaryMeter:
    def __init__(self):
        self.tp = self.tn = self.fp = self.fn = self.missing = 0

    def add(self, pred, label):
        if pred is None:
            self.missing += 1
            return
        if pred and label:
            self.tp += 1
        elif pred and not label:
            self.fp += 1
        elif not pred and label:
            self.fn += 1
        else:
            self.tn += 1

    def report(self):
        n = self.tp + self.tn + self.fp + self.fn
        if n == 0:
            return "no data"
        acc = (self.tp + self.tn) / n
        prec = self.tp / max(1, self.tp + self.fp)
        rec = self.tp / max(1, self.tp + self.fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        return f"acc {acc:.3f}  precision {prec:.3f}  recall {rec:.3f}  F1 {f1:.3f}  (n={n}, unparsed={self.missing})"


def main():
    args = create_parser().parse_args()
    backend = backend_from_args(args)
    print("[VLM] backend:", backend)
    backend.health_check()

    partition = None if args.partition == "all" else args.partition
    if args.dataset:
        source = DatasetSource(args.input, partition, args.every_n, args.limit)
    else:
        source = open_source(args.input, args.every_n, args.limit)

    dronet = None
    if args.dronet == "host":
        from vlm.dronet_runner import DronetRunner
        dronet = DronetRunner(args.dronet_preset, args.dronet_weights)

    copilot_mode = args.mode if args.mode in ("navigate", "describe", "explain") else "describe"
    copilot = VLMCopilot(backend, goal=args.goal, mode=copilot_mode, summary_every=0,
                         use_context=args.context)
    fusion = DronetVLMFusion(FusionConfig())

    meters = {"VLM": BinaryMeter(), "Dronet": BinaryMeter(), "Dronet+VLM": BinaryMeter()}
    out_f = open(args.out, "w")
    csv_f, csv_w = None, None
    writer = None
    if args.video:
        import cv2
        from vlm.overlay import render

    total = len(source) if hasattr(source, "__len__") else None
    latencies = []
    n = 0
    for _, img, name in tqdm(source, total=total):
        if args.limit and n >= args.limit:
            break
        n += 1
        steer = coll = None
        if dronet is not None:
            steer, coll = dronet.predict(img)

        scene, raw, cmd = None, "", None
        if args.mode in ("navigate", "describe", "explain"):
            scene = copilot.analyze(img, steer, coll)
            raw = scene.raw
            if steer is not None and args.mode == "navigate":
                cmd = fusion.fuse(steer, coll, scene)
        else:
            prompt = prompts.LABEL_PROMPT if args.mode == "label" else prompts.COLLISION_PROMPT
            raw = backend.generate(prompt, [img], system=prompts.SYSTEM_PROMPT, json_mode=True)
        latencies.append(backend.last_latency_s)

        rec = {"frame": name, "mode": args.mode, "latency_s": round(backend.last_latency_s, 3)}
        if steer is not None:
            rec.update(dronet_steer=steer, dronet_coll=coll)
        if scene is not None:
            rec["vlm"] = scene.to_dict()
        else:
            rec["vlm_raw"] = raw
            rec["vlm"] = extract_json(raw)
        if cmd is not None:
            rec["command"] = cmd.to_dict()

        label = None
        if isinstance(source, DatasetSource) and name in source.labels:
            label = source.labels[name]
            rec["label_yaw_rate"], rec["label_collision"] = label

        if args.eval and label is not None:
            vlm_coll = collision_from_answer(args.mode, scene, raw)
            meters["VLM"].add(vlm_coll, label[1])
            if coll is not None:
                meters["Dronet"].add(coll > 0.5, label[1])
                if vlm_coll is not None:
                    # simple ensemble: CNN probability nudged by the VLM opinion
                    meters["Dronet+VLM"].add((0.7 * coll + 0.3 * float(vlm_coll)) > 0.5, label[1])

        out_f.write(json.dumps(rec) + "\n")

        if args.csv:
            row = {"filename": name}
            if steer is not None:
                row.update(dronet_steer=f"{steer:.4f}", dronet_coll=f"{coll:.4f}")
            data = rec["vlm"] or {}
            for k, v in data.items():
                if k in ("raw",):
                    continue
                row["vlm_" + k] = json.dumps(v) if isinstance(v, (list, dict)) else v
            if csv_w is None:
                csv_f = open(args.csv, "w", newline="")
                csv_w = csv.DictWriter(csv_f, fieldnames=list(row.keys()), extrasaction="ignore")
                csv_w.writeheader()
            csv_w.writerow(row)

        if args.video:
            vis = render(img, steer, coll, scene, cmd, "", f"{os.path.basename(str(name))}", args.goal)
            if scene is None:
                import cv2 as _cv2
                _cv2.putText(vis, raw[:80], (10, 20), _cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            if writer is None:
                os.makedirs(os.path.dirname(os.path.abspath(args.video)), exist_ok=True)
                writer = cv2.VideoWriter(args.video, cv2.VideoWriter_fourcc(*"mp4v"), 5, (vis.shape[1], vis.shape[0]))
            writer.write(vis)

    out_f.close()
    if csv_f:
        csv_f.close()
    if writer is not None:
        writer.release()

    if latencies:
        print(f"\nFrames: {n}   mean VLM latency: {sum(latencies) / len(latencies):.2f}s")
    if args.mode in ("navigate", "describe", "explain") and len(copilot.memory.obs) > 1:
        try:
            print("Trip summary:", copilot.summarize_trip())
        except Exception as e:
            print("Trip summary failed:", e)
    if args.eval:
        print("\nCollision detection vs dataset labels:")
        for k, m in meters.items():
            print(f"  {k:11s}: {m.report()}")
    print("Results written to", args.out)


if __name__ == "__main__":
    main()
