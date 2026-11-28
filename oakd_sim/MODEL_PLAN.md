# Developing the DroNet model in oaksim

**Goal:** a DroNet that flies the 15 test worlds without crashing and without freezing, then transfers to the real OAK-D Lite.

**Starting point:** the original tiny model sees almost every sim frame as "collision" (≈0.9), so it never moves.

All commands run from `oakd_sim\` with the venv active. Install the training dependencies once:
```bat
pip install -r requirements-train.txt
```

## The world sets (already generated)
```
worlds\sets\train\  120 procedural worlds — L1 easy (000-039), L2 medium (040-079), L3 hard (080-119)
worlds\sets\val\     24 procedural worlds, unseen seeds — used to pick the best checkpoint
worlds\sets\test\    15 hand-made benchmarks — NEVER train on these
worlds\sets\index.json   level / template / challenge of every world
```
To regenerate or enlarge: `python training\make_world_sets.py --train 300`.

| Level | Templates | Obstacles | Light | Fog | Corridor width |
|---|---|---|---|---|---|
| L1 | room, corridor, open | 2-5 | bright | – | 2.8-3.5 m |
| L2 | + forest, warehouse, Dhaka alley | 5-10 | bright/dim | 10% | 2.2-3.0 m |
| L3 | all | 10-25 | dim/dark | 30% | 1.6-2.2 m |

Each test world targets one failure mode:

| World | Failure mode |
|---|---|
| T01 | blank wall ahead |
| T02 | pillar slalom |
| T03 | 0.9 m door |
| T04 | textureless corridor (stereo holes) |
| T05 | dark room |
| T06 | power lines across the street |
| T07 | dense forest |
| T08 | warehouse aisles |
| T09 | overhang at camera height |
| T10 | foggy alley |
| T11 | thin 5 cm poles |
| T12 | L-turn dead end |
| T13 | 30-object clutter |
| T14 | open field (false-alarm test) |
| T15 | 1.4 m corridor |

## Stage 0 — Baseline (≈10 min)
```bat
python -m oaksim eval worlds\sets\test\*.yaml --controller dronet      --out runs\base_dronet.json
python -m oaksim eval worlds\sets\test\*.yaml --controller depth_only  --out runs\base_depth.json
```
Keep these numbers. Every later model must beat both.

## Stage 1 — Imitation data (≈1-2 h on your GPU)
```bat
python -m oaksim record --out data\r0 --worlds "worlds\sets\train\*.yaml" --episodes 240 --seconds 40 --hz 10
```
This is two passes over the 120 train worlds (the second pass uses new layouts), about 90k frames.
- **Target collision=1 share: 20-35%.** The recorder prints the share at the end. If it's lower, raise `obstacles` or record more L3 worlds.
- **Mix in real footage early if you can.** Record your room with the real OAK, label collision from real depth < 2 m, and save it in the same `labels.csv` format. Pass it with `--extra-data`.

## Stage 2 — Fine-tune two candidates
```bat
python training\finetune_dronet.py --data data\r0 --arch tiny     --epochs 20 --out runs\tiny_r0
python training\finetune_dronet.py --data data\r0 --arch resblock --epochs 20 --out runs\res_r0
```
- **tiny:** depthwise-separable, 0.125 width, ~32 KB blob. The original design for the GAP8 chip.
- **resblock:** the full PULP-DroNet v3 ResBlock 1.0, 321k parameters, about 40× larger. The OAK's MyriadX runs it easily, so the tiny width isn't needed here.

I trained it on a small test set to check it loads its weights and exports to ONNX; whether it actually beats tiny will only show at full scale. On a 12-episode test it already reached val collision-F1 0.61 / false alarms 16% vs. tiny's 0.42 / 22%. Treat that as a sanity check, not a result.

## Stage 3 — Closed-loop gate (val worlds)
```bat
python -m oaksim eval "worlds\sets\val\*.yaml" --onnx runs\res_r0\dronet_resblock_ft.onnx --controller dronet_turn --out runs\res_r0\val.json
```
Pass rate means no crash **and** the drone actually moved. Choose models by this, not by training loss.

## Stage 4 — DAgger rounds (fixes "never saw itself drift" errors)
The model flies; the expert labels every frame it visits:
```bat
python -m oaksim record --out data\r1 --worlds "worlds\sets\train\*.yaml" --episodes 120 --policy runs\res_r0\dronet_resblock_ft.onnx --beta 0.5
python training\finetune_dronet.py --data data\r0 data\r1 --arch resblock --weights runs\res_r0\best.pth --epochs 10 --out runs\res_r1
```
Repeat 2-3 rounds, lowering `--beta` (0.5 → 0.3 → 0.1). Stop when val pass rate plateaus.

## Stage 5 — Final test (once per candidate)
```bat
python -m oaksim eval worlds\sets\test\*.yaml --seeds 3 --onnx runs\res_r2\dronet_resblock_ft.onnx --controller dronet_turn --wind 0.3 --out runs\final_test.json
```
**Targets:**
- test pass rate ≥ 80%
- crashes per 100 m < 1
- T14 open field flown freely (no false alarms)
- T04 and T11 passed, where stereo is weak and the CNN has to carry it

## Stage 6 — Full-stack check, then the real OAK
```bat
set OAKSIM_ONNX=%CD%\runs\res_r2\dronet_resblock_ft.onnx
demo_dronet.bat worlds\sets\test\T02_pillar_slalom.yaml     :: your unchanged run_dronet_oak.py
demo_agent.bat  worlds\sets\test\T12_l_turn.yaml            :: LLM agent + new reflexes
```
Then compile for the VPU: point `convert_to_blob.py` at the new ONNX. Input and output names (`input`, `steer`, `coll`) are unchanged, and the `/255` scaling is still baked in at compile time. Test on the real drone tethered, compare against the sim numbers, and feed real failure frames back into Stage 4.

## Later upgrades
- **2-channel input (gray + depth)** so the network learns when to trust stereo. Needs a model change: `in_channels=2`.
- **A GRU head over 4-8 frames** for temporal smoothing, which you've used before in AgileDrone-OAKD.
- **Photoreal worlds** (Gaussian splats or your DJI scans as OBJ meshes) to shrink the sim-to-real gap.
- **INT8 / quantization-aware training** is not needed for the MyriadX, which runs FP16. Only needed if you go back to GAP8.
