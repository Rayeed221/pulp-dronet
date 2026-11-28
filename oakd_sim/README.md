# oaksim — drone + OAK-D Lite simulator (Windows-native)

A simulated quadcopter carrying a simulated **OAK-D Lite**. Your companion code — `run_dronet_oak.py`, the LLM agent, or anything else that does `import depthai` — runs **unchanged** against it. You can also generate new 3D worlds, record auto-labelled datasets, fine-tune PULP-DroNet, and score it on a test suite.

Built on MuJoCo (`pip install`, runs natively on Windows, no WSL, ROS or Gazebo needed).

```
┌──────────────────── python -m oaksim sim (simulator process) ───────────────────┐
│ World factory (YAML → MJCF)    MuJoCo physics 500 Hz    Flight controller 250 Hz │
│  room · corridor · forest ·    quad + OAK-D Lite on     GUIDED/LOITER/LAND/RTL,  │
│  warehouse · dhaka_alley ·     the nose, collisions,    geometric attitude ctrl, │
│  LLM-made · your OBJ scans     wind, LiFePO4 battery    3 s velocity timeout     │
│                                                                                 │
│ Virtual OAK-D Lite: 2× OV9282 640×400 mono (7.5 cm baseline, HFOV 73°), RGB,    │
│ ground-truth depth, IMU  ──► TCP "USB link" :7600                               │
│ MAVLink (ArduCopter dialect): GCS :5760 (Mission Planner) · companion :5763     │
└───────────────┬────────────────────────────────────────┬─────────────────────────┘
                │ frames                                 │ MAVLink
┌───────────────▼────── python -m oaksim drone -- <your command> ─────────────────┐
│ `import depthai` → sim_dai (depthai v3 look-alike):                             │
│   Camera · ImageManip · StereoDepth (OAK-like noise/holes) ·                    │
│   NeuralNetwork (your .blob's ONNX on CPU, FP16-emulated, /255 like the blob)   │
│ run_dronet_oak.py  |  run_agent.py (LLM agent)  |  your own code                │
└─────────────────────────────────────────────────────────────────────────────────┘
```

## Setup (Windows)

```bat
cd pulp-dronet\oakd_sim
setup_windows.bat            :: creates .venv, installs, runs `python -m oaksim check`
```
Or by hand: `pip install -r requirements.txt && pip install -e .`. Python 3.10–3.13 works. On headless Linux, set `MUJOCO_GL=egl`.

## Run it

```bat
:: 1. PULP-DroNet exactly as on the real drone (sim window + your script)
demo_dronet.bat worlds\corridor.yaml

:: 2. The LLM drone agent (Ollama qwen3.5:latest; append --demo for the scripted mission)
demo_agent.bat worlds\room.yaml

:: or step by step, in two terminals:
python -m oaksim sim --world worlds\room.yaml --viewer --preview --takeoff 1.2
python -m oaksim drone --cwd ..\tiny-pulp-dronet-v3\oak_d_lite_dronet -- python run_dronet_oak.py --mavlink
```

| `sim` flag | What it does |
|---|---|
| `--viewer` | MuJoCo 3D window that follows the drone |
| `--preview` | OpenCV window: OAK left/right, emulated depth, status |
| `--takeoff 1.2` | acts as the pilot: arms in GUIDED and takes off, needed for scripts that don't arm themselves (`run_dronet_oak.py`) |
| `--wind 0.5` | gusty wind |
| `--bind 0.0.0.0` | lets a **real Raspberry Pi** on your LAN be the companion computer: run `python -m oaksim drone ...` there with `OAKSIM_DEVICE=<pc-ip>:7600` and MAVLink pointing at `<pc-ip>:5763` |

**Mission Planner:** connect TCP to `127.0.0.1:5760`. The drone appears over Dhaka with HUD, modes, arm and takeoff.

`drone` options: `--stereo sgbm` runs real block matching on the rendered pair instead of the emulation. `--nn-latency-ms 15` imitates VPU latency.

## Worlds

```bat
python -m oaksim world new --template dhaka_alley --seed 4 --obstacles 10 --preview --out worlds\alley4.yaml
python -m oaksim world random --count 50 --out-dir worlds\generated
python -m oaksim world prompt "dark warehouse, 3 narrow aisles, boxes blocking one" --out worlds\wh.yaml
python -m oaksim world preview worlds\*.yaml        :: top view + OAK view PNG next to each YAML
```

Templates: `empty`, `room`, `corridor`, `forest`, `warehouse`, `dhaka_alley` (buildings, awnings, water tanks, electric poles with sagging wires across the street, rickshaws, stalls, kites).

Every world is a YAML file you can edit:

```yaml
name: my_room
template: room
seed: 7                 # same seed = same world
size: [10, 10]
height: 3
obstacle_count: 6
textures: true          # random textures (plain walls give stereo holes, like the real OAK)
lighting: random        # bright | dim | dark | random
fog: false
spawn: [0, 0, 0]        # x, y (left), yaw_deg
objects:                # extra primitives
  - {type: box, pos: [3, 0.5, 0.6], size: [0.3, 0.3, 0.6], label: "cardboard box"}
meshes:                 # e.g. an OBJ from your DJI photogrammetry pipeline
  - {file: scans/my_room.obj, texture: scans/my_room.png, pos: [0, 0, 0], scale: 1.0}
```

## Train → test loop

```bat
python -m oaksim record --out data\sim_ds --episodes 100            :: auto-labelled DroNet frames
pip install -r requirements-train.txt
python training\finetune_dronet.py --data data\sim_ds --epochs 15   :: -> runs\...\dronet_ft.onnx
python -m oaksim eval worlds\*.yaml --seeds 3 --onnx runs\...\dronet_ft.onnx
```

- **Labels.** Each frame is DroNet's exact 200×200 crop. `collision` = 1 when the ground-truth median depth in the central region is under 2 m, the same rule as the original labels. `steer` comes from an expert that can see ground-truth depth. About 25% of the time the expert flies straight at obstacles on purpose, so positive collision examples aren't rare.
- **Eval controllers.** `dronet` is run_dronet_oak's control law, with the CNN plus the depth override. The others are `dronet_turn`, `dronet_cnn` and `depth_only`. A run passes when it has no crash and covers at least 20% of the cruise distance.
- **Moving to the real OAK.** Compile the fine-tuned ONNX with `convert_to_blob.py`. Or, to fly it in the sim first, set `OAKSIM_ONNX=path\to\dronet_ft.onnx` and run `python -m oaksim drone ...`.

### First results (Linux test machine, software rendering)
- The original tiny DroNet runs, but in the simulated corridor it outputs collision ≈ 0.9 at 5 m. Its stop rule (coll > 0.3) then holds the drone still. `eval` on room, corridor and forest: 0 crashes but ~0 m flown, so all three fail. This is the Himax → simulated-OV9282 domain gap.
- A short fine-tune (12 episodes, 6 epochs) cut validation false alarms from 43% to 22% and got the drone moving in the forest. It still stalls in the room and corridor. A few hundred episodes, which is fast with your GPU, is the real run.

## How faithful is it?

| Part | Fidelity |
|---|---|
| Cameras | Real geometry (resolution, FOV, baseline, mount, crop). Images are rasterized, not photoreal. |
| StereoDepth | Emulated: integer disparity, jitter, holes on textureless or occluded areas, min depth 0.34 m, max range 15 m. Or real SGBM with `--stereo sgbm`. |
| NN | The same ONNX the blob was compiled from, FP16-rounded, /255 scaling. The blob itself can't run without a MyriadX chip. |
| Flight | Rigid body + thrust/torque with motor lag, drag, wind. Own ArduCopter-like controller, not ArduPilot firmware. |
| MAVLink | Heartbeat, modes, arm, takeoff, land, RTL, SET_POSITION_TARGET (body/local, velocity/position), position, attitude, GPS, battery, status text. |
| Not yet | IMU node in sim_dai, NN archives, RGB detection networks, per-motor model, ArduPilot SITL JSON backend, Gaussian-splat scenes, HIL with the real OAK. |

## Tests
```bat
python -m pytest tests -q        :: 19 tests: worlds, flight, MAVLink session, OAK render, run_dronet pipeline
```
