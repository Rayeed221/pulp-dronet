# Search & rescue in multi-storey buildings

The drone takes off outside a building, flies in through the entrance, and maps every floor in 3D. It climbs the stairwell between floors, finds and confirms victims, and flies home on its battery reserve. The search strategy, meaning where to look next, can be **learned**.

```
 BUILDING FACTORY ── multi-storey apartments/offices, U-stairs, furniture, rubble,
 (world/building.py)  blocked doors, collapsed ceilings, dark/smoke, victims + ground truth
        │
 MuJoCo sim ── drone + OAK-D Lite (camera pitched -12°, LED) + IMU 200 Hz
        │  left image · stereo depth (OAK-like) · IMU
 LOCALISATION (--slam)          gt | simvio (drift + loop closures) | rtabmap (DepthAI v3)
        │  pose
 3-D VOXEL MAP (0.2 m) ──► PLANNER (wavefront over free space, stays 0.6-1.9 m above
        │                    whatever is below → follows staircases, stays under door lintels)
 VICTIM DETECTOR ──► tracks → "investigate from 2 m" → confirmed after repeated sightings
        │
 EXPLORER  SCAN → PLAN → GO → SWEEP … INVESTIGATE … RETURN → LAND
        │  which frontier next?  ← SearchPolicy: ClassicSAR or LearnedSAR (trained)
```

## Quick start
```bat
pip install -r requirements.txt                       :: adds scipy
python training\make_building_sets.py                 :: 60 train / 12 val / 8 test buildings
python -m oaksim world preview worlds\buildings\test\*.yaml
python -m oaksim sar --world worlds\buildings\test\B01_two_storey_flat.yaml --minutes 8 --viewer --preview
```
Results go to `runs\sar_<world>_<time>\`:
- `metrics.json`
- `events.log`
- `map_floor<k>.png`
- `mission_map.png` (green = true path, orange = SLAM estimate, red X = victim, green O = found)
- `video.mp4`, only with `--video`

To make your own building:
```bat
python -m oaksim world new --template building --floors 3 --victims 4 --damage 0.5 --kind office --preview --out worlds\my_office.yaml
```
YAML keys: `floors`, `floor_height`, `building_length`, `building_width`, `building_kind` (apartment/office), `victims`, `damage` (0-1), plus the usual `lighting`, `fog` and `seed`.

## Localisation backends
| `--slam` | What it is | Needs |
|---|---|---|
| `gt` | ground truth (debug / upper bound) | – |
| `simvio` (default) | ground truth plus VIO-like drift: about 1% of distance, yaw random walk, worse when the stereo is blind, partial loop closures on revisits | – |
| `rtabmap` | **DepthAI v3 `RTABMapVIO` → `RTABMapSLAM`**, fed with the simulated rectified image, stereo depth and IMU | real `depthai` (≥3.x) and **an OAK plugged in** |

### RTAB-Map: what I verified and what is still untested
- **Verified on Linux (depthai 3.12.2):**
  - `RTABMapVIO` and `RTABMapSLAM` exist.
  - A host-only pipeline can be built.
  - The nodes' internal `Sync` sub-nodes must be switched to `setRunOnHost(True)`.
  - Without a device, `RTABMapVIO::initialize` crashes inside `DeviceBase::getCalibration`. **So the OAK is required as the calibration source**, even though every image and IMU sample comes from the simulator.
- **The Windows depthai 3.12.2 wheel also contains RTABMapVIO.** It does *not* contain BasaltVIO, so Basalt is not a Windows option.
- **How the bridge (`slam/rtabmap_bridge.py`) works:**
  - It reads your OAK's calibration and overrides, for this session only (`device.setCalibration`, **never flashed**), the CAM_B/CAM_C intrinsics to the simulated pinhole camera, the 7.5 cm baseline, and an identity IMU→CAM_B extrinsic.
  - It sets the base_link→optical local transform from the drone mount.
  - It feeds GRAY8 rect, RAW16 depth and IMU packets.
- **Not yet tested:** the full RTAB-Map loop with a real OAK attached. Run this first:
  ```bat
  python -m oaksim slamcheck            :: OAK-D Lite plugged in; prints pose error vs ground truth
  python -m oaksim sar --world worlds\buildings\test\B01_two_storey_flat.yaml --slam rtabmap --rtabmap-db runs\b01.db
  ```
  The `.db` opens in the RTAB-Map desktop app (3-D map, loop closures). Run these **directly**, not through `oaksim drone`, so `import depthai` gets the real library.

## Learning the search strategy
```bat
pip install -r requirements-train.txt
python training\train_sar_policy.py --episodes 4000          :: fast abstract env, ~0.4 s/episode
python -m oaksim sar --world worlds\buildings\test\B04_four_storey_long.yaml --policy runs\sar_policy\policy.npz
```
- **Why a separate fast environment.** The full sim runs at about real time, but strategy needs thousands of missions. `sar/fastenv.py` uses the *same* buildings, rasterised to a 2-D grid per floor, with ray-cast sensing and stairwell links between floors. The decision is the same one the full explorer makes: which frontier, or which floor, to search next.
- **The policy.** A 64-64 MLP scores each candidate from 10 scale-free features: relative size, relative and absolute cost, floors up/down, outside the building, distance home, time left, same floor, fraction of the current floor already seen, and number of candidates. Inference is numpy, so there's no PyTorch on the drone.
- **Training.** Imitation of the classic rule first, then REINFORCE. Reward: new area seen + 10 per victim found − time. The best checkpoint on the val buildings is saved.

## Results so far (Linux test machine, software rendering)
| Run | Building | Coverage | Victims | Floors | Collisions | Pose RMSE | Home |
|---|---|---|---|---|---|---|---|
| classic, simvio, 7 min | 1 floor | 99.8% | 2/2 | 0 | 322* | 0.22 m | – |
| classic, simvio, 10 min | 2 floors | 63% | 2/3 | 0→1 via stairs | 2 | 0.37 m | yes |

\*Before two fixes (flight-height band; collisions counted as impacts, not contact time). The drone was pressing into a wall.

In the fast env, after a 5-minute training test (20 train buildings, 300 episodes), the learned policy reached 50% coverage and 50% of victims on unseen buildings. The classic rule got 34% and 12.5%. That run is far too short to treat as a result; the full 4,000-episode training is for your PC.

## Not done yet (next steps)
- **YOLO victim detector.** The current `OracleDetector` decides visibility from ground truth, but misses, light, range and pose drift are realistic. Next: export boxes from `det.boxes`, train YOLO, and swap it in.
- **LLM mission layer.** Agent tools `search_floor`, `go_to_stairs`, `mark_victim` and `return_home` on top of this explorer.
- **Descending stairs, smoke-specific behaviour, multi-drone search.**
- **HIL validation** of `--slam rtabmap` with your OAK, then tethered flights in a real stairwell.
