# CLAUDE.md — oakd_sim

MuJoCo drone + OAK-D Lite simulator. Package `oaksim`, CLI `python -m oaksim {check,world,sim,drone,record,eval}`.

- Frames: MuJoCo world/body = FLU (x fwd/north, y LEFT, z up). MAVLink = NED / body FRD. Convert with `oaksim/frames.py`; yaw_ned = -yaw_mj.
- `sim_dai/` is a depthai v3 look-alike; `shim/depthai` makes `import depthai` resolve to it. Keep `run_dronet_oak.build_pipeline()` working unchanged — `tests/test_oaksim.py::TestEndToEnd` guards this.
- FC (`fc/controller.py`) mimics ArduCopter: custom-mode numbers, GUIDED velocity timeout 3 s, velocity targets ignored during takeoff.
- Don't name attributes `_stop`/`_handle` on Thread subclasses (they shadow threading internals) — use `_halt`.
- Worlds: `world/generator.py`; geoms in group 2 are "overhead" and hidden in top-view previews. Object `radius` = horizontal footprint.
- Tests: `MUJOCO_GL=egl python -m pytest tests -q` on headless Linux; nothing needed on Windows.

## Search & rescue stack (`python -m oaksim sar`)
- `world/building.py`: template "building" (floors, U-stairwell at x 0.3-5.3 / y > corridor, rooms, furniture, victims `victim<id>_*` geoms, damage). GT in `info["building"]`.
- `slam/`: `gt`, `simvio` (drift model), `rtabmap` (real depthai RTABMapVIO->RTABMapSLAM; REQUIRES an OAK attached — RTABMapVIO::initialize reads device calibration, segfaults without one; Sync subnodes must `setRunOnHost(True)`; calibration overridden per session via `device.setCalibration`, never flashed).
- `mapping/voxel.py` 0.2 m log-odds voxels; `sar/planner.py` BFS wavefront (scipy.ndimage) with height-above-surface band so paths follow stairs and stay under lintels.
- `sar/explorer.py` state machine; `SearchPolicy` = ClassicSAR or LearnedSAR (`sar/learned.py`, numpy MLP from `training/train_sar_policy.py`, trained in `sar/fastenv.py`). Features shared via `fastenv.candidate_features` — keep them identical in both envs.
- SAR camera mount is pitched -12 deg (victims on the floor); DroNet tooling uses 0.
