# CLAUDE.md — oakd_sim

MuJoCo drone + OAK-D Lite simulator. Package `oaksim`, CLI `python -m oaksim {check,world,sim,drone,record,eval}`.

- Frames: MuJoCo world/body = FLU (x fwd/north, y LEFT, z up). MAVLink = NED / body FRD. Convert with `oaksim/frames.py`; yaw_ned = -yaw_mj.
- `sim_dai/` is a depthai v3 look-alike; `shim/depthai` makes `import depthai` resolve to it. Keep `run_dronet_oak.build_pipeline()` working unchanged — `tests/test_oaksim.py::TestEndToEnd` guards this.
- FC (`fc/controller.py`) mimics ArduCopter: custom-mode numbers, GUIDED velocity timeout 3 s, velocity targets ignored during takeoff.
- Don't name attributes `_stop`/`_handle` on Thread subclasses (they shadow threading internals) — use `_halt`.
- Worlds: `world/generator.py`; geoms in group 2 are "overhead" and hidden in top-view previews. Object `radius` = horizontal footprint.
- Tests: `MUJOCO_GL=egl python -m pytest tests -q` on headless Linux; nothing needed on Windows.
