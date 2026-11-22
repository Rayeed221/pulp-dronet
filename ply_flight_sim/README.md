# ply_flight_sim — fly a drone inside any `.ply`, drop obstacles into its view, watch it avoid them

Load a point cloud or mesh (`.ply`), fly a simulated drone through it with the keyboard, then let the
autopilot fly from A to B. At any moment you can **insert obstacle models into the drone's point of
view**; they appear in its camera/depth image and the autopilot steers around them.

```
pip install -r requirements.txt
python make_demo_ply.py demo_hall.ply          # optional: a 30x16x4.5 m demo hall
python fly_ply.py demo_hall.ply --start -13 0 1.5 --goal 13 0 1.5
```

Two windows open: **Drone POV** (RGB | depth, with HUD) and **Map** (top-down slice, path, goal, obstacles).

## Using your own scan

```
python fly_ply.py my_scan.ply --up-axis y --scale 0.01        # prints the scene bounds on load
python fly_ply.py my_scan.ply --start 2 1 1.5 --goal 10 4 1.5  # coordinates are metres, Z up, XY centred
```

* `--up-axis z|y|-y|-z`: which file axis points up (photogrammetry/COLMAP output is often `-y`).
* `--scale`: file units → metres (e.g. `0.001` for mm).
* `--voxel` (default 0.05 m) / `--max-points`: downsampling. Raise `--voxel` for huge clouds or slow PCs.
* Supports ASCII and binary (LE/BE) PLY, with or without colors; meshes (tri/quad faces) are
  surface-sampled into points. Clouds without colors are shaded by height.
* If you don't pass `--start`, a free spot is picked automatically.

## Controls

| key | action |
|---|---|
| W / S, A / D, R / F | forward/back, strafe left/right, up/down |
| Q / E, I / K | yaw left/right, camera pitch up/down |
| **SPACE** | autopilot on/off (needs a goal) |
| **G** | set goal where the crosshair points; or **click on the Map** window to set a goal at the current altitude |
| B | goal = start point (fly back) |
| 1–6 | pick obstacle: box, wall, pole, sphere, person, custom `.ply` |
| **O** | **insert the selected obstacle in front of the drone** (placed on the floor under that spot) |
| U / C | undo last / clear all obstacles |
| [ / ] | obstacle insertion distance −/+ 0.5 m |
| V, P, ESC | toggle depth panel, screenshot, quit |

Any manual flight key takes control back from the autopilot. Insert obstacles *while it is flying* —
that is the point.

Custom obstacle model: `--obstacle-ply chair.ply --obstacle-size 1.2` then press **6** and **O**
(rescaled so its largest extent is `--obstacle-size` metres). `--obstacle-size` also overrides the
size of the built-in models.

## Headless / scripted runs

```
python fly_ply.py scene.ply --headless --start 0 0 1.5 --goal 20 5 1.5 --goal 5 -8 1.5 \
       --insert 4:wall:4 --insert 9:person:4 --insert 12:custom:3 --obstacle-ply chair.ply \
       --record flight.mp4 --save-map map.png --log traj.csv
```

`--insert T:KIND[:DIST]` drops an obstacle `DIST` m ahead of the drone at sim-time `T` s. Several
`--goal`s are flown in order. The run prints a summary (collisions, min clearance, goal reached) and
exits non-zero on a collision or a missed goal, so it can be used as a regression test.

## How it works

* `ply_io.py` – dependency-free PLY reader/writer. `scene.py` – downsampling, KD-tree, obstacle
  insertion, and a numpy z-buffer point-splat renderer producing RGB + metric depth from the drone camera
  (default 320×240, 73° HFOV like the OAK-D Lite mono cameras, 12 m range).
* `avoidance.py` – the autopilot sees **only the depth image** (never the map, never the obstacle list):
  it inflates every depth band by the drone radius + margin to get a per-ray free distance, picks the
  ray closest to the goal direction that is free for at least the stopping distance, and flies along
  it (slowing down and yawing toward it). If progress stalls for ~8 s it side-steps for a few seconds.
  Because obstacles are just more points in the scene, anything you insert is avoided exactly like the scan.
* `drone.py` – velocity-command kinematics with lag/acceleration limits. Ground-truth contact against the
  point cloud counts as a collision (the drone slides along the surface and is pushed back out).
* Collisions use the points only: a scan with holes has holes for the drone too.

## Limits (be aware)

* Reactive local planner, no global map: a long wall or cul-de-sac between A and B can take several
  side-step attempts, and very concave traps may not be escaped.
* Field of view is 73°; things beside/behind the drone are unseen (it yaws toward where it wants to go).
  Obstacles inserted closer than its stopping distance (~1.3 m at full speed) cannot be avoided.
* Point-splat rendering is for sensing/visualisation, not photorealism; thin features smaller than
  `--voxel` can vanish. Speed on a laptop is roughly 10–30 fps; lower `--width/--height` or raise `--voxel`
  if it lags (physics uses a fixed 1/`--fps` step, so slow rendering = slow motion, not different behaviour).
* The autopilot here is classical depth-based avoidance. The Tiny-PULP-DroNet CNN in this repo is not
  wired in; the rendered frames (`Sim.rgb`, `Sim.depth`) are the natural place to plug it in
  (e.g. render the 200×200 grayscale crop it expects) if you want to compare it against this baseline.
