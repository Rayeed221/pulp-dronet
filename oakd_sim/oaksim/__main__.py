"""
oaksim - drone + OAK-D Lite simulator (Windows / Linux, MuJoCo).

    python -m oaksim check                                   # verify install + rendering
    python -m oaksim world new --template room --seed 3 --out worlds/my_room.yaml
    python -m oaksim world random --count 20 --out-dir worlds/generated
    python -m oaksim world prompt "a dark warehouse with 3 narrow aisles" --out worlds/wh.yaml
    python -m oaksim world preview worlds/room.yaml
    python -m oaksim sim --world worlds/room.yaml --viewer --preview --takeoff 1.2
    python -m oaksim drone -- python ..\\tiny-pulp-dronet-v3\\oak_d_lite_dronet\\run_dronet_oak.py --mavlink
    python -m oaksim record --out data/sim_ds --episodes 20
    python -m oaksim eval worlds/*.yaml --seeds 3 --controller dronet
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _cmd_check(a):
    import platform
    print(f"Python      {sys.version.split()[0]} on {platform.system()} {platform.release()}")
    ok = True
    for mod in ("mujoco", "numpy", "cv2", "onnxruntime", "pymavlink", "yaml"):
        try:
            m = __import__(mod)
            print(f"  {mod:12s} {getattr(m, '__version__', 'ok')}")
        except ImportError as e:
            ok = False
            print(f"  {mod:12s} MISSING  ({e})  -> pip install -r requirements.txt")
    if not ok:
        return 1
    import time
    from .sim.core import SimCore
    from .world.generator import Scenario
    t0 = time.time()
    core = SimCore.from_scenario(Scenario(template="room", seed=1))
    core.fc.set_mode("GUIDED"); core.fc.arm(True); core.fc.takeoff(1.0, core.pos)
    core.step(3.0)
    t1 = time.time()
    for _ in range(10):
        b = core.oak.capture()
    t2 = time.time()
    print(f"  physics     3 s of flight in {t1-t0:.2f} s, altitude {core.pos[2]:.2f} m")
    print(f"  rendering   {(t2-t1)/10*1000:.0f} ms per OAK frame (left+right+depth)"
          f"  -> max ~{10/(t2-t1):.0f} fps")
    from .tools.dronet import find_dronet_onnx
    try:
        print(f"  DroNet ONNX {find_dronet_onnx()}")
    except FileNotFoundError as e:
        print(f"  DroNet ONNX not found ({e})")
    print("All good." if core.pos[2] > 0.8 else "WARNING: takeoff test failed")
    return 0


def _cmd_world(a):
    from .world.generator import Scenario, random_scenario
    from .world.tools import preview, scenario_from_prompt
    if a.action == "new":
        sc = Scenario(name=a.name or f"{a.template}_{a.seed}", template=a.template, seed=a.seed,
                      size=(a.size[0], a.size[1]), height=a.height, obstacle_count=a.obstacles,
                      lighting=a.lighting, fog=a.fog, textures=not a.no_textures)
        if a.template == "building":
            sc.floors, sc.victims, sc.damage = a.floors, a.victims, a.damage
            sc.building_kind, sc.building_length, sc.building_width = a.kind, a.length, a.width
        sc.validate()
        out = Path(a.out or f"worlds/{sc.name}.yaml")
        out.parent.mkdir(parents=True, exist_ok=True)
        sc.save(out)
        print(f"saved {out}")
        if a.preview:
            print(f"preview {preview(sc, out.with_suffix('.png'), out.parent)}")
    elif a.action == "random":
        od = Path(a.out_dir)
        od.mkdir(parents=True, exist_ok=True)
        import random
        r = random.Random(a.seed)
        for i in range(a.count):
            sc = random_scenario(a.template, seed=r.randint(0, 10**6))
            p = od / f"{i:03d}_{sc.name}.yaml"
            sc.save(p)
            if a.preview:
                preview(sc, p.with_suffix(".png"))
            print(f"saved {p}")
    elif a.action == "prompt":
        sc = scenario_from_prompt(" ".join(a.text), model=a.model, host=a.ollama_host)
        out = Path(a.out or f"worlds/{sc.name}.yaml")
        out.parent.mkdir(parents=True, exist_ok=True)
        sc.save(out)
        print(f"saved {out}  ({sc.template}, {sc.obstacle_count} obstacles, {len(sc.objects)} extra objects)")
        print(f"preview {preview(sc, out.with_suffix('.png'), out.parent)}")
    elif a.action == "preview":
        for w in a.files:
            sc = Scenario.load(w)
            print(f"preview {preview(sc, Path(w).with_suffix('.png'), Path(w).resolve().parent)}")
    return 0


def _cmd_sim(a):
    from .sim.runner import run_sim
    run_sim(Path(a.world), viewer=a.viewer, preview=a.preview, takeoff=a.takeoff,
            gcs_port=a.gcs_port, companion_port=a.companion_port, oak_port=a.oak_port,
            wind=a.wind, duration=a.duration, rgb=a.rgb, log_path=a.log, bind=a.bind)
    return 0


def _cmd_drone(a):
    """Run any command as 'the companion computer': `import depthai` -> simulated OAK."""
    cmd = a.command
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("usage: python -m oaksim drone -- python your_script.py [args]")
        return 2
    if cmd[0] in ("python", "python3", "py"):
        cmd[0] = sys.executable
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "shim"), str(ROOT)] +
                                        ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env.setdefault("OAKSIM_DEVICE", f"127.0.0.1:{a.oak_port}")
    env.setdefault("PYTHONUTF8", "1")
    if a.stereo:
        env["OAKSIM_STEREO"] = a.stereo
    if a.nn_latency_ms:
        env["OAKSIM_NN_LATENCY_MS"] = str(a.nn_latency_ms)
    print(f"[oaksim] companion: {' '.join(cmd)}\n[oaksim] depthai -> simulated OAK-D Lite "
          f"at {env['OAKSIM_DEVICE']}")
    try:
        return subprocess.call(cmd, env=env, cwd=a.cwd)
    except KeyboardInterrupt:
        return 130


def _cmd_record(a):
    from .tools.record import record
    worlds = []
    for pat in a.worlds or []:
        worlds += sorted(glob.glob(pat)) or [pat]
    record(Path(a.out), episodes=a.episodes, seconds=a.seconds, hz=a.hz,
           templates=a.templates, seed=a.seed, preview=a.preview, worlds=worlds,
           policy=a.policy, beta=a.beta)
    return 0


def _cmd_eval(a):
    from .tools.evaluate import suite
    files = []
    for pat in a.worlds:
        files += [Path(p) for p in glob.glob(pat)] or [Path(pat)]
    suite(files, seeds=a.seeds, controller=a.controller, seconds=a.seconds,
          onnx=Path(a.onnx) if a.onnx else None, out=Path(a.out) if a.out else None, wind=a.wind)
    return 0


def _cmd_sar(a):
    from .sar.mission import run_sar
    run_sar(Path(a.world), slam=a.slam, minutes=a.minutes, out=Path(a.out) if a.out else None,
            perception_hz=a.perception_hz, seed=a.seed, viewer=a.viewer, video=a.video,
            preview=a.preview, rtabmap_db=a.rtabmap_db, cam_pitch_deg=a.cam_pitch, policy=a.policy)
    return 0


def _cmd_slamcheck(a):
    from .slam.check import check
    return check(seconds=a.seconds, variants=a.imu)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="oaksim", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="verify the installation").set_defaults(fn=_cmd_check)

    w = sub.add_parser("world", help="create / preview 3D worlds")
    wsub = w.add_subparsers(dest="action", required=True)
    wn = wsub.add_parser("new")
    wn.add_argument("--template", default="room",
                    choices=["empty", "room", "corridor", "forest", "warehouse", "dhaka_alley", "building"])
    wn.add_argument("--floors", type=int, default=3, help="building only")
    wn.add_argument("--victims", type=int, default=3, help="building only")
    wn.add_argument("--damage", type=float, default=0.3, help="building only, 0-1")
    wn.add_argument("--kind", default="apartment", choices=["apartment", "office"], help="building only")
    wn.add_argument("--length", type=float, default=20.0, help="building only (m)")
    wn.add_argument("--width", type=float, default=10.0, help="building only (m)")
    wn.add_argument("--seed", type=int, default=0)
    wn.add_argument("--name")
    wn.add_argument("--size", type=float, nargs=2, default=(10.0, 10.0))
    wn.add_argument("--height", type=float, default=3.0)
    wn.add_argument("--obstacles", type=int, default=6)
    wn.add_argument("--lighting", default="random", choices=["random", "bright", "dim", "dark"])
    wn.add_argument("--fog", action="store_true")
    wn.add_argument("--no-textures", action="store_true")
    wn.add_argument("--out")
    wn.add_argument("--preview", action="store_true")
    wr = wsub.add_parser("random")
    wr.add_argument("--count", type=int, default=10)
    wr.add_argument("--template", default=None)
    wr.add_argument("--seed", type=int, default=0)
    wr.add_argument("--out-dir", default="worlds/generated")
    wr.add_argument("--preview", action="store_true")
    wp = wsub.add_parser("prompt", help="describe a world in plain language (local Ollama)")
    wp.add_argument("text", nargs="+")
    wp.add_argument("--model", default="qwen3.5:latest")
    wp.add_argument("--ollama-host", default="http://localhost:11434")
    wp.add_argument("--out")
    wv = wsub.add_parser("preview")
    wv.add_argument("files", nargs="+")
    w.set_defaults(fn=_cmd_world)

    s = sub.add_parser("sim", help="run the simulator (physics + FC + MAVLink + virtual OAK)")
    s.add_argument("--world", default=str(ROOT / "worlds" / "room.yaml"))
    s.add_argument("--viewer", action="store_true", help="MuJoCo 3D window")
    s.add_argument("--preview", action="store_true", help="OpenCV window: OAK left/right/depth")
    s.add_argument("--takeoff", type=float, default=None,
                   help="act as the pilot: arm in GUIDED and take off to this altitude")
    s.add_argument("--gcs-port", type=int, default=5760)
    s.add_argument("--companion-port", type=int, default=5763)
    s.add_argument("--oak-port", type=int, default=7600)
    s.add_argument("--wind", type=float, default=0.0, help="gust strength (m/s/sqrt(s)), e.g. 0.5")
    s.add_argument("--rgb", action="store_true", help="also render the RGB camera")
    s.add_argument("--duration", type=float, default=None)
    s.add_argument("--log", default=None)
    s.add_argument("--bind", default="127.0.0.1",
                   help="0.0.0.0 lets a real Raspberry Pi on your LAN act as the companion computer")
    s.set_defaults(fn=_cmd_sim)

    d = sub.add_parser("drone", help="run your code as the companion computer")
    d.add_argument("--oak-port", type=int, default=7600)
    d.add_argument("--stereo", choices=["emulated", "sgbm"], default=None)
    d.add_argument("--nn-latency-ms", type=float, default=0)
    d.add_argument("--cwd", default=None)
    d.add_argument("command", nargs=argparse.REMAINDER)
    d.set_defaults(fn=_cmd_drone)

    r = sub.add_parser("record", help="record an auto-labelled DroNet dataset")
    r.add_argument("--out", default="data/sim_dataset")
    r.add_argument("--episodes", type=int, default=10)
    r.add_argument("--seconds", type=float, default=40)
    r.add_argument("--hz", type=float, default=10)
    r.add_argument("--templates", nargs="*", default=None)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--preview", action="store_true")
    r.add_argument("--worlds", nargs="*", default=None, help="world YAMLs/globs to cycle through")
    r.add_argument("--policy", default=None, help="DroNet ONNX for DAgger rounds")
    r.add_argument("--beta", type=float, default=0.5, help="DAgger: prob. the expert flies a step")
    r.set_defaults(fn=_cmd_record)

    e = sub.add_parser("eval", help="closed-loop test suite for the DroNet controller")
    e.add_argument("worlds", nargs="+")
    e.add_argument("--seeds", type=int, default=1)
    e.add_argument("--controller", default="dronet",
                   choices=["dronet", "dronet_turn", "dronet_cnn", "depth_only"])
    e.add_argument("--seconds", type=float, default=60)
    e.add_argument("--onnx", default=None)
    e.add_argument("--wind", type=float, default=0.0)
    e.add_argument("--out", default=None)
    e.set_defaults(fn=_cmd_eval)

    q = sub.add_parser("sar", help="search-and-rescue mission in a building (mapping + exploration)")
    q.add_argument("--world", required=True)
    q.add_argument("--slam", default="simvio", choices=["gt", "simvio", "rtabmap"],
                   help="rtabmap = DepthAI v3 RTABMapVIO+RTABMapSLAM (needs an OAK plugged in)")
    q.add_argument("--minutes", type=float, default=8.0, help="mission time budget")
    q.add_argument("--out", default=None)
    q.add_argument("--perception-hz", type=float, default=5.0)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--cam-pitch", type=float, default=-12.0, help="OAK mount pitch (deg, - = down)")
    q.add_argument("--viewer", action="store_true")
    q.add_argument("--video", action="store_true")
    q.add_argument("--preview", action="store_true", help="live map + camera windows")
    q.add_argument("--rtabmap-db", default=None, help="save the RTAB-Map database here")
    q.add_argument("--policy", default=None, help="learned search policy (.npz from train_sar_policy.py)")
    q.set_defaults(fn=_cmd_sar)

    c = sub.add_parser("slamcheck", help="test DepthAI RTABMapVIO/SLAM with simulated frames (OAK needed)")
    c.add_argument("--seconds", type=float, default=25)
    c.add_argument("--imu", default="all",
                   help="IMU frame(s) to try: all (=calib,none) | calib | optical | none | body_flu | body_frd")
    c.set_defaults(fn=_cmd_slamcheck)

    a = ap.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
