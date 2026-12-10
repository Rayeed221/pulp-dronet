#-----------------------------------------------------------------------------#
# File:    vlm_live.py                                                        #
# Live ground-station co-pilot: PULP-Dronet (reactive CNN) + Qwen3.5-0.8B VLM #
# (semantic understanding: what the drone sees and where it is going).        #
#                                                                             #
#   camera (AI-deck Wi-Fi / webcam / video) ──► PULP-Dronet (steer, coll)     #
#                       │                                   │                 #
#                       └──► Qwen3.5-0.8B (async) ──► fusion ──► Crazyflie    #
#                                                                             #
# Examples:                                                                   #
#   # watch a video, Dronet on the host, VLM on Ollama                        #
#   python vlm_live.py --source my_flight.mp4 --show                          #
#   # real drone: AI-deck stream + on-board CNN read over the radio, VLM      #
#   # only monitors                                                           #
#   python vlm_live.py --source aideck:192.168.4.1:5000 --dronet drone \      #
#          --control monitor --show                                           #
#   # real drone, VLM co-pilot with the patched firmware, with a goal         #
#   python vlm_live.py --source aideck --dronet drone --control fusion \      #
#          --goal "the red door at the end of the corridor" --show            #
#-----------------------------------------------------------------------------#

import argparse
import json
import os
import sys
import threading
import time

from vlm.backends import add_backend_args, backend_from_args
from vlm.copilot import VLMCopilot
from vlm.fusion import DronetVLMFusion, FusionConfig
from vlm.sources import AIDeckSource, open_source


def create_parser():
    p = argparse.ArgumentParser(description="PULP-Dronet + Qwen3.5-0.8B live co-pilot")
    p.add_argument("--source", default="aideck",
                   help="aideck[:IP[:PORT]] | webcam[:IDX] | video file | image folder | dataset:PATH")
    p.add_argument("--dronet", default="host", choices=["host", "drone", "none"],
                   help="host: run the CNN in PyTorch here; drone: read the on-board CNN over the radio")
    p.add_argument("--dronet_preset", default="pulp", choices=["pulp", "tiny"])
    p.add_argument("--dronet_weights", default=None)
    p.add_argument("--control", default="none", choices=["none", "monitor", "supervisor", "fusion"],
                   help="none: no radio; monitor: read only; supervisor: VLM scales max speed (original firmware); "
                        "fusion: speed scale + yaw bias (patched firmware, param group VLM)")
    p.add_argument("--uri", default="radio://0/80/2M/E7E7E7E7E7")
    p.add_argument("--goal", default=None, help='Mission goal in natural language, e.g. "the exit door"')
    p.add_argument("--vlm_mode", default="navigate", choices=["navigate", "describe", "explain"])
    p.add_argument("--vlm_hz", type=float, default=2.0, help="Max VLM requests per second")
    p.add_argument("--summary_every", type=int, default=10, help="Trip summary every N VLM answers (0=off)")
    p.add_argument("--context", action="store_true",
                   help="Give the previous VLM description as context (small models may copy it)")
    p.add_argument("--max_forward", type=float, default=0.5)
    p.add_argument("--max_age", type=float, default=3.0, help="Ignore VLM answers older than this [s]")
    p.add_argument("--show", action="store_true", help="Show the OpenCV window")
    p.add_argument("--save_video", default=None, help="Save the visualization to this .mp4")
    p.add_argument("--log", default=None, help="Write every VLM answer + command to this .jsonl")
    p.add_argument("--every_n", type=int, default=1, help="Use one frame every N (video/folder)")
    p.add_argument("--realtime", action="store_true",
                   help="For video/folder sources: do not wait for the VLM (like a real flight)")
    add_backend_args(p)
    return p


def stdin_questions(copilot, stop_evt):
    """Type a question in the terminal while the drone flies: the VLM answers about the current view."""
    print("\n[VLM] Type a question and press Enter (e.g. 'what is in front of you?'). "
          "Commands: /summary, /quit\n")
    while not stop_evt.is_set():
        try:
            q = sys.stdin.readline()
        except Exception:
            break
        if not q:
            break
        q = q.strip()
        if not q:
            continue
        if q == "/quit":
            stop_evt.set()
            break
        if q == "/summary":
            print("[VLM] Trip:", copilot.summarize_trip())
            continue
        print("[VLM] ...")
        print("[VLM]", copilot.ask(q))


def main():
    args = create_parser().parse_args()

    backend = backend_from_args(args)
    print("[VLM] backend:", backend)
    backend.health_check()

    dronet = None
    if args.dronet == "host":
        from vlm.dronet_runner import DronetRunner
        dronet = DronetRunner(args.dronet_preset, args.dronet_weights)
        print("[Dronet] running on the host:", dronet.name)

    link = None
    if args.control != "none":
        from vlm.crazyflie_link import CrazyflieLink
        mode = "monitor" if args.control == "monitor" else args.control
        link = CrazyflieLink(args.uri, base_max_forward=args.max_forward, mode=mode)
    elif args.dronet == "drone":
        print("--dronet drone needs the radio: use --control monitor|supervisor|fusion")
        return

    copilot = VLMCopilot(backend, goal=args.goal, mode=args.vlm_mode, summary_every=args.summary_every,
                          use_context=args.context).start()
    fusion = DronetVLMFusion(FusionConfig(max_forward=args.max_forward, max_age_s=args.max_age))

    source = open_source(args.source, every_n=args.every_n)
    live = isinstance(source, AIDeckSource) or args.source.startswith("webcam") or args.realtime

    stop_evt = threading.Event()
    threading.Thread(target=stdin_questions, args=(copilot, stop_evt), daemon=True).start()

    writer, log_f = None, None
    if args.log:
        log_f = open(args.log, "a")
    if args.show or args.save_video:
        import cv2
        from vlm.overlay import render

    last_submit, last_logged, last_send = 0.0, None, 0.0
    fps_t, fps_n, fps = time.time(), 0, 0.0
    try:
        for t, img, name in source:
            if stop_evt.is_set():
                break
            # 1) reactive CNN
            if dronet is not None:
                steer, coll = dronet.predict(img)
            elif link is not None:
                steer, coll = link.cnn_outputs()
            else:
                steer, coll = None, None

            # 2) VLM (asynchronous, rate limited, always on the latest frame)
            now = time.time()
            if now - last_submit >= 1.0 / max(args.vlm_hz, 1e-3):
                copilot.submit(img, steer, coll)
                last_submit = now
                if not live:  # offline video: wait for the answer so that every analyzed frame gets one
                    n0 = copilot.n_done
                    while copilot.n_done == n0 and not copilot.last_error:
                        time.sleep(0.02)
            scene, scene_t = copilot.latest()

            # 3) fusion + command to the drone
            cmd = None
            if steer is not None:
                cmd = fusion.fuse(steer, coll, scene, scene_t, now=time.time() if live else scene_t)
                if link is not None and (time.time() - last_send) > 0.2:  # 5 Hz heartbeat
                    link.send(cmd.yaw_bias, cmd.speed_scale, cmd.land)
                    last_send = time.time()

            # 4) logging
            if log_f and scene is not None and scene is not last_logged:
                rec = {"t": scene_t, "frame": name, "steer": steer, "coll": coll, "vlm": scene.to_dict(),
                       "command": cmd.to_dict() if cmd else None, "trip_summary": copilot.memory.summary}
                log_f.write(json.dumps(rec) + "\n"); log_f.flush()
                last_logged = scene
                print(f"[VLM {scene.latency_s:.1f}s] {scene.short()}")

            # 5) visualization
            fps_n += 1
            if time.time() - fps_t > 1.0:
                fps, fps_n, fps_t = fps_n / (time.time() - fps_t), 0, time.time()
            if args.show or args.save_video:
                status = f"{fps:.1f} fps | VLM answers: {copilot.n_done} | {copilot.last_error[:40]}"
                vis = render(img, steer, coll, scene, cmd, copilot.memory.summary, status, args.goal)
                if args.save_video:
                    if writer is None:
                        writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), 10,
                                                 (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
                if args.show:
                    cv2.imshow("PULP-Dronet + VLM", vis)
                    k = cv2.waitKey(1) & 0xFF
                    if k == ord("q"):
                        break
                    if k == ord("t") and link:
                        link.takeoff()
                    if k == ord("l") and link:
                        link.land()
                    if k == ord("s"):
                        print("[VLM] Trip:", copilot.summarize_trip())
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        copilot.stop()
        if link:
            link.close()
        if writer is not None:
            writer.release()
        if log_f:
            log_f.close()
        if isinstance(source, AIDeckSource):
            source.stop()
        if copilot.memory.obs:
            try:
                print("\n[VLM] Final trip summary:", copilot.summarize_trip())
            except Exception:
                pass


if __name__ == "__main__":
    main()
