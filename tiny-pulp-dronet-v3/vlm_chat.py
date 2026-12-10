#-----------------------------------------------------------------------------#
# File:    vlm_chat.py                                                        #
# Ask Qwen3.5-0.8B questions about what the drone sees.                       #
#                                                                             #
#   python vlm_chat.py --image dataset/testing/.../images/img_0001.jpeg       #
#   python vlm_chat.py --image frame.jpg --question "Is the path clear?"      #
#   python vlm_chat.py --source aideck          # chat about the live stream   #
#-----------------------------------------------------------------------------#

import argparse

from PIL import Image

from vlm.backends import add_backend_args, backend_from_args
from vlm.copilot import VLMCopilot


def main():
    p = argparse.ArgumentParser(description="Chat with Qwen3.5-0.8B about the drone camera")
    p.add_argument("--image", default=None, help="Image to talk about")
    p.add_argument("--source", default=None, help="Live source (aideck[:IP[:PORT]] | webcam): uses the latest frame")
    p.add_argument("--question", default=None, help="Ask one question and exit")
    p.add_argument("--goal", default=None)
    p.add_argument("--dronet", action="store_true", help="Also run PULP-Dronet and give its outputs as context")
    add_backend_args(p)
    args = p.parse_args()

    backend = backend_from_args(args)
    backend.health_check()
    copilot = VLMCopilot(backend, goal=args.goal)
    dronet = None
    if args.dronet:
        from vlm.dronet_runner import DronetRunner
        dronet = DronetRunner()

    live = None
    if args.source:
        from vlm.sources import AIDeckSource, open_source
        live = open_source(args.source)
        if isinstance(live, AIDeckSource):
            live.start()
        else:
            live = iter(live)

    def current_image():
        if args.image:
            return Image.open(args.image)
        if live is not None:
            if hasattr(live, "latest"):
                f = live.latest(wait=3.0)
            else:
                f = next(live, None)
            return f[1] if f else None
        return None

    def answer(q):
        img = current_image()
        if dronet is not None and img is not None:
            steer, coll = dronet.predict(img)
            q = (f"(The on-board CNN predicts steering {steer:+.2f}, + = left, "
                 f"and collision probability {coll:.2f}.)\n" + q)
        return copilot.ask(q, img)

    if args.question:
        print(answer(args.question))
        return
    print("Ask anything about the drone's view (empty line or Ctrl-C to quit).")
    try:
        while True:
            q = input("you> ").strip()
            if not q:
                break
            print("vlm>", answer(q))
    except (KeyboardInterrupt, EOFError):
        pass


if __name__ == "__main__":
    main()
