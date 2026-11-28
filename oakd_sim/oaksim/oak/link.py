"""
Virtual USB link between the simulated OAK-D Lite (in the simulator process)
and the companion-computer code (any other process using sim_dai / depthai).

Wire format per message:  4-byte big-endian header length | JSON header | raw arrays
header = {"seq", "t", "imu", "arrays": [{"name", "dtype", "shape", "nbytes"}]}

The simulator publishes the newest FrameBundle; each client gets the latest
frame only (frames are dropped if the client is slow - like a non-blocking
XLink queue).
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
from typing import Optional

import numpy as np

from .camera import FrameBundle

DEFAULT_PORT = 7600


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ConnectionError("OAK link closed")
        buf.extend(chunk)
    return bytes(buf)


def send_bundle(sock: socket.socket, b: FrameBundle) -> None:
    arrays = {"left": b.left, "right": b.right,
              "gt_depth_mm": np.clip(b.gt_depth * 1000.0, 0, 65535).astype(np.uint16)}
    if b.rgb is not None:
        arrays["rgb"] = b.rgb
    meta = [{"name": k, "dtype": str(v.dtype), "shape": list(v.shape), "nbytes": int(v.nbytes)}
            for k, v in arrays.items()]
    head = json.dumps({"seq": b.seq, "t": b.t, "imu": b.imu, "arrays": meta}).encode()
    sock.sendall(struct.pack(">I", len(head)) + head + b"".join(
        np.ascontiguousarray(v).tobytes() for v in arrays.values()))


def recv_bundle(sock: socket.socket) -> dict:
    n = struct.unpack(">I", _recv_exact(sock, 4))[0]
    head = json.loads(_recv_exact(sock, n))
    out = {"seq": head["seq"], "t": head["t"], "imu": head.get("imu", {})}
    for a in head["arrays"]:
        raw = _recv_exact(sock, a["nbytes"])
        out[a["name"]] = np.frombuffer(raw, dtype=a["dtype"]).reshape(a["shape"])
    return out


class OakDeviceServer(threading.Thread):
    """Runs in the simulator. Call publish(bundle) whenever a new frame is rendered."""

    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT, log=print):
        super().__init__(daemon=True, name="oak-link")
        self.host, self.port, self.log = host, port, log
        self._cv = threading.Condition()
        self._latest: Optional[FrameBundle] = None
        self._halt = threading.Event()
        self.want_rgb = False
        self.clients = 0
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind((host, port))
        self.srv.listen(4)
        self.srv.settimeout(0.5)

    def publish(self, b: FrameBundle) -> None:
        with self._cv:
            self._latest = b
            self._cv.notify_all()

    def stop(self) -> None:
        self._halt.set()
        try:
            self.srv.close()
        except OSError:
            pass

    def _serve(self, conn: socket.socket, addr) -> None:
        self.clients += 1
        last = -1
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(5.0)
            hello = json.loads(_recv_exact(conn, struct.unpack(">I", _recv_exact(conn, 4))[0]))
            self.want_rgb = self.want_rgb or bool(hello.get("rgb"))
            self.log(f"[oak] companion connected from {addr[0]}:{addr[1]} "
                     f"(client={hello.get('client', '?')})")
            while not self._halt.is_set():
                with self._cv:
                    self._cv.wait_for(lambda: self._latest is not None and self._latest.seq != last
                                      or self._halt.is_set(), timeout=1.0)
                    b = self._latest
                if b is None or b.seq == last:
                    continue
                send_bundle(conn, b)
                last = b.seq
        except (ConnectionError, OSError, ValueError) as exc:
            self.log(f"[oak] companion disconnected ({exc.__class__.__name__})")
        finally:
            self.clients -= 1
            conn.close()

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                conn, addr = self.srv.accept()
            except (socket.timeout, OSError):
                continue
            threading.Thread(target=self._serve, args=(conn, addr), daemon=True).start()


class OakLinkClient:
    """Used by sim_dai inside the companion process."""

    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT, rgb: bool = False,
                 client: str = "sim_dai", connect_timeout: float = 15.0):
        t0 = time.time()
        while True:
            try:
                self.sock = socket.create_connection((host, port), timeout=2.0)
                break
            except OSError:
                if time.time() - t0 > connect_timeout:
                    raise ConnectionError(
                        f"cannot reach the simulated OAK-D Lite at {host}:{port}. "
                        "Start the simulator first:  python -m oaksim sim --world worlds/room.yaml")
                time.sleep(0.5)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(None)
        hello = json.dumps({"rgb": rgb, "client": client}).encode()
        self.sock.sendall(struct.pack(">I", len(hello)) + hello)

    def recv(self) -> dict:
        return recv_bundle(self.sock)

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass
