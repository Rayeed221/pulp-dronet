#-----------------------------------------------------------------------------#
# File:    vlm/sources.py                                                     #
# Frame sources for the VLM pipeline. All sources yield (timestamp, PIL img,  #
# name).                                                                      #
#   - AIDeckSource  : live JPEG stream from the AI-deck over Wi-Fi (TCP)      #
#   - VideoSource   : webcam index or video file (OpenCV)                     #
#   - FolderSource  : a folder (recursive) or a single image file             #
#   - DatasetSource : PULP-Dronet v3 dataset acquisitions (with labels)       #
#-----------------------------------------------------------------------------#

from __future__ import annotations

import glob
import io
import os
import socket
import threading
import time
from typing import Iterator, Optional, Tuple

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".pgm", ".ppm")

Frame = Tuple[float, Image.Image, str]


class AIDeckSource:
    """Receive JPEG frames streamed by the AI-deck (GAP8 + NINA Wi-Fi module).

    Works with the Wi-Fi JPEG streamer of the dataset collection framework
    (dataset_collection_framework/GAP8_streamer, port 5000) and with the
    PULP-Dronet GAP8 app compiled with `#define JPEG_STREAMER 1`.
    The TCP byte stream is split on the JPEG start-of-image marker (FF D8):
    trailing bytes after the end-of-image marker (e.g. timestamps) are ignored.

    A background thread always keeps only the LATEST frame: the VLM is slow and
    must never work on an old, queued frame.
    """

    SOI = b"\xff\xd8"

    def __init__(self, ip: str = "192.168.4.1", port: int = 5000, timeout: float = 5.0):
        self.ip, self.port, self.timeout = ip, port, timeout
        self._latest: Optional[Frame] = None
        self._lock = threading.Lock()
        self._new = threading.Event()
        self._run = False
        self._sock = None
        self._thread = None
        self.frames_received = 0

    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.settimeout(self.timeout)
        print(f"[AI-deck] connecting to {self.ip}:{self.port} ...")
        self._sock.connect((self.ip, self.port))
        print("[AI-deck] connected")
        self._run = True
        self._thread = threading.Thread(target=self._rx_loop, daemon=True)
        self._thread.start()
        return self

    def _rx_loop(self):
        buf = bytearray()
        while self._run:
            try:
                chunk = self._sock.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            first = buf.find(self.SOI)
            if first < 0:
                buf = buf[-1:]
                continue
            second = buf.find(self.SOI, first + 2)
            while second >= 0:
                self._decode(bytes(buf[first:second]))
                del buf[:second]
                first = 0
                second = buf.find(self.SOI, 2)
        self._run = False

    def _decode(self, data: bytes):
        try:
            img = Image.open(io.BytesIO(data), formats=["JPEG"])
            img.load()
        except Exception:
            return
        self.frames_received += 1
        with self._lock:
            self._latest = (time.time(), img, f"aideck_{self.frames_received:06d}")
        self._new.set()

    def latest(self, wait: float = 1.0) -> Optional[Frame]:
        self._new.wait(wait)
        self._new.clear()
        with self._lock:
            return self._latest

    @property
    def alive(self):
        return self._run

    def stop(self):
        self._run = False
        try:
            self._sock.close()
        except Exception:
            pass

    def __iter__(self) -> Iterator[Frame]:
        if not self._run:
            self.start()
        last = None
        while self._run:
            f = self.latest()
            if f is not None and f is not last:
                last = f
                yield f


class VideoSource:
    """Webcam (integer index) or video file, via OpenCV."""

    def __init__(self, src, every_n: int = 1, grayscale: bool = True):
        self.src = int(src) if str(src).isdigit() else src
        self.every_n = max(1, every_n)
        self.grayscale = grayscale  # emulate the Himax grayscale camera

    def __iter__(self) -> Iterator[Frame]:
        import cv2
        cap = cv2.VideoCapture(self.src)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source {self.src}")
        i = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                i += 1
                if (i - 1) % self.every_n:
                    continue
                if self.grayscale:
                    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                else:
                    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                yield time.time(), img, f"frame_{i:06d}"
        finally:
            cap.release()


class FolderSource:
    """All images in a folder (recursive, sorted), or a single image."""

    def __init__(self, path: str, every_n: int = 1, limit: Optional[int] = None):
        if os.path.isfile(path):
            self.files = [path]
        else:
            self.files = sorted(f for f in glob.glob(os.path.join(path, "**", "*"), recursive=True)
                                if f.lower().endswith(IMG_EXT))
        self.files = self.files[::max(1, every_n)]
        if limit:
            self.files = self.files[:limit]

    def __len__(self):
        return len(self.files)

    def __iter__(self) -> Iterator[Frame]:
        for f in self.files:
            with open(f, "rb") as fh:
                img = Image.open(fh)
                img.load()
            yield time.time(), img, f


class DatasetSource:
    """PULP-Dronet v3 dataset (acquisition folders with labels_partitioned.csv).

    Yields frames and exposes the labels through `self.labels[filename]`
    = (yaw_rate normalized to [-1, 1], collision 0/1).
    """

    def __init__(self, path: str, partition: Optional[str] = "test", every_n: int = 1,
                 limit: Optional[int] = None):
        import pandas as pd
        self.items = []
        self.labels = {}
        csvs = sorted(glob.glob(os.path.join(path, "**", "labels_partitioned.csv"), recursive=True))
        if not csvs:
            raise RuntimeError(f"No 'labels_partitioned.csv' found under {path}")
        for csv in csvs:
            acq = os.path.dirname(csv)
            df = pd.read_csv(csv)
            if partition and "partition" in df.columns:
                df = df[df["partition"] == partition]
            for _, row in df.iterrows():
                f = os.path.join(acq, "images", row["filename"])
                self.items.append(f)
                self.labels[f] = (float(row.get("label_yaw_rate", 0.0)) / 90.0,
                                  int(row.get("label_collision", 0)))
        self.items = self.items[::max(1, every_n)]
        if limit:
            self.items = self.items[:limit]

    def __len__(self):
        return len(self.items)

    def __iter__(self) -> Iterator[Frame]:
        for f in self.items:
            with open(f, "rb") as fh:
                img = Image.open(fh)
                img.load()
            yield time.time(), img, f


def open_source(spec: str, every_n: int = 1, limit: Optional[int] = None, partition: Optional[str] = "test"):
    """Create a source from a string:
      aideck[:IP[:PORT]]   live AI-deck Wi-Fi stream
      webcam[:INDEX]       a webcam
      dataset:PATH         PULP-Dronet v3 dataset (with labels)
      PATH                 video file, image file, or image folder
    """
    if spec.startswith("aideck"):
        parts = spec.split(":")
        ip = parts[1] if len(parts) > 1 and parts[1] else "192.168.4.1"
        port = int(parts[2]) if len(parts) > 2 else 5000
        return AIDeckSource(ip, port)
    if spec.startswith("webcam"):
        idx = spec.split(":")[1] if ":" in spec else "0"
        return VideoSource(idx, every_n)
    if spec.startswith("dataset:"):
        return DatasetSource(spec[len("dataset:"):], partition, every_n, limit)
    if os.path.isdir(spec) or spec.lower().endswith(IMG_EXT):
        return FolderSource(spec, every_n, limit)
    return VideoSource(spec, every_n)
