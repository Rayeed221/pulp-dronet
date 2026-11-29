"""
sim_dai - a depthai v3 look-alike backed by the simulated OAK-D Lite.

Code written for the real camera runs unchanged when `import depthai` resolves
to this module (`python -m oaksim drone -- python your_script.py` arranges that).

Implemented subset (what tiny-PULP-DroNet / typical DepthAI v3 scripts use):
    Pipeline (start/stop/isRunning/context manager/create)
    node.Camera        build(socket) · requestOutput(size, type, fps) · requestFullResolutionOutput
    node.ImageManip    initialConfig.addCrop/setOutputSize/setResize/setFrameType · inputImage · out
    node.NeuralNetwork setBlobPath/setModelPath (runs the matching .onnx on CPU, FP16-emulated)
    node.StereoDepth   presets · setDepthAlign · setOutputSize · left/right · depth/disparity
    Output.link / createOutputQueue,  Input.createInputQueue,  ImgFrame, NNData
    CameraBoardSocket, ImgFrame.Type, StereoDepth.PresetMode

Environment:
    OAKSIM_DEVICE      host:port of the simulator's OAK link (default 127.0.0.1:7600)
    OAKSIM_STEREO      emulated (default) | sgbm
    OAKSIM_NN_SCALE    input scale applied before the NN (default 1/255, like
                       `--scale_values=input[255]` baked into the blob)
    OAKSIM_NN_LATENCY_MS  extra inference delay to mimic the VPU (default 0)
    OAKSIM_ONNX        explicit .onnx to use when setBlobPath() is given a .blob
"""

from __future__ import annotations

import collections
import enum
import os
import threading
import time
from datetime import timedelta
from pathlib import Path
from typing import Optional

import numpy as np

__version__ = "3.0.0-oaksim"
IS_SIMULATED = True


# ---------------------------------------------------------------------------
# enums
# ---------------------------------------------------------------------------
class CameraBoardSocket(enum.IntEnum):
    AUTO = -1
    CAM_A = 0
    CAM_B = 1
    CAM_C = 2
    RGB = 0
    LEFT = 1
    RIGHT = 2


class _PermissiveMeta(type):
    def __getattr__(cls, name):                  # any preset name is accepted
        if name.startswith("_"):
            raise AttributeError(name)
        return name


class _Preset(metaclass=_PermissiveMeta):
    DEFAULT = "DEFAULT"
    DENSITY = "DENSITY"
    HIGH_DENSITY = "HIGH_DENSITY"
    HIGH_ACCURACY = "HIGH_ACCURACY"
    FAST_ACCURACY = "FAST_ACCURACY"
    FAST_DENSITY = "FAST_DENSITY"
    ROBOTICS = "ROBOTICS"
    ACCURACY = "ACCURACY"


# ---------------------------------------------------------------------------
# messages
# ---------------------------------------------------------------------------
class _FrameType(enum.Enum):
    GRAY8 = "GRAY8"
    RAW8 = "RAW8"
    RAW16 = "RAW16"
    BGR888i = "BGR888i"
    BGR888p = "BGR888p"
    RGB888i = "RGB888i"
    RGB888p = "RGB888p"
    NV12 = "NV12"
    YUV420p = "YUV420p"


class ImgFrame:
    Type = _FrameType

    def __init__(self, data: Optional[np.ndarray] = None, type: _FrameType = _FrameType.GRAY8,
                 seq: int = 0, t: float = 0.0, aux: Optional[dict] = None):
        self._data, self._type, self._seq, self._t = data, type, seq, t
        self._aux = aux or {}

    def getCvFrame(self) -> np.ndarray:
        return self._data

    getFrame = getCvFrame

    def setCvFrame(self, frame: np.ndarray, type: _FrameType = _FrameType.BGR888i):
        self._data, self._type = np.asarray(frame), type

    setFrame = setCvFrame

    def getWidth(self) -> int:
        return int(self._data.shape[1])

    def getHeight(self) -> int:
        return int(self._data.shape[0])

    def getType(self) -> _FrameType:
        return self._type

    def getSequenceNum(self) -> int:
        return self._seq

    def setSequenceNum(self, s: int):
        self._seq = s

    def getTimestamp(self) -> timedelta:
        return timedelta(seconds=self._t)

    getTimestampDevice = getTimestamp

    def __repr__(self):
        return f"ImgFrame({self._type.value}, {self._data.shape if self._data is not None else None}, seq={self._seq})"


class NNData:
    def __init__(self, tensors: dict, seq: int, t: float):
        self._tensors, self._seq, self._t = tensors, seq, t

    def getTensor(self, name: str, dequantize: bool = False) -> np.ndarray:
        if name not in self._tensors:
            raise RuntimeError(f"Tensor '{name}' not found. Available: {list(self._tensors)}")
        return self._tensors[name]

    def getFirstTensor(self, dequantize: bool = False) -> np.ndarray:
        return next(iter(self._tensors.values()))

    def getAllLayerNames(self) -> list:
        return list(self._tensors)

    getAllTensorNames = getAllLayerNames

    def getSequenceNum(self) -> int:
        return self._seq

    def getTimestamp(self) -> timedelta:
        return timedelta(seconds=self._t)

    def __repr__(self):
        return f"NNData({ {k: v.shape for k, v in self._tensors.items()} }, seq={self._seq})"


class IMUSensor(enum.IntEnum):
    ACCELEROMETER_RAW = 0
    ACCELEROMETER = 1
    LINEAR_ACCELERATION = 2
    GRAVITY = 3
    GYROSCOPE_RAW = 4
    GYROSCOPE_CALIBRATED = 5
    GYROSCOPE_UNCALIBRATED = 6
    MAGNETOMETER_RAW = 7
    ROTATION_VECTOR = 8
    GAME_ROTATION_VECTOR = 9


class _IMUReport:
    def __init__(self, x, y, z, t, seq):
        self.x, self.y, self.z = float(x), float(y), float(z)
        self._t, self.sequence = t, seq
        self.accuracy = 3

    def getTimestamp(self) -> timedelta:
        return timedelta(seconds=self._t)

    getTimestampDevice = getTimestamp

    def getSequenceNum(self) -> int:
        return self.sequence


class IMUPacket:
    def __init__(self, accel=None, gyro=None):
        self.acceleroMeter = accel
        self.gyroscope = gyro
        self.magneticField = None
        self.rotationVector = None


class IMUData:
    """Samples are in the OAK camera optical frame (x right, y down, z forward), m/s^2 and rad/s."""

    def __init__(self, packets, seq, t):
        self.packets, self._seq, self._t = packets, seq, t

    def getSequenceNum(self) -> int:
        return self._seq

    def getTimestamp(self) -> timedelta:
        return timedelta(seconds=self._t)


# ---------------------------------------------------------------------------
# queues and ports
# ---------------------------------------------------------------------------
class MessageQueue:
    def __init__(self, maxSize: int = 4, blocking: bool = False):
        self._q = collections.deque()
        self._max, self._blocking = max(1, int(maxSize)), blocking
        self._cv = threading.Condition()
        self._closed = False

    def _put(self, msg) -> None:
        with self._cv:
            if len(self._q) >= self._max:
                if self._blocking:
                    self._cv.wait_for(lambda: len(self._q) < self._max or self._closed, timeout=1.0)
                if len(self._q) >= self._max:
                    self._q.popleft()
            self._q.append(msg)
            self._cv.notify_all()

    def tryGet(self):
        with self._cv:
            if self._q:
                m = self._q.popleft()
                self._cv.notify_all()
                return m
            return None

    def get(self, timeout: Optional[float] = None):
        with self._cv:
            if not self._cv.wait_for(lambda: bool(self._q) or self._closed, timeout=timeout):
                return None
            if not self._q:
                raise RuntimeError("queue closed")
            m = self._q.popleft()
            self._cv.notify_all()
            return m

    def has(self) -> bool:
        with self._cv:
            return bool(self._q)

    def tryGetAll(self) -> list:
        with self._cv:
            out = list(self._q)
            self._q.clear()
            return out

    getAll = tryGetAll

    def setMaxSize(self, n: int):
        self._max = max(1, int(n))

    def setBlocking(self, b: bool):
        self._blocking = bool(b)

    def close(self):
        with self._cv:
            self._closed = True
            self._cv.notify_all()


class Input:
    def __init__(self, node, name: str):
        self.node, self.name = node, name
        self.blocking, self.max_size = True, 3

    def setBlocking(self, b: bool):
        self.blocking = bool(b)

    def setMaxSize(self, n: int):
        self.max_size = int(n)

    setQueueSize = setMaxSize

    def _put(self, msg) -> None:
        self.node._on_input(self.name, msg)

    def createInputQueue(self, maxSize: int = 8, blocking: bool = False):
        port = self

        class _InQ:
            def send(self, msg):
                port._put(msg)

        return _InQ()


class Output:
    def __init__(self, node, name: str):
        self.node, self.name = node, name
        self._links: list[Input] = []
        self._queues: list[MessageQueue] = []

    def link(self, inp: Input) -> None:
        self._links.append(inp)

    def unlink(self, inp: Input) -> None:
        self._links.remove(inp)

    def createOutputQueue(self, maxSize: int = 4, blocking: bool = False) -> MessageQueue:
        q = MessageQueue(maxSize, blocking)
        self._queues.append(q)
        return q

    def _emit(self, msg) -> None:
        for q in self._queues:
            q._put(msg)
        for i in self._links:
            i._put(msg)


# ---------------------------------------------------------------------------
# nodes
# ---------------------------------------------------------------------------
class _Node:
    def __init__(self, pipeline: "Pipeline"):
        self.pipeline = pipeline

    def _on_input(self, name: str, msg) -> None:
        pass

    def _start(self) -> None:
        pass

    def _stop(self) -> None:
        pass


class Camera(_Node):
    def __init__(self, pipeline):
        super().__init__(pipeline)
        self.socket = CameraBoardSocket.CAM_A
        self._outs: list[tuple[Output, tuple, _FrameType]] = []

    def build(self, boardSocket=CameraBoardSocket.AUTO, sensorResolution=None, sensorFps=None):
        self.socket = CameraBoardSocket(int(boardSocket)) if int(boardSocket) >= 0 else CameraBoardSocket.CAM_A
        return self

    def requestOutput(self, size, type=None, resizeMode=None, fps=None, enableUndistortion=None):
        mono = self.socket in (CameraBoardSocket.CAM_B, CameraBoardSocket.CAM_C)
        if type is None:
            type = _FrameType.GRAY8 if mono else _FrameType.BGR888i
        out = Output(self, f"out{len(self._outs)}")
        self._outs.append((out, (int(size[0]), int(size[1])), type))
        return out

    def requestFullResolutionOutput(self, type=None, fps=None, useHighestResolution=False):
        mono = self.socket in (CameraBoardSocket.CAM_B, CameraBoardSocket.CAM_C)
        return self.requestOutput((640, 400) if mono else (640, 360), type)

    def getBoardSocket(self):
        return self.socket

    def _feed(self, bundle: dict) -> None:
        import cv2
        key = {CameraBoardSocket.CAM_A: "rgb", CameraBoardSocket.CAM_B: "left",
               CameraBoardSocket.CAM_C: "right"}[self.socket]
        src = bundle.get(key)
        if src is None:
            return
        for out, (w, h), ftype in self._outs:
            img = src
            if img.shape[1] != w or img.shape[0] != h:
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            if ftype in (_FrameType.GRAY8, _FrameType.RAW8) and img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            elif ftype in (_FrameType.BGR888i, _FrameType.BGR888p, _FrameType.RGB888i,
                           _FrameType.RGB888p, _FrameType.NV12) and img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            if ftype in (_FrameType.RGB888i, _FrameType.RGB888p) and img.ndim == 3:
                img = img[..., ::-1]
            aux = {}
            if self.socket == CameraBoardSocket.CAM_B and "gt_depth_mm" in bundle:
                aux = {"gt_depth_mm": bundle["gt_depth_mm"], "right": bundle.get("right")}
            out._emit(ImgFrame(np.ascontiguousarray(img), ftype, bundle["seq"], bundle["t"], aux))


class _ManipConfig:
    def __init__(self):
        self.crops: list[tuple] = []
        self.out_size: Optional[tuple] = None
        self.frame_type: Optional[_FrameType] = None
        self.keep_ar = False

    def addCrop(self, x, y, w, h):
        self.crops.append((int(x), int(y), int(w), int(h)))
        return self

    def setCropRect(self, x0, y0, x1, y1):
        if max(x0, y0, x1, y1) <= 1.0:
            self.crops.append(("norm", x0, y0, x1, y1))
        else:
            self.crops.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
        return self

    def setOutputSize(self, w, h, mode=None):
        self.out_size = (int(w), int(h))
        return self

    def setResize(self, w, h):
        return self.setOutputSize(w, h)

    def setFrameType(self, t):
        self.frame_type = t
        return self

    def setKeepAspectRatio(self, keep: bool):
        self.keep_ar = keep
        return self


class ImageManip(_Node):
    def __init__(self, pipeline):
        super().__init__(pipeline)
        self.initialConfig = _ManipConfig()
        self.inputImage = Input(self, "inputImage")
        self.inputConfig = Input(self, "inputConfig")
        self.out = Output(self, "out")

    def setMaxOutputFrameSize(self, n):
        pass

    def setNumFramesPool(self, n):
        pass

    def _on_input(self, name, msg):
        import cv2
        if name == "inputConfig":
            self.initialConfig = msg
            return
        c = self.initialConfig
        img = msg.getCvFrame()
        for crop in c.crops:
            if crop[0] == "norm":
                _, x0, y0, x1, y1 = crop
                H, W = img.shape[:2]
                img = img[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)]
            else:
                x, y, w, h = crop
                img = img[y:y + h, x:x + w]
        if c.out_size:
            img = cv2.resize(img, c.out_size, interpolation=cv2.INTER_LINEAR)
        t = c.frame_type or msg.getType()
        if t == _FrameType.GRAY8 and img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif t in (_FrameType.BGR888i, _FrameType.BGR888p) and img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        self.out._emit(ImgFrame(np.ascontiguousarray(img), t, msg.getSequenceNum(), msg._t))


class NeuralNetwork(_Node):
    def __init__(self, pipeline):
        super().__init__(pipeline)
        self.input = Input(self, "input")
        self.input.setBlocking(False)
        self.input.setMaxSize(1)
        self.inputs = collections.defaultdict(lambda: self.input)
        self.out = Output(self, "out")
        self.passthrough = Output(self, "passthrough")
        self._model_path: Optional[Path] = None
        self._sess = None
        self._pending = collections.deque(maxlen=1)
        self._cv = threading.Condition()
        self._thread = None
        self._halt = threading.Event()
        self.scale = float(os.environ.get("OAKSIM_NN_SCALE", 1.0 / 255.0))
        self.latency = float(os.environ.get("OAKSIM_NN_LATENCY_MS", 0)) / 1000.0
        self.inference_ms = 0.0

    # -- configuration ---------------------------------------------------------
    def setBlobPath(self, path):
        p = Path(path)
        env = os.environ.get("OAKSIM_ONNX")
        cands = [Path(env)] if env else []
        cands += [p.with_suffix(".onnx"), p.parent / "dronet_tiny.onnx"]
        cands += sorted(p.parent.glob("*.onnx"))
        for c in cands:
            if c.exists():
                self._model_path = c
                print(f"[sim_dai] NeuralNetwork: '{p.name}' is a MyriadX blob -> running {c.name} "
                      f"on CPU (FP16-emulated, scale={self.scale:.5f})")
                return
        raise RuntimeError(f"[sim_dai] no .onnx found for blob {p}. Put the ONNX next to the blob "
                           "or set OAKSIM_ONNX.")

    def setModelPath(self, path):
        p = Path(path)
        if p.suffix == ".blob":
            return self.setBlobPath(p)
        self._model_path = p

    def setBlob(self, blob):
        raise RuntimeError("[sim_dai] setBlob(bytes) unsupported - use setBlobPath with an ONNX next to it")

    def setNNArchive(self, archive, numShaves=None):
        raise RuntimeError("[sim_dai] NN archives not supported yet - use setBlobPath/setModelPath")

    def setNumInferenceThreads(self, n):
        pass

    def setNumNCEPerInferenceThread(self, n):
        pass

    def setNumShavesPerInferenceThread(self, n):
        pass

    def setNumPoolFrames(self, n):
        pass

    # -- runtime ---------------------------------------------------------------
    def _start(self):
        import onnxruntime as ort
        if self._model_path is None:
            raise RuntimeError("[sim_dai] NeuralNetwork has no model (call setBlobPath)")
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self._sess = ort.InferenceSession(str(self._model_path), so, providers=["CPUExecutionProvider"])
        self._in = self._sess.get_inputs()[0]
        self._out_names = [o.name for o in self._sess.get_outputs()]
        self._thread = threading.Thread(target=self._loop, daemon=True, name="sim-vpu")
        self._thread.start()

    def _stop(self):
        self._halt.set()
        with self._cv:
            self._cv.notify_all()

    def _on_input(self, name, msg):
        with self._cv:
            self._pending.append(msg)          # maxlen=1 -> newest frame wins (non-blocking input)
            self._cv.notify_all()

    def _prep(self, img: np.ndarray) -> np.ndarray:
        shape = self._in.shape
        x = img.astype(np.float32) * self.scale
        x = x[None, None] if x.ndim == 2 else x.transpose(2, 0, 1)[None]
        if len(shape) == 4 and isinstance(shape[1], int) and shape[1] != x.shape[1]:
            x = np.repeat(x[:, :1], shape[1], axis=1) if shape[1] == 3 else x.mean(1, keepdims=True)
        return x.astype(np.float16).astype(np.float32)          # FP16 like the VPU

    def _loop(self):
        while not self._halt.is_set():
            with self._cv:
                self._cv.wait_for(lambda: bool(self._pending) or self._halt.is_set(), timeout=0.5)
                if not self._pending:
                    continue
                msg = self._pending.pop()
            t0 = time.perf_counter()
            outs = self._sess.run(self._out_names, {self._in.name: self._prep(msg.getCvFrame())})
            if self.latency:
                time.sleep(max(0.0, self.latency - (time.perf_counter() - t0)))
            self.inference_ms = (time.perf_counter() - t0) * 1000
            tensors = {n: np.asarray(o).astype(np.float16).astype(np.float32)
                       for n, o in zip(self._out_names, outs)}
            self.out._emit(NNData(tensors, msg.getSequenceNum(), msg._t))
            self.passthrough._emit(msg)


class StereoDepth(_Node):
    PresetMode = _Preset

    def __init__(self, pipeline):
        super().__init__(pipeline)
        self.left = Input(self, "left")
        self.right = Input(self, "right")
        self.depth = Output(self, "depth")
        self.disparity = Output(self, "disparity")
        self.rectifiedLeft = Output(self, "rectifiedLeft")
        self.rectifiedRight = Output(self, "rectifiedRight")
        self.syncedLeft = self.rectifiedLeft
        self.syncedRight = self.rectifiedRight
        self.initialConfig = _StereoConfig()
        self._out_size = None
        self._buf: dict = {}
        self.mode = os.environ.get("OAKSIM_STEREO", "emulated").lower()
        self._sgbm = None
        self._rng = np.random.default_rng(1)
        from ..oak.spec import OakSpec
        self.spec = OakSpec()

    def build(self, left=None, right=None, presetMode=None):
        if left is not None:
            left.link(self.left)
        if right is not None:
            right.link(self.right)
        return self

    def setDefaultProfilePreset(self, mode):
        pass

    def setDepthAlign(self, align):
        pass

    def setOutputSize(self, w, h):
        self._out_size = (int(w), int(h))

    def setLeftRightCheck(self, b):
        pass

    def setSubpixel(self, b):
        self.spec.subpixel = bool(b)

    def setExtendedDisparity(self, b):
        self.spec.max_disparity_px = 190.0 if b else 95.0

    def setRectification(self, b):
        pass

    def setRectifyEdgeFillColor(self, c):
        pass

    def enableDistortionCorrection(self, b):
        pass

    def setMedianFilter(self, m):
        pass

    def setInputResolution(self, w, h):
        pass

    def _on_input(self, name, msg):
        seq = msg.getSequenceNum()
        slot = self._buf.setdefault(seq, {})
        slot[name] = msg
        for s in [k for k in self._buf if k < seq - 3]:
            del self._buf[s]
        if "left" in slot and "right" in slot:
            del self._buf[seq]
            self._compute(slot["left"], slot["right"])

    def _compute(self, lmsg: ImgFrame, rmsg: ImgFrame):
        import cv2
        from ..oak.stereo import SGBMStereo, emulate_depth
        left, right = lmsg.getCvFrame(), rmsg.getCvFrame()
        if left.ndim == 3:
            left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        gt = lmsg._aux.get("gt_depth_mm")
        if self.mode == "sgbm" or gt is None:
            if self._sgbm is None:
                self._sgbm = SGBMStereo(self.spec)
            depth = self._sgbm(left, right)
        else:
            g = gt.astype(np.float32) / 1000.0
            if g.shape != left.shape:
                g = cv2.resize(g, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_NEAREST)
            depth = emulate_depth(g, left, self.spec, self._rng)
        if self._out_size and (depth.shape[1], depth.shape[0]) != self._out_size:
            depth = cv2.resize(depth, self._out_size, interpolation=cv2.INTER_NEAREST)
        seq, t = lmsg.getSequenceNum(), lmsg._t
        self.depth._emit(ImgFrame(depth, _FrameType.RAW16, seq, t))
        if self.disparity._queues or self.disparity._links:
            with np.errstate(divide="ignore"):
                disp = np.where(depth > 0, self.spec.fx * self.spec.baseline_m * 1000.0
                                / np.maximum(depth, 1), 0)
            self.disparity._emit(ImgFrame(disp.astype(np.uint8), _FrameType.RAW8, seq, t))
        self.rectifiedLeft._emit(ImgFrame(left, _FrameType.GRAY8, seq, t))
        self.rectifiedRight._emit(ImgFrame(right, _FrameType.GRAY8, seq, t))


class _StereoConfig:
    def __getattr__(self, name):          # accept any config call (setConfidenceThreshold, ...)
        return lambda *a, **k: self


class IMU(_Node):
    def __init__(self, pipeline):
        super().__init__(pipeline)
        self.out = Output(self, "out")
        self._batch = 1
        self._seq = 0

    def enableIMUSensor(self, sensors, rate=200):
        pass

    def setBatchReportThreshold(self, n):
        self._batch = max(1, int(n))

    def setMaxBatchReports(self, n):
        pass

    def _feed(self, bundle: dict) -> None:
        samples = (bundle.get("imu") or {}).get("samples") or []
        pk = []
        for t, a, g in samples:
            pk.append(IMUPacket(_IMUReport(*a, t, self._seq), _IMUReport(*g, t, self._seq)))
            self._seq += 1
            if len(pk) >= self._batch:
                self.out._emit(IMUData(pk, self._seq, t))
                pk = []
        if pk:
            self.out._emit(IMUData(pk, self._seq, pk[-1].acceleroMeter._t))


class node:                               # noqa: N801 - mirrors depthai.node
    IMU = IMU
    Camera = Camera
    ImageManip = ImageManip
    NeuralNetwork = NeuralNetwork
    StereoDepth = StereoDepth


# ---------------------------------------------------------------------------
class Pipeline:
    def __init__(self, device=None):
        self._nodes: list[_Node] = []
        self._running = False
        self._link = None
        self._thread = None
        self.frames_received = 0

    def create(self, cls, *args, **kw):
        n = cls(self)
        self._nodes.append(n)
        return n

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()
        return False

    def start(self):
        from ..oak.link import DEFAULT_PORT, OakLinkClient
        host, _, port = os.environ.get("OAKSIM_DEVICE", f"127.0.0.1:{DEFAULT_PORT}").partition(":")
        want_rgb = any(isinstance(n, Camera) and n.socket == CameraBoardSocket.CAM_A for n in self._nodes)
        for n in self._nodes:
            n._start()
        self._link = OakLinkClient(host, int(port or DEFAULT_PORT), rgb=want_rgb)
        print(f"[sim_dai] connected to simulated OAK-D Lite at {host}:{port or DEFAULT_PORT}")
        self._running = True
        self._thread = threading.Thread(target=self._rx, daemon=True, name="sim-xlink")
        self._thread.start()

    def _rx(self):
        cams = [n for n in self._nodes if isinstance(n, Camera)]
        imus = [n for n in self._nodes if isinstance(n, IMU)]
        cams.sort(key=lambda c: 0 if c.socket == CameraBoardSocket.CAM_B else 1)
        try:
            while self._running:
                b = self._link.recv()
                self.frames_received += 1
                for i in imus:
                    i._feed(b)
                for c in cams:
                    c._feed(b)
        except (ConnectionError, OSError) as exc:
            if self._running:
                print(f"[sim_dai] link to simulator lost: {exc}")
        finally:
            self._running = False

    def isRunning(self) -> bool:
        return self._running

    def stop(self):
        self._running = False
        for n in self._nodes:
            n._stop()
        if self._link is not None:
            self._link.close()

    def wait(self):
        while self._running:
            time.sleep(0.1)

    def getDefaultDevice(self):
        return Device()


class Device:
    """Minimal stand-in so scripts that query the device don't crash."""

    def __init__(self, *a, **k):
        pass

    def getDeviceName(self):
        return "OAK-D-LITE (simulated)"

    def getMxId(self):
        return "SIM0000000000000000"

    getDeviceId = getMxId

    def getConnectedCameras(self):
        return [CameraBoardSocket.CAM_A, CameraBoardSocket.CAM_B, CameraBoardSocket.CAM_C]

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *e):
        return False
