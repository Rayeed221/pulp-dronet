"""
Localisation backends for the search-and-rescue stack.

All return world_T_body (4x4, MuJoCo FLU world frame, anchored at the take-off pose).

    gt        ground truth (debugging / upper bound)
    simvio    ground truth + a realistic VIO drift model (no extra dependencies)
    rtabmap   DepthAI v3 RTABMapVIO -> RTABMapSLAM fed with simulated frames + IMU
              (needs the real `depthai` package AND an OAK plugged in: the RTAB-Map
              nodes read the camera calibration from a device - see rtabmap_bridge.py)
"""

from .base import SlamBackend, make_backend  # noqa: F401
