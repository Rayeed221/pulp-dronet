"""
Shim so that `import depthai` resolves to the simulated OAK-D Lite.
Put this folder FIRST on PYTHONPATH (python -m oaksim drone ... does it for you).
"""
import os as _os
import sys as _sys

_root = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
if _root not in _sys.path:
    _sys.path.insert(0, _root)

from oaksim.sim_dai import *            # noqa: F401,F403
from oaksim.sim_dai import (__version__, IS_SIMULATED, node, Pipeline, Device,  # noqa: F401
                            ImgFrame, NNData, CameraBoardSocket, MessageQueue, IMUSensor, IMUData)
