"""Point-cloud and Gaussian-splat segmentation (RANSAC, graph objects, selectables).

Heavy pipeline modules (Open3D) load lazily, so `seg3d.scene` (VoxelMind: scene
graph, spatial tools, Q&A) works with numpy + scipy alone.
"""

from importlib import import_module
from typing import Any

__all__ = ["PipelineConfig", "run_pipeline", "SelectablesConfig", "run_selectables"]
__version__ = "0.3.0"

_LAZY = {"PipelineConfig": ".pipeline", "run_pipeline": ".pipeline",
         "SelectablesConfig": ".selectables", "run_selectables": ".selectables"}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module 'seg3d' has no attribute {name!r}")
