"""VoxelMind: voxel scene graph + spatial tools + question answering on top of seg3d.

numpy + scipy only. Entry points:
    build_scene(points)                    -> (scene, labels)
    build_scene_from_selectables(out_dir)  -> (scene, labels)   uses a seg3d selectables export
    ask(question, scene)                   -> {answer, mode, tools, highlight}
"""

from .ask import ask
from .core import CLS, build_scene, build_scene_from_selectables
from .tools import TOOL_DEFS, SceneTools, collect_highlights

__all__ = ["CLS", "TOOL_DEFS", "SceneTools", "ask", "build_scene", "build_scene_from_selectables",
           "collect_highlights"]
