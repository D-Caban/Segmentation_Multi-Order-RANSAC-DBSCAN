"""VoxelMind scene graph, tools and Q&A on the synthetic warehouse (numpy/scipy only)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from seg3d.orient import detect_up_axis
from seg3d.scene import SceneTools, ask, build_scene, build_scene_from_selectables
from seg3d.scene.plyio import read_ply_xyz, write_ply_xyz
from seg3d.scene.synth import SEM, make_warehouse


def _check(scene, gt):
    c = scene["counts"]
    assert c.get("rack") == 4 and c.get("column") == gt["columns"]
    assert c.get("forklift") == gt["forklifts"] and c.get("pallet") == gt["pallets"]
    assert len(scene["doors"]) == len(gt["doors"])
    racks = sorted([o for o in scene["objects"] if "rack" in o], key=lambda o: o["centroid"][1])
    assert [r["rack"]["slots_total"] for r in racks] == [g["slots"] for g in gt["racks"]]
    assert [r["rack"]["slots_occupied"] for r in racks] == [g["occupied"] for g in gt["racks"]]


@pytest.mark.parametrize("seed,fill,y_up", [(7, 0.7, False), (1, 0.4, True), (2, 0.9, False)])
def test_standalone(seed, fill, y_up):
    xyz, _, _, gt = make_warehouse(seed, fill, y_up=y_up)
    scene, _ = build_scene(xyz)
    _check(scene, gt)
    json.dumps(scene)  # must be serializable


def _fake_selectables(tmp_path, xyz, sem, up=None):
    """Mimic a seg3d export: structure planes + one bogus 'wall' that is really a rack face."""
    labels = np.full(len(xyz), -1, np.int64)
    objs = []
    k = 0
    for name, code in (("floor", 1), ("ceiling", 3)):
        labels[sem == code] = k
        objs.append({"id": f"structure_{k:02d}", "index": k, "kind": "structure", "label": name})
        k += 1
    # each real wall as its own plane (sem 2 split by position)
    zup = detect_up_axis(xyz).to_zup(xyz)
    walls = sem == 2
    for m in (walls & (zup[:, 1] < 0.5), walls & (zup[:, 1] > 24.5),
              walls & (zup[:, 0] < 0.5), walls & (zup[:, 0] > 39.5)):
        labels[m] = k
        objs.append({"id": f"structure_{k:02d}", "index": k, "kind": "structure", "label": "wall"})
        k += 1
    face = np.isin(sem, [SEM["rack"], SEM["load"]]) & (np.abs(zup[:, 1] - 4.05) < 0.06)
    labels[face] = k
    objs.append({"id": f"structure_{k:02d}", "index": k, "kind": "structure", "label": "wall"})
    k += 1
    rest = (labels < 0)
    labels[rest] = k
    objs.append({"id": "object_000", "index": k, "kind": "object", "label": "furniture"})
    manifest = {"source": "warehouse.ply", "objects": objs, "outputs": {"overview": "overview.ply"}}
    if up is not None:
        manifest["up_axis"] = up.to_dict()
    write_ply_xyz(tmp_path / "overview.ply", xyz)
    np.save(tmp_path / "labels.npy", labels)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize("y_up,with_up", [(False, False), (True, True)])
def test_from_selectables_rejects_fake_wall(tmp_path, y_up, with_up):
    xyz, sem, _, gt = make_warehouse(5, 0.6, y_up=y_up)
    xyz = read_ply_xyz(_write_and_read(tmp_path, xyz))
    _fake_selectables(tmp_path, xyz, sem, detect_up_axis(xyz) if with_up else None)
    scene, _ = build_scene_from_selectables(tmp_path)
    _check(scene, gt)
    assert scene["envelope"]["walls"] == 4          # rack face was not accepted as a wall
    assert scene["meta"]["pipeline"].startswith("seg3d")
    assert all(o["parts"] for o in scene["objects"])  # every object maps back to seg3d selectables


def _write_and_read(tmp_path, xyz):
    p = tmp_path / "roundtrip.ply"
    write_ply_xyz(p, xyz)
    return p


def test_ask_rules_and_highlights_in_original_frame():
    xyz, _, _, gt = make_warehouse(7, 0.7, y_up=True)
    scene, _ = build_scene(xyz)
    r = ask("Can a 1.5 m wide reach truck use every aisle right now?", scene, mode="rules")
    assert "blocked now" in r["answer"] and "F2" in r["answer"]
    f2 = next(b for b in r["highlight"]["boxes"] if b["id"] == "F2")
    assert f2["max"][1] > 3.5          # height is on +Y in the original (Y-up) frame
    assert f2["min"][2] < 0            # synth maps y -> -z
    r = ask("Where are the empty floor-level slots in R2?", scene, mode="rules")
    assert r["tools"] == ["find_empty_slots"] and r["highlight"]["markers"]
    r = ask("Find open floor for a 4 x 3 m staging area", scene, mode="rules")
    assert r["highlight"]["areas"]
    total = sum(g["occupied"] for g in gt["racks"])
    assert f"{total}/480" in ask("summary", scene, mode="rules")["answer"]
    json.dumps(r)


def test_tools_cover_all_defs():
    xyz, *_ = make_warehouse(7)
    scene, _ = build_scene(xyz)
    T = SceneTools(scene)
    args = {"get_object": {"id": "R1"}, "distance_between": {"a": "F2", "b": "R3"},
            "objects_near": {"x": 19, "y": 12}, "clearance_at": {"x": 20, "y": 9.5},
            "find_free_floor": {"width": 4, "depth": 3}, "check_vehicle_routes": {"vehicle_width": 1.2},
            "get_relationships": {"id": "R1"}, "count_in_space": {"space": "S1"},
            "plan_route": {"start": "D1", "goal": "R4", "vehicle_width": 0.9},
            "get_system": {"id": "FP1"}, "lowest_overhead": {"aisle": "A2"}}
    for name in T.fns:
        res = T.call(name, args.get(name, {}))
        assert "error" not in res, (name, res)
    assert T.distance_between("F2", "R3")["surface_gap_m"] == pytest.approx(1.25, abs=0.05)


def test_claude_mode_requires_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    xyz, *_ = make_warehouse(7)
    scene, _ = build_scene(xyz, include_voxels=False)
    with pytest.raises(RuntimeError):
        ask("hi", scene, mode="claude")
    assert ask("hi", scene)["mode"] == "rules"
