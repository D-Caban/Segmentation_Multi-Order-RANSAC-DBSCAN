"""MEP segmentation on the synthetic warehouse: systems, sizes, terminals and the tools on top (numpy/scipy only)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from seg3d.scene import SceneTools, ask, build_scene
from seg3d.scene.mep import IN, fit_circle, rice_radius, validate_mep
from seg3d.scene.render import to_imperial
from seg3d.scene.synth import make_office, make_warehouse

TOL = {"fire_protection": 0.5, "plumbing": 0.5, "electrical": 0.5, "hvac_supply": 2.0, "hvac_return": 2.0}


@pytest.fixture(scope="module")
def warehouse():
    xyz, _, _, gt = make_warehouse(7, 0.7)
    scene, _ = build_scene(xyz, include_voxels=False)
    return scene, gt


@pytest.mark.parametrize("seed,fill", [(7, 0.7), (3, 0.5), (12, 0.9)])
def test_every_system_found_and_sized(seed, fill):
    xyz, _, _, gt = make_warehouse(seed, fill)
    scene, _ = build_scene(xyz, include_voxels=False)
    v = validate_mep(scene, gt["mep"])
    for row in v["systems"]:
        assert row["systems"][0] == row["systems"][1], row          # right number of systems of each type
        if row["recall"] is not None:
            assert row["recall"] >= 0.95 and row["precision"] >= 0.95, row
            assert row["size_err_in_max"] <= TOL[row["type"]], row  # pipe OD within 1/2 in, ducts within 2 in
    for t in v["terminals"]:
        assert t["found"] == t["truth"] == t["matched"], t           # 80 heads, 4 diffusers, 15 fixtures
    assert v["hangers"][0] == v["hangers"][1]
    assert v["deflector_err_in_max"] < 1.0
    # floor analytics are untouched by what hangs overhead
    racks = sorted([o for o in scene["objects"] if "rack" in o], key=lambda o: o["centroid"][1])
    assert [r["rack"]["slots_occupied"] for r in racks] == [g["occupied"] for g in gt["racks"]]
    assert scene["counts"]["pallet"] == gt["pallets"] and scene["counts"]["forklift"] == gt["forklifts"]
    assert [a["obstructions"] for a in scene["aisles"]] == [[], ["F2"], []]


def test_system_contents(warehouse):
    scene, _ = warehouse
    by_type = {s["type"]: s for s in scene["systems"]}
    fp = by_type["fire_protection"]
    assert fp["id"] == "FP1" and fp["counts"]["sprinkler"] == 80
    sizes = {x["size"]: x["length_m"] for x in fp["lengths_by_size"]}
    assert sizes['pipe 1-1/4"'] == pytest.approx(8 * 30.9, rel=0.03) and sizes['pipe 4"'] == pytest.approx(9.24 + 21.96, rel=0.03)
    assert any(x["size"] == "duct 24 x 16 in" for x in by_type["hvac_supply"]["lengths_by_size"])
    assert by_type["hvac_supply"]["counts"]["diffuser"] == 4
    assert by_type["hvac_return"]["lengths_by_size"][0]["size"] == "duct 20 x 20 in"
    assert by_type["electrical"]["counts"]["cable_tray"] == 1 and by_type["electrical"]["counts"]["conduit"] == 2
    assert by_type["plumbing"]["lengths_by_size"][0]["size"] == 'pipe 2"'
    objs = {o["id"]: o for o in scene["objects"]}
    head = next(o for o in scene["objects"] if o["class"] == "sprinkler")
    assert head["mep"]["deflector_elev_m"] == pytest.approx(9.10, abs=0.03)
    branch = objs[head["mep"]["connects_to"][0]]
    assert branch["class"] == "pipe" and branch["mep"]["nominal"] == '1-1/4"' and branch["mep"]["supported_by"]
    assert all(objs[h]["class"] == "hanger" for h in branch["mep"]["supported_by"])
    rel = {(r["s"], r["p"]) for r in scene["relations"]}
    assert (head["id"], "part_of") in rel and (head["id"], "serves") in rel
    json.dumps(scene)


def test_tools_and_questions(warehouse):
    scene, _ = warehouse
    T = SceneTools(scene)
    assert len(T.list_systems()["systems"]) == 8
    fp = T.get_system("FP1")
    assert fp["hangers"] > 40 and all(e["class"] != "hanger" for e in fp["elements"])
    lo = T.lowest_overhead(aisle="A2")
    assert lo["element"]["class"] == "diffuser" and lo["lowest_overhead_m"] == pytest.approx(7.6, abs=0.05)
    c = T.clearance_at(20.0, 12.4)       # under the supply duct (underside 8.3 m)
    assert c["lowest_overhead_m"] == pytest.approx(8.3, abs=0.04) and c["free_height_to_roof_m"] == pytest.approx(10.0, abs=0.05)
    assert "lowest_overhead_m" not in T.clearance_at(20.0, 3.0) or T.clearance_at(20.0, 3.0)["lowest_overhead_m"] > 7.9
    r = ask("What MEP systems are overhead?", scene, mode="rules")
    assert r["tools"] == ["list_systems"] and "FP1" in r["answer"] and "HS1" in r["answer"]
    r = ask("Show the sprinkler system FP1", scene, mode="rules")
    assert r["tools"] == ["get_system"] and "80 sprinklers" in r["answer"] and len(r["highlight"]["object_ids"]) > 100
    r = ask("What is the lowest thing over aisle A2?", scene, mode="rules")
    assert r["tools"] == ["lowest_overhead"] and "HS1" in r["answer"]


def test_imperial_and_y_up():
    xyz, _, _, gt = make_warehouse(5, 0.6, y_up=True)
    scene, _ = build_scene(xyz, include_voxels=False)
    assert sorted(s["type"] for s in scene["systems"]) == sorted(s["type"] for s in gt["mep"]["systems"])
    assert sum(o["class"] == "sprinkler" for o in scene["objects"]) == 80
    sc = to_imperial(scene)
    pipe = next(o for o in sc["objects"] if o["class"] == "pipe" and o["mep"]["axis"] != "z")
    assert "length_ft" in pipe["mep"] and "bottom_elev_ft" in pipe["mep"]
    assert pipe["mep"]["start"][2] == pytest.approx(pipe["mep"]["bottom_elev_ft"] + pipe["mep"]["od_in"] / 24, abs=0.3)
    assert sc["systems"][0]["lengths_by_size"][0]["length_ft"] > 500


def test_no_mep_in_an_office():
    xyz, _ = make_office()
    scene, _ = build_scene(xyz, include_voxels=False)
    assert scene["systems"] == [] and not any("mep" in o for o in scene["objects"])


def test_thin_pipe_radius_corrects_for_range_noise():
    rng = np.random.default_rng(0)
    R, sig = 0.922 * IN / 2, 0.008               # 3/4 in EMT under 8 mm range noise
    est = []
    for _ in range(40):
        th = rng.uniform(0, 2 * np.pi, 150)
        u, v = R * np.cos(th) + rng.normal(0, sig, 150), R * np.sin(th) + rng.normal(0, sig, 150)
        est.append(rice_radius(fit_circle(u, v)["r_raw"], sig))
    assert abs(np.mean(est) - R) < 0.0015          # the raw fit alone reads ~1/4 in too big


def test_open3d_selectables_then_full_resolution_scene(tmp_path):
    """Real Open3D multi-order RANSAC + graph objects, labels transferred back to the full scan."""
    pytest.importorskip("open3d")
    from seg3d.scene import build_scene_from_selectables
    from seg3d.scene.plyio import write_ply_xyz
    from seg3d.selectables import SelectablesConfig, run_selectables

    xyz, _, _, gt = make_warehouse(7, 0.7)
    write_ply_xyz(tmp_path / "wh.ply", xyz)
    run_selectables(SelectablesConfig(input_path=tmp_path / "wh.ply", output_dir=tmp_path / "sel"))
    scene, _ = build_scene_from_selectables(tmp_path / "sel", include_voxels=False)  # source scan found via manifest
    assert scene["envelope"]["walls"] == 4 and len(scene["doors"]) == 3   # walls Open3D spent no plane on
    racks = sorted([o for o in scene["objects"] if "rack" in o], key=lambda o: o["centroid"][1])
    assert [r["rack"]["slots_occupied"] for r in racks] == [g["occupied"] for g in gt["racks"]]
    v = validate_mep(scene, gt["mep"])
    assert all(r["systems"][0] == r["systems"][1] for r in v["systems"])
    assert all(t["found"] == t["truth"] for t in v["terminals"])


def test_bogus_floor_and_ceiling_planes_are_ignored(tmp_path):
    """RANSAC with a plane budget returns a "floor" at rack-beam height and a "ceiling" through duct bottoms;
    neither may label MEP as roof or loads as floor, and the missing walls / roof are found anyway."""
    from seg3d.scene import build_scene_from_selectables
    from seg3d.scene.plyio import write_ply_xyz

    xyz, sem, _, gt = make_warehouse(7, 0.7)
    z = xyz[:, 2]
    labels = np.full(len(xyz), 3, np.int64)                                  # everything else: one object
    labels[sem == 1] = 0                                                     # real floor
    labels[(z > 1.90) & (z < 2.00)] = 1                                      # "floor" through rack beams
    labels[(z > 8.25) & (z < 8.35)] = 2                                      # "ceiling" through duct bottoms
    objs = [{"id": "structure_00", "index": 0, "kind": "structure", "label": "floor"},
            {"id": "structure_01", "index": 1, "kind": "structure", "label": "floor"},
            {"id": "structure_02", "index": 2, "kind": "structure", "label": "ceiling"},
            {"id": "object_000", "index": 3, "kind": "object", "label": "furniture"}]
    write_ply_xyz(tmp_path / "overview.ply", xyz)
    np.save(tmp_path / "labels.npy", labels)
    (tmp_path / "manifest.json").write_text(json.dumps({"source": "gone.ply", "objects": objs}))
    scene, _ = build_scene_from_selectables(tmp_path, include_voxels=False)
    assert scene["envelope"]["clear_height"] == pytest.approx(10.0, abs=0.1) and scene["envelope"]["walls"] == 4
    racks = sorted([o for o in scene["objects"] if "rack" in o], key=lambda o: o["centroid"][1])
    assert [r["rack"]["slots_occupied"] for r in racks] == [g["occupied"] for g in gt["racks"]]
    v = validate_mep(scene, gt["mep"])
    assert all(r["systems"][0] == r["systems"][1] for r in v["systems"])
    assert next(t for t in v["terminals"] if t["kind"] == "sprinkler")["found"] == 80
