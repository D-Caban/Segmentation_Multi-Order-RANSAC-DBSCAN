"""Spaces, relationships, plan / measure tools, deliverables and the MCP server (numpy + scipy only)."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest

from seg3d.scene import SceneTools, ask, build_scene
from seg3d.scene.deliver import audit_report_html, floor_plan_dxf, floor_plan_svg, write_deliverables
from seg3d.scene.mcp_server import handle, serve
from seg3d.scene.spatial import build_spaces_and_relations
from seg3d.scene.synth import make_office, make_warehouse


@pytest.fixture(scope="module")
def office():
    xyz, gt = make_office(3)
    return build_scene(xyz, include_voxels=False)[0], gt


@pytest.fixture(scope="module")
def warehouse():
    xyz, *_ = make_warehouse(7)
    return build_scene(xyz, include_voxels=False)[0]


@pytest.mark.parametrize("seed", range(8))
def test_office_rooms_doors_partitions(seed):
    xyz, gt = make_office(seed, y_up=seed % 2 == 1)
    sc, _ = build_scene(xyz, include_voxels=False)
    assert sc["meta"]["pack"] == "indoor"
    assert len(sc["spaces"]) == gt["rooms"]
    assert sc["envelope"]["partitions"] == gt["partitions"] and sc["envelope"]["walls"] == 4
    widths = sorted(d["width"] for d in sc["doors"])
    assert widths == pytest.approx([0.75, 0.9, 1.0], abs=0.15)
    assert all(1.95 <= d["height"] <= 2.35 for d in sc["doors"])
    assert sc["counts"] == {"chair": gt["chairs"], "table": gt["tables"], "partition": gt["partitions"]}
    conns = sorted((r["s"], r["o"]) for r in sc["relations"] if r["p"] == "connects_to")
    assert len(conns) == 2 and all(r.get("via") for r in sc["relations"] if r["p"] == "connects_to")


def test_spaces_hold_their_objects(office):
    sc, _ = office
    rooms = {sp["id"]: set(sp["objects"]) for sp in sc["spaces"]}
    assert sorted(len(v) for v in rooms.values()) == [2, 4, 4]
    for o in sc["objects"]:
        if o["class"] in ("chair", "table"):
            assert o["id"] in rooms[o["space"]]


def test_accessibility_and_routes(office):
    sc, _ = office
    T = SceneTools(sc)
    narrow = min(sc["doors"], key=lambda d: d["width"])
    behind = next(c["space"] for sp in sc["spaces"] for c in sp["connects_to"] if c["via"] == narrow["id"]
                  and len(sp["connects_to"]) == 1) if False else None
    audit = T.accessibility_audit()
    assert not audit["pass"] and any(narrow["id"] in i for i in audit["issues"])
    assert len(audit["unreachable"]) == 1
    room_behind = audit["unreachable"][0]
    entrance = max(sc["doors"], key=lambda d: d["width"])["id"]
    table = next(o["id"] for o in sc["objects"] if o["class"] == "table" and o["space"] != room_behind)
    ok = T.plan_route(entrance, table, vehicle_width=0.7, safety_margin=0.05)
    assert ok["reachable"] and 3 < ok["length_m"] < 25 and ok["path"]
    blocked = T.plan_route(entrance, room_behind, vehicle_width=0.7, safety_margin=0.05)
    assert not blocked["reachable"] and blocked["widest_vehicle_that_fits_m"] < 0.7
    walker = T.plan_route(entrance, room_behind, vehicle_width=0.4, safety_margin=0.05)
    assert walker["reachable"] and walker["spaces"][-1] == room_behind
    assert behind is None


def test_counts_walls_relations(office):
    sc, gt = office
    T = SceneTools(sc)
    total = sum(T.count_in_space(sp["id"], "chair")["count"] for sp in sc["spaces"])
    assert total == gt["chairs"]
    small = min(sc["spaces"], key=lambda s: s["area_m2"])
    wa = T.wall_areas(small["id"])
    assert 80 < wa["net_area_m2"] < 105  # ~10 x 6 m room, 2.9 m walls, one face each
    assert T.get_relationships(small["id"])["relations"]


def test_relation_rules_on_handmade_objects():
    def obj(i, mn, mx, cls="object"):
        return {"id": i, "class": cls, "bbox_min": mn, "bbox_max": mx,
                "dims": {"length": mx[0] - mn[0], "depth": mx[1] - mn[1], "height": mx[2] - mn[2]}}
    scene = {"meta": {"grid_origin": [0, 0, 0]}, "floor_grid": {"cell": 0.1, "nx": 50, "ny": 50},
             "objects": [obj("T1", [1, 1, 0], [2.6, 1.8, 0.75], "table"), obj("O1", [1.5, 1.2, 0.76], [2.0, 1.3, 1.1]),
                         obj("H1", [1.2, 0.3, 0], [1.7, 0.8, 0.9], "chair")],
             "aisles": [], "doors": []}
    free = np.ones((50, 50), bool)
    build_spaces_and_relations(scene, free)
    rel = {(r["s"], r["p"], r["o"]) for r in scene["relations"]}
    assert ("O1", "on_top_of", "T1") in rel
    assert ("T1", "next_to", "H1") in rel


def test_warehouse_forklift_routes(warehouse):
    T = SceneTools(warehouse)
    r = T.plan_route("D1", [25, 12.4], vehicle_width=1.5, safety_margin=0.3)  # past forklift F2 in aisle A2
    assert r["reachable"] and 40 < r["length_m"] < 60 and "A2" in r["aisles"]
    boxed = T.plan_route("D2", "R4", vehicle_width=1.5, safety_margin=0.3)  # staged pallets block the door
    assert not boxed["reachable"] and 0.7 < boxed["widest_vehicle_that_fits_m"] < 1.1


def test_rules_router_new_questions(office):
    sc, _ = office
    small_answers = {
        "Which rooms are the most cluttered?": "list_spaces",
        "Are all doors wide enough for a wheelchair?": "accessibility_audit",
        "How much paint do I need for the walls of S3?": "wall_areas",
        "What is the best route from D1 to T1?": "plan_route",
        "How many chairs are in S2?": "count_in_space",
    }
    for q, tool in small_answers.items():
        r = ask(q, sc, mode="rules")
        assert r["tools"] == [tool], q
        assert r["trace"][0]["tool"] == tool
    r = ask("Route from D1 to S3 for a 4 m truck", sc, mode="rules")
    assert "4 m wide" in r["answer"]


def test_deliverables(tmp_path, office, warehouse):
    for sc in (office[0], warehouse):
        svg = floor_plan_svg(sc)
        assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>") and "D1" in svg
        dxf = floor_plan_dxf(sc).splitlines()
        assert dxf[:2] == ["0", "SECTION"] and dxf[-2:] == ["0", "EOF"] and len(dxf) % 2 == 0
        assert "WALLS" in dxf and "DOORS" in dxf
        assert "Accessibility" in audit_report_html(sc)
    files = write_deliverables(office[0], tmp_path)
    assert all((tmp_path / f).stat().st_size > 500 for f in files)


def test_mcp_protocol(office):
    sc, _ = office
    T = SceneTools(sc)
    init = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}, T)
    assert init["result"]["capabilities"] == {"tools": {}}
    assert handle({"jsonrpc": "2.0", "method": "notifications/initialized"}, T) is None
    names = {t["name"] for t in handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, T)["result"]["tools"]}
    assert {"plan_route", "accessibility_audit", "floor_plan_svg"} <= names
    call = handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                   "params": {"name": "list_spaces", "arguments": {}}}, T)
    assert len(json.loads(call["result"]["content"][0]["text"])["spaces"]) == 3
    assert handle({"jsonrpc": "2.0", "id": 4, "method": "nope"}, T)["error"]["code"] == -32601
    out = io.StringIO()
    serve(sc, io.StringIO('{"jsonrpc":"2.0","id":9,"method":"ping"}\nnot json\n'), out)
    lines = [json.loads(x) for x in out.getvalue().splitlines()]
    assert lines[0]["id"] == 9 and lines[1]["error"]["code"] == -32700
