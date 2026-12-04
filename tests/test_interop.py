"""Scene graph -> NetworkX / OpenUSD (skipped when networkx / usd-core are not installed)."""

import json

import pytest

from seg3d.scene import build_scene
from seg3d.scene.render import to_imperial
from seg3d.scene.synth import make_warehouse


@pytest.fixture(scope="module")
def scene():
    xyz, *_ = make_warehouse(7, 0.7)
    return build_scene(xyz, include_voxels=False)[0]


def test_networkx_graph(scene, tmp_path):
    nx = pytest.importorskip("networkx")
    from seg3d.scene.interop import to_networkx, write_graph

    G = to_networkx(scene)
    kinds = {d["kind"] for _, d in G.nodes(data=True)}
    assert {"object", "mep_element", "space", "system", "door", "aisle"} <= kinds
    fp = [n for n, d in G.nodes(data=True) if d.get("mep_system") == "FP1" and d.get("class") != "hanger"]
    assert nx.is_connected(G.subgraph(fp).to_undirected())          # the sprinkler system is one network
    assert G.has_edge(fp[0], "FP1", key="part_of")
    write_graph(scene, tmp_path / "g.graphml")
    assert json.loads(write_graph(scene, tmp_path / "g.json").read_text())["links"]


@pytest.mark.parametrize("imperial", [False, True])
def test_usd_stage(scene, tmp_path, imperial):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    from seg3d.scene.interop import write_usd

    sc = to_imperial(scene) if imperial else scene
    st = Usd.Stage.Open(str(write_usd(sc, tmp_path / "s.usda")))
    assert UsdGeom.GetStageUpAxis(st) == UsdGeom.Tokens.z
    assert UsdGeom.GetStageMetersPerUnit(st) == pytest.approx(0.3048 if imperial else 1.0)
    branch = next(o for o in scene["objects"] if o["class"] == "pipe" and o["mep"].get("nominal") == '1-1/4"')
    p = st.GetPrimAtPath(f"/World/MEP/FP1/{branch['id']}")
    assert p.GetTypeName() == "Cylinder" and p.GetAttribute("semantics:class").Get() == "pipe"
    assert p.GetRelationship("vm:partOf").GetTargets()[0].name == "FP1"
    assert p.GetRelationship("vm:supportedBy").GetTargets()
    r = st.GetPrimAtPath("/World/Objects/R1")
    assert r.GetAttribute("vm:rack_slots_total").Get() == 80
    assert sum(1 for x in st.Traverse() if x.GetAttribute("semantics:class").Get() == "sprinkler") == 80
