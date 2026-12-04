"""Scene graph interop: NetworkX graph and OpenUSD stage.

Following the "semantic point cloud -> scene graph -> OpenUSD" pattern (F. Poux, 3D Geodata Academy):
every object, space, MEP element and system becomes a node / prim carrying its class, confidence and
measurements, and every relation (in, connects_to, supported_by, part_of, serves, next_to, on_top_of,
blocks) becomes an edge / USD relationship, so the same graph can feed NetworkX analysis, an LLM, or
Omniverse / any USD tool.

    to_networkx(scene)            -> networkx.MultiDiGraph          (pip install networkx)
    write_usd(scene, "out.usda")  -> OpenUSD stage (.usda / .usdc)  (pip install usd-core)

Works on metric scene.json (seg3d scene) and imperial scene.json (seg3d voxelize / the app).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

CLASS_COLOURS = {  # display colours (sRGB 0-1) for viewers without materials
    "floor": (0.58, 0.57, 0.55), "wall": (0.77, 0.78, 0.80), "partition": (0.77, 0.78, 0.80),
    "column": (0.51, 0.50, 0.49), "rack": (0.12, 0.31, 0.62), "forklift": (0.93, 0.69, 0.04),
    "pallet": (0.71, 0.55, 0.36), "table": (0.59, 0.45, 0.32), "chair": (0.27, 0.29, 0.32),
    "furniture": (0.47, 0.38, 0.31), "pipe": (0.50, 0.52, 0.54), "conduit": (0.71, 0.73, 0.75),
    "duct": (0.69, 0.71, 0.74), "cable_tray": (0.59, 0.61, 0.64), "light": (0.93, 0.93, 0.90),
    "sprinkler": (0.81, 0.67, 0.33), "diffuser": (0.91, 0.91, 0.90), "hanger": (0.36, 0.37, 0.39),
    "fitting": (0.50, 0.52, 0.54),
}
_SCALAR = (int, float, str, bool)


def _units(scene: dict) -> tuple[str, float]:
    """('m' | 'ft', metres per unit); imperial scenes measure z from the floor."""
    return ("ft", 0.3048) if scene.get("meta", {}).get("units") == "ft" else ("m", 1.0)


def _val(d: dict, key: str) -> Any:
    """d['<key>_m'] or d['<key>_ft'] (whichever the scene's units wrote)."""
    return d.get(f"{key}_m", d.get(f"{key}_ft"))


def _flat_attrs(o: dict) -> dict[str, Any]:
    out = {k: v for k, v in o.items() if isinstance(v, _SCALAR)}
    for k, v in (o.get("mep") or {}).items():
        if isinstance(v, _SCALAR) and v is not None:
            out[f"mep_{k}"] = v
    if o.get("dims"):
        out.update({f"dim_{k}": v for k, v in o["dims"].items()})
    if "rack" in o:
        out.update({f"rack_{k}": v for k, v in o["rack"].items() if isinstance(v, _SCALAR)})
    return out


# ------------------------------------------------------------------ NetworkX
def to_networkx(scene: dict):
    """MultiDiGraph: nodes = objects, spaces, doors, aisles, systems (attribute `kind`); edges = relations
    (attribute `p`, plus width / gap where the relation carries one)."""
    import networkx as nx

    G = nx.MultiDiGraph(name=scene.get("meta", {}).get("name", "scan"), units=_units(scene)[0])
    for o in scene.get("objects", []):
        G.add_node(o["id"], kind="mep_element" if "mep" in o else "object", **_flat_attrs(o))
    for sp in scene.get("spaces", []):
        G.add_node(sp["id"], kind="space", **{k: v for k, v in sp.items() if isinstance(v, _SCALAR)})
    for d in scene.get("doors", []):
        G.add_node(d["id"], kind="door", **{k: v for k, v in d.items() if isinstance(v, _SCALAR)})
    for a in scene.get("aisles", []):
        G.add_node(a["id"], kind="aisle", **{k: v for k, v in a.items() if isinstance(v, _SCALAR)})
    for sy in scene.get("systems", []):
        G.add_node(sy["id"], kind="system", **{k: v for k, v in sy.items() if isinstance(v, _SCALAR)})
    for r in scene.get("relations", []):
        G.add_edge(r["s"], r["o"], key=r["p"], p=r["p"], **{k: v for k, v in r.items() if k not in ("s", "p", "o") and isinstance(v, _SCALAR)})
    for o in scene.get("objects", []):  # hangers record what they hold, not always mirrored in relations
        for h in (o.get("mep") or {}).get("holds", []):
            if not G.has_edge(h, o["id"], key="supported_by"):
                G.add_edge(h, o["id"], key="supported_by", p="supported_by")
    return G


def write_graph(scene: dict, path: str | Path) -> Path:
    """GraphML (.graphml, opens in Gephi / yEd / NetworkX) or node-link JSON (.json)."""
    import json

    import networkx as nx
    from networkx.readwrite import json_graph

    path = Path(path)
    G = to_networkx(scene)
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(json_graph.node_link_data(G, edges="links")), encoding="utf-8")
    else:
        nx.write_graphml(G, path)
    return path


# ------------------------------------------------------------------ OpenUSD
def _name(s: str) -> str:
    n = re.sub(r"[^A-Za-z0-9_]", "_", str(s))
    return n if n and not n[0].isdigit() else f"_{n}"


def write_usd(scene: dict, path: str | Path) -> Path:
    """OpenUSD stage of the scene graph (Z-up). One prim per object / MEP element (a box, or a cylinder
    for round pipe and duct runs) under /World/{Structure,Objects,MEP/<system>,Spaces}, with:
      semantics:class, semantics:confidence      the class and its confidence
      vm:*                                       measurements (size, length, elevations, rack slots...)
      rel vm:partOf / vm:connectsTo / vm:supportedBy / vm:in / vm:serves / vm:nextTo / vm:onTopOf / vm:blocks
    customLayerData records the source scan and the units."""
    from pxr import Gf, Sdf, Usd, UsdGeom

    path = Path(path)
    units, mpu = _units(scene)
    imperial = units == "ft"
    fz = 0.0 if imperial else scene["envelope"]["floor_z"]  # imperial scenes already measure z from the floor
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, mpu)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    stage.GetRootLayer().customLayerData = {"source": str(scene.get("meta", {}).get("name", "")), "units": units,
                                            "generator": "seg3d VoxelMind scene graph"}
    for grp in ("Structure", "Objects", "MEP", "Spaces"):
        UsdGeom.Scope.Define(stage, f"/World/{grp}")
    systems = {sy["id"]: sy for sy in scene.get("systems", [])}
    for sid, sy in systems.items():
        x = UsdGeom.Xform.Define(stage, f"/World/MEP/{_name(sid)}")
        p = x.GetPrim()
        p.CreateAttribute("semantics:class", Sdf.ValueTypeNames.String).Set(sy["type"])
        p.CreateAttribute("semantics:confidence", Sdf.ValueTypeNames.Float).Set(float(sy.get("confidence", 0)))
        p.CreateAttribute("vm:label", Sdf.ValueTypeNames.String).Set(sy["label"])
        if _val(sy, "length") is not None:
            p.CreateAttribute("vm:length", Sdf.ValueTypeNames.Float).Set(float(_val(sy, "length")))
        c = sy.get("colour", "#888888").lstrip("#")
        p.CreateAttribute("vm:colour", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))))

    paths: dict[str, str] = {}

    def box(prim_path: str, mn, mx):
        cube = UsdGeom.Cube.Define(stage, prim_path)
        cube.CreateSizeAttr(1.0)
        xf = UsdGeom.XformCommonAPI(cube)
        xf.SetTranslate(Gf.Vec3d((mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2 - fz))
        xf.SetScale(Gf.Vec3f(*(max(float(b - a), 1e-3) for a, b in zip(mn, mx))))
        return cube

    for o in scene.get("objects", []):
        m = o.get("mep")
        if m:
            parent = f"/World/MEP/{_name(m['system'])}" if m.get("system") in systems else "/World/MEP"
        elif o["class"] in ("column", "partition"):
            parent = "/World/Structure"
        else:
            parent = "/World/Objects"
        pp = f"{parent}/{_name(o['id'])}"
        d = _val(m, "diameter") if m else None
        if m and m.get("shape") == "round" and d and m.get("start") and m.get("end"):
            a, b = m["start"], m["end"]
            cyl = UsdGeom.Cylinder.Define(stage, pp)
            ax = m.get("axis", "z").upper()
            cyl.CreateAxisAttr(ax)
            cyl.CreateRadiusAttr(float(d) / 2)
            cyl.CreateHeightAttr(float(max(abs(b[i] - a[i]) for i in range(3))))
            UsdGeom.XformCommonAPI(cyl).SetTranslate(Gf.Vec3d((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2 - fz))
            geom = cyl
        else:
            geom = box(pp, o["bbox_min"], o["bbox_max"])
        geom.CreateDisplayColorAttr([Gf.Vec3f(*CLASS_COLOURS.get(o["class"], (0.6, 0.6, 0.6)))])
        p = geom.GetPrim()
        p.CreateAttribute("semantics:class", Sdf.ValueTypeNames.String).Set(o["class"])
        p.CreateAttribute("semantics:confidence", Sdf.ValueTypeNames.Float).Set(float(o.get("confidence", 0)))
        p.CreateAttribute("vm:id", Sdf.ValueTypeNames.String).Set(o["id"])
        for k, v in _flat_attrs(o).items():
            if k in ("id", "class", "confidence") or v is None:
                continue
            tn = (Sdf.ValueTypeNames.Bool if isinstance(v, bool) else Sdf.ValueTypeNames.Int if isinstance(v, int)
                  else Sdf.ValueTypeNames.Float if isinstance(v, float) else Sdf.ValueTypeNames.String)
            p.CreateAttribute(f"vm:{_name(k)}", tn).Set(v)
        paths[o["id"]] = pp

    for sp in scene.get("spaces", []):
        pp = f"/World/Spaces/{_name(sp['id'])}"
        mn, mx = sp["bbox_min"], sp["bbox_max"]
        cube = box(pp, [mn[0], mn[1], fz], [mx[0], mx[1], fz + 0.02 / mpu])
        UsdGeom.Imageable(cube).CreatePurposeAttr(UsdGeom.Tokens.guide)  # a footprint, not geometry
        p = cube.GetPrim()
        p.CreateAttribute("semantics:class", Sdf.ValueTypeNames.String).Set("space")
        area = _val(sp, "area") if "area_m2" not in sp else sp["area_m2"]
        area = sp.get("area_m2", sp.get("area_ft2", area))
        if area is not None:
            p.CreateAttribute("vm:area", Sdf.ValueTypeNames.Float).Set(float(area))
        paths[sp["id"]] = pp
    for sid in systems:
        paths[sid] = f"/World/MEP/{_name(sid)}"

    rel_name = {"part_of": "vm:partOf", "connects_to": "vm:connectsTo", "supported_by": "vm:supportedBy",
                "in": "vm:in", "serves": "vm:serves", "next_to": "vm:nextTo", "on_top_of": "vm:onTopOf"}
    for r in scene.get("relations", []):
        name = rel_name.get(r["p"])
        if not name or r["s"] not in paths or r["o"] not in paths:
            continue
        prim = stage.GetPrimAtPath(paths[r["s"]])
        rel = prim.GetRelationship(name) or prim.CreateRelationship(name, custom=True)
        rel.AddTarget(Sdf.Path(paths[r["o"]]))
    stage.GetRootLayer().Save()
    return path
