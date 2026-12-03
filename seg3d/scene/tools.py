"""Deterministic spatial tools over a scene graph.

The language model never measures: it picks tools, these compute every number.
All coordinates are in the scene's Z-up frame (see scene["frame"]).
"""

from __future__ import annotations

import base64
import math
from typing import Any, Callable

import numpy as np


def _r2(x: float) -> float:
    return round(float(x), 2)


class SceneTools:
    def __init__(self, scene: dict[str, Any]):
        self.S = scene
        g = scene["floor_grid"]
        self.cell, self.nx, self.ny = g["cell"], g["nx"], g["ny"]
        bits = np.unpackbits(np.frombuffer(base64.b64decode(g["occupied_bits"]), np.uint8))
        self.occ = bits[: self.nx * self.ny].reshape(self.ny, self.nx).astype(bool)   # [j, i]
        self.top = np.frombuffer(base64.b64decode(g["top_height_dm"]), np.uint8).reshape(self.ny, self.nx) / 10.0
        self.ox, self.oy = scene["meta"]["grid_origin"][:2]
        self.by_id = {o["id"]: o for o in scene["objects"]}
        self.fns: dict[str, Callable[..., Any]] = {name: getattr(self, name) for name, _, _ in TOOL_DEFS}

    # ---- helpers
    @staticmethod
    def _slim(o: dict) -> dict:
        out = {k: o[k] for k in ("id", "class", "confidence", "centroid", "dims")}
        if o.get("parts"):
            out["parts"] = o["parts"]
        if "rack" in o:
            r = o["rack"]
            out.update(utilization=r["utilization"], slots_occupied=r["slots_occupied"], slots_total=r["slots_total"])
        return out

    @staticmethod
    def _gap(a: dict, b: dict) -> float:
        s = 0.0
        for k in range(3):
            d = max(0.0, a["bbox_min"][k] - b["bbox_max"][k], b["bbox_min"][k] - a["bbox_max"][k])
            s += d * d
        return math.sqrt(s)

    def call(self, name: str, args: dict | None = None) -> Any:
        if name not in self.fns:
            return {"error": f"unknown tool {name}"}
        try:
            return self.fns[name](**(args or {}))
        except TypeError as exc:
            return {"error": f"bad arguments for {name}: {exc}"}

    # ---- tools
    def get_scene_summary(self) -> dict:
        S = self.S
        racks = [o for o in S["objects"] if "rack" in o]
        return {"name": S["meta"]["name"], "pipeline": S["meta"].get("pipeline"), "envelope": S["envelope"],
                "counts": S["counts"], "racks": [self._slim(o) for o in racks],
                "aisles": len(S["aisles"]), "doors": len(S["doors"]),
                "free_floor_m2": S["floor_grid"]["free_area_m2"],
                "total_slots": sum(o["rack"]["slots_total"] for o in racks),
                "occupied_slots": sum(o["rack"]["slots_occupied"] for o in racks)}

    def list_objects(self, **kw) -> dict:
        c = kw.get("class") or kw.get("cls")
        return {"objects": [self._slim(o) for o in self.S["objects"] if not c or o["class"] == c]}

    def get_object(self, id: str) -> dict:
        o = self.by_id.get(str(id).upper())
        if not o:
            return {"error": f"unknown id {id}"}
        out = {k: v for k, v in o.items() if k != "rack"}
        if "rack" in o:
            out["rack"] = {k: v for k, v in o["rack"].items() if k != "slots"}
        return out

    def rack_utilization(self, id: str | None = None, level: int | None = None) -> dict:
        out = []
        for o in self.S["objects"]:
            if "rack" not in o or (id and o["id"] != str(id).upper()):
                continue
            r = o["rack"]
            sl = [s for s in r["slots"] if not level or s["level"] == int(level)]
            lv: dict[int, list[int]] = {}
            for s in r["slots"]:
                lv.setdefault(s["level"], [0, 0])
                lv[s["level"]][1] += 1
                lv[s["level"]][0] += int(s["occupied"])
            occ = sum(s["occupied"] for s in sl)
            out.append({"id": o["id"], "bays": r["bays"], "levels": r["levels"], "sides": r["sides"],
                        "bay_width": r["bay_width"], "beam_heights": r["beam_heights"], "occupied": occ,
                        "total": len(sl), "utilization": _r2(occ / max(len(sl), 1)),
                        "by_level": {str(k): f"{v[0]}/{v[1]}" for k, v in sorted(lv.items())}})
        return {"racks": out}

    def find_empty_slots(self, rack_id: str | None = None, level: int | None = None, limit: int = 20) -> dict:
        out = []
        for o in self.S["objects"]:
            if "rack" not in o or (rack_id and o["id"] != str(rack_id).upper()):
                continue
            for s in o["rack"]["slots"]:
                if not s["occupied"] and (not level or s["level"] == int(level)):
                    out.append({"rack": o["id"], "bay": s["bay"], "level": s["level"], "side": s["side"],
                                "pos": s["pos"], "center": s["center"]})
        limit = int(limit)
        return {"count": len(out), "slots": out[:limit], "truncated": len(out) > limit}

    def get_aisles(self) -> dict:
        return {"aisles": self.S["aisles"]}

    def get_doors(self) -> dict:
        return {"doors": self.S["doors"]}

    def distance_between(self, a: str, b: str) -> dict:
        A, B = self.by_id.get(str(a).upper()), self.by_id.get(str(b).upper())
        if not A or not B:
            return {"error": "unknown id"}
        c = math.dist(A["centroid"], B["centroid"])
        return {"a": A["id"], "b": B["id"], "surface_gap_m": _r2(self._gap(A, B)), "centroid_distance_m": _r2(c)}

    def objects_near(self, x: float, y: float, radius: float = 3) -> dict:
        res = []
        for o in self.S["objects"]:
            dx = max(0.0, o["bbox_min"][0] - x, x - o["bbox_max"][0])
            dy = max(0.0, o["bbox_min"][1] - y, y - o["bbox_max"][1])
            d = math.hypot(dx, dy)
            if d <= radius:
                res.append({**self._slim(o), "distance_m": _r2(d)})
        return {"objects": sorted(res, key=lambda r: r["distance_m"])}

    def clearance_at(self, x: float, y: float) -> dict:
        i = int((float(x) - self.ox) // self.cell)
        j = int((float(y) - self.oy) // self.cell)
        if not (0 <= i < self.nx and 0 <= j < self.ny):
            return {"error": "outside scan"}
        h = float(self.top[j, i])
        return {"x": x, "y": y, "top_of_objects_m": _r2(h),
                "free_height_m": _r2(self.S["envelope"]["clear_height"] - h), "floor_occupied": bool(self.occ[j, i])}

    def find_free_floor(self, width: float, depth: float, limit: int = 5) -> dict:
        occ = self.occ.astype(np.int32)
        sat = np.zeros((self.ny + 1, self.nx + 1), np.int64)
        sat[1:, 1:] = occ.cumsum(0).cumsum(1)
        taken = np.zeros_like(self.occ)
        res = []
        for W, D in ((width, depth), (depth, width)):
            w = math.ceil(W / self.cell) + 2
            h = math.ceil(D / self.cell) + 2
            for j in range(0, self.ny - h + 1, 2):
                for i in range(0, self.nx - w + 1, 2):
                    if len(res) >= int(limit):
                        break
                    if sat[j + h, i + w] - sat[j, i + w] - sat[j + h, i] + sat[j, i]:
                        continue
                    if taken[j:j + h, i:i + w].any():
                        continue
                    taken[j:j + h, i:i + w] = True
                    x0 = self.ox + (i + 1) * self.cell
                    y0 = self.oy + (j + 1) * self.cell
                    res.append({"x_min": _r2(x0), "y_min": _r2(y0), "x_max": _r2(x0 + W), "y_max": _r2(y0 + D)})
        return {"requested": {"width": width, "depth": depth}, "margin_m": self.cell, "found": len(res), "areas": res}

    def check_vehicle_routes(self, vehicle_width: float, safety_margin: float = 0.3) -> dict:
        need = float(vehicle_width) + 2 * float(safety_margin)
        return {"vehicle_width": vehicle_width, "safety_margin": safety_margin,
                "aisles": [{"id": a["id"], "between": a["between"], "width": a["width"],
                            "effective_width": a["effective_width"], "obstructions": a["obstructions"],
                            "passable_nominal": a["width"] >= need, "passable_now": a["effective_width"] >= need}
                           for a in self.S["aisles"]],
                "doors": [{"id": d["id"], "width": d["width"], "height": d["height"], "passable": d["width"] >= need}
                          for d in self.S["doors"]]}


def _schema(props: dict | None = None, req: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props or {}, "required": req or []}


_N, _S = {"type": "number"}, {"type": "string"}
TOOL_DEFS: list[tuple[str, str, dict]] = [
    ("get_scene_summary", "Overview: envelope, class counts, racks, totals, free floor area.", _schema()),
    ("list_objects", "List detected objects, optionally filtered by class (column, rack, forklift, pallet, furniture, object, unclassified).", _schema({"class": _S})),
    ("get_object", "Full details of one object by id (e.g. R2, F1, P3), including the segmentation parts it contains.", _schema({"id": _S}, ["id"])),
    ("rack_utilization", "Pallet-slot occupancy per rack, overall and by level. Optional rack id and level (1 = floor level).", _schema({"id": _S, "level": _N})),
    ("find_empty_slots", "List empty pallet positions, optionally for one rack and/or level.", _schema({"rack_id": _S, "level": _N, "limit": _N})),
    ("get_aisles", "Aisles between rack rows: width, length, obstructions, effective width.", _schema()),
    ("get_doors", "Openings detected in walls (dock doors) with width and height.", _schema()),
    ("distance_between", "Surface gap and centroid distance between two objects.", _schema({"a": _S, "b": _S}, ["a", "b"])),
    ("objects_near", "Objects within radius (m) of a floor position x, y.", _schema({"x": _N, "y": _N, "radius": _N}, ["x", "y"])),
    ("clearance_at", "Height of objects and free height to the ceiling at a floor position x, y.", _schema({"x": _N, "y": _N}, ["x", "y"])),
    ("find_free_floor", "Find open floor rectangles of width x depth metres (staging areas).", _schema({"width": _N, "depth": _N, "limit": _N}, ["width", "depth"])),
    ("check_vehicle_routes", "Which aisles and doors a vehicle of the given width (m) can pass, nominal and with current obstructions.", _schema({"vehicle_width": _N, "safety_margin": _N}, ["vehicle_width"])),
]


def collect_highlights(results: list[Any], scene: dict[str, Any]) -> dict[str, Any]:
    """Turn tool results into viewer highlights, in the ORIGINAL coordinate frame.

    Returns {object_ids, part_ids, boxes:[{id,min,max}], markers:[[x,y,z]], areas:[{min,max}]}.
    """
    ids: set[str] = set()
    markers: list[list[float]] = []
    areas: list[tuple[float, float, float, float]] = []

    def walk(v: Any) -> None:
        if isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, dict):
            if isinstance(v.get("id"), str) and v["id"][:1] in "RCFPUO" and v["id"][1:].isdigit():
                ids.add(v["id"])
            if isinstance(v.get("rack"), str):
                ids.add(v["rack"])
            for k in ("between", "obstructions"):
                if isinstance(v.get(k), list):
                    ids.update(x for x in v[k] if isinstance(x, str))
            c = v.get("center")
            if isinstance(c, list) and len(c) == 3:
                markers.append(c)
            elif isinstance(c, list) and len(c) == 2 and "width" in v:
                markers.append([c[0], c[1], scene["envelope"]["floor_z"] + v.get("height", 3) / 2])
            if "x_min" in v:
                areas.append((v["x_min"], v["y_min"], v["x_max"], v["y_max"]))
            for x in v.values():
                walk(x)

    for r in results:
        walk(r)
    R = np.array(scene["frame"]["rotation_to_zup"], dtype=np.float64)
    back = lambda p: (np.asarray(p, dtype=np.float64) @ R).tolist()  # noqa: E731  (zup -> original)

    def box(mn, mx):
        c = np.array([[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])])
        o = c @ R
        return [round(float(v), 3) for v in o.min(0)], [round(float(v), 3) for v in o.max(0)]

    by_id = {o["id"]: o for o in scene["objects"]}
    boxes, parts = [], []
    for i in sorted(ids):
        o = by_id.get(i)
        if not o:
            continue
        mn, mx = box(o["bbox_min"], o["bbox_max"])
        boxes.append({"id": i, "min": mn, "max": mx})
        parts.extend(o.get("parts", []))
    fz = scene["envelope"]["floor_z"]
    return {"object_ids": sorted(i for i in ids if i in by_id), "part_ids": sorted(set(parts)), "boxes": boxes,
            "markers": [[round(v, 3) for v in back(m)] for m in markers[:200]],
            "areas": [dict(zip(("min", "max"), box((a[0], a[1], fz), (a[2], a[3], fz + 0.05)))) for a in areas]}
