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
        ob = g.get("overhead_bottom_cm")
        ov = (np.frombuffer(base64.b64decode(ob), "<u2").reshape(self.ny, self.nx).astype(float) if ob
              else np.full((self.ny, self.nx), 65535.0))
        self.over = np.where(ov >= 65535, np.inf, ov / 100.0)
        self.systems = {sy["id"]: sy for sy in scene.get("systems", [])}
        self.ox, self.oy = scene["meta"]["grid_origin"][:2]
        self.by_id = {o["id"]: o for o in scene["objects"]}
        self.spaces = {sp["id"]: sp for sp in scene.get("spaces", [])}
        self.doors = {d["id"]: d for d in scene.get("doors", [])}
        sl = g.get("space_labels")
        self.space_lab = (np.frombuffer(base64.b64decode(sl), "<u2").reshape(self.ny, self.nx).astype(np.int32)
                          if sl else np.zeros((self.ny, self.nx), np.int32))
        self._graphs: dict[float, Any] = {}
        self.fns: dict[str, Callable[..., Any]] = {name: getattr(self, name) for name, _, _ in TOOL_DEFS}

    # ---- helpers
    @staticmethod
    def _slim(o: dict) -> dict:
        out = {k: o[k] for k in ("id", "class", "confidence", "centroid", "dims")}
        if o.get("parts"):
            out["parts"] = o["parts"]
        if "mep" in o:
            m = o["mep"]
            out.update({k: m[k] for k in ("system", "size", "length_m", "bottom_elev_m") if m.get(k) is not None})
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
                "mep_systems": [{"id": sy["id"], "type": sy["type"], "elements": len(sy["elements"])} for sy in S.get("systems", [])],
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
        ov = float(self.over[j, i])
        ceil = self.S["envelope"]["clear_height"]
        out = {"x": x, "y": y, "top_of_objects_m": _r2(h), "floor_occupied": bool(self.occ[j, i])}
        if ov < ceil:  # MEP overhead: headroom ends at its underside, not at the roof
            out.update(lowest_overhead_m=_r2(ov), free_height_m=_r2(ov - h), free_height_to_roof_m=_r2(ceil - h))
        else:
            out["free_height_m"] = _r2(ceil - h)
        return out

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

    # ---- understand: spaces + relationships
    def list_spaces(self) -> dict:
        """Spaces (rooms / zones) with area, objects, clutter and connections."""
        out = [{k: sp[k] for k in ("id", "area_m2", "centroid", "objects", "clutter", "connects_to", "max_clear_width_m")}
               for sp in self.S.get("spaces", [])]
        return {"spaces": sorted(out, key=lambda x: -x["clutter"]), "note": "sorted by clutter (object footprint share)"}

    def get_relationships(self, id: str) -> dict:
        key = str(id).upper()
        rel = [r for r in self.S.get("relations", []) if r["s"] == key or r["o"] == key]
        return {"id": key, "relations": rel} if rel else {"error": f"no relations for {id}"}

    def count_in_space(self, space: str, cls: str | None = None, **kw) -> dict:
        sp = self.spaces.get(str(space).upper())
        if not sp:
            return {"error": f"unknown space {space}"}
        c = cls or kw.get("class")
        objs = [self.by_id[i] for i in sp["objects"] if i in self.by_id and (not c or self.by_id[i]["class"] == c)]
        return {"space": sp["id"], "class": c, "count": len(objs), "objects": [self._slim(o) for o in objs]}

    # ---- measure
    def wall_areas(self, space: str | None = None) -> dict:
        """Wall lengths and areas (gross, openings, net). With `space`, walls bounding that space (one face each)."""
        walls = self.S.get("walls", [])
        if space:
            sp = self.spaces.get(str(space).upper())
            if not sp:
                return {"error": f"unknown space {space}"}
            mn, mx = np.array(sp["bbox_min"]) - 0.4, np.array(sp["bbox_max"]) + 0.4
            sel = []
            for w in walls:
                a, b = np.array(w["start"]), np.array(w["end"])
                # portion of the wall segment inside the space's bounding box
                ts = np.linspace(0, 1, 200)
                pts = a + np.outer(ts, b - a)
                inside = np.all((pts >= mn) & (pts <= mx), axis=1)
                if inside.mean() * w["length_m"] < 0.5:
                    continue
                L = inside.mean() * w["length_m"]
                opening = sum(self.doors[d]["width"] * min(self.doors[d]["height"], w["height_m"]) for d in w["doors"]
                              if d in self.doors and np.all((np.array(self.doors[d]["center"]) >= mn) & (np.array(self.doors[d]["center"]) <= mx)))
                sel.append({"id": w["id"], "length_m": _r2(L), "height_m": w["height_m"],
                            "gross_area_m2": _r2(L * w["height_m"]), "openings_m2": _r2(opening),
                            "net_area_m2": _r2(L * w["height_m"] - opening)})
            return {"space": sp["id"], "walls": sel, "net_area_m2": _r2(sum(x["net_area_m2"] for x in sel)),
                    "note": "one face per wall; both faces of a partition belong to the two rooms it separates"}
        return {"walls": walls, "net_area_m2": _r2(sum(w["net_area_m2"] for w in walls))}

    def accessibility_audit(self, door_min_width: float = 0.815, route_min_width: float = 0.915) -> dict:
        """Wheelchair check: door clear widths, aisle widths, and whether every space can be reached."""
        doors = [{"id": d["id"], "wall": d["wall"], "width": d["width"], "pass": d["width"] >= door_min_width}
                 for d in self.S.get("doors", [])]
        aisles = [{"id": a["id"], "effective_width": a["effective_width"], "pass": a["effective_width"] >= route_min_width}
                  for a in self.S.get("aisles", [])]
        reach = self._reachable_spaces(route_min_width, door_min_width)
        issues = ([f"Door {d['id']} is {d['width']} m wide (< {door_min_width} m)" for d in doors if not d["pass"]]
                  + [f"Aisle {a['id']} has {a['effective_width']} m clear (< {route_min_width} m)" for a in aisles if not a["pass"]]
                  + [f"Space {s} cannot be reached with {route_min_width} m clear width" for s in reach["unreachable"]])
        return {"standard": f"doors >= {door_min_width} m clear, routes >= {route_min_width} m (ADA-style defaults)",
                "doors": doors, "aisles": aisles, **reach, "issues": issues, "pass": not issues}

    def _reachable_spaces(self, route_w: float, door_w: float) -> dict:
        sp = self.S.get("spaces", [])
        if not sp:
            return {"reachable": [], "unreachable": []}
        adj = {s["id"]: [c["space"] for c in s["connects_to"] if c["width_m"] >= door_w] for s in sp}
        start = max(sp, key=lambda s: s["area_m2"])["id"]
        seen, todo = {start}, [start]
        while todo:
            for nb in adj[todo.pop()]:
                if nb not in seen:
                    seen.add(nb)
                    todo.append(nb)
        return {"reachable": sorted(seen), "unreachable": sorted(set(adj) - seen), "from": start}

    # ---- plan
    def _resolve(self, ref: Any) -> tuple[np.ndarray, str, np.ndarray | None]:
        """Target -> (goal mask on the grid, name, anchor point or None).

        Doors and [x, y] points are anchors: they may grow up to 2 m to reach usable floor,
        and the route length includes the step from the anchor. Objects use the floor
        around their footprint; spaces use their own floor and never grow.
        """
        g = np.zeros((self.ny, self.nx), bool)
        if isinstance(ref, (list, tuple)) or (isinstance(ref, str) and "," in ref):
            x, y = (float(v) for v in (ref.split(",") if isinstance(ref, str) else ref)[:2])
            i, j = int((x - self.ox) // self.cell), int((y - self.oy) // self.cell)
            if not (0 <= i < self.nx and 0 <= j < self.ny):
                raise ValueError(f"{ref} is outside the scan")
            g[j, i] = True
            return g, f"({x:.1f}, {y:.1f})", np.array([x, y])
        key = str(ref).upper()
        if key in self.by_id:
            o = self.by_id[key]
            pad = max(1, int(0.6 / self.cell))
            i0, j0 = int((o["bbox_min"][0] - self.ox) / self.cell), int((o["bbox_min"][1] - self.oy) / self.cell)
            i1, j1 = int((o["bbox_max"][0] - self.ox) / self.cell), int((o["bbox_max"][1] - self.oy) / self.cell)
            g[max(j0 - pad, 0):j1 + pad + 1, max(i0 - pad, 0):i1 + pad + 1] = True
            return g, key, None
        if key in self.doors:
            c = self.doors[key]["center"]
            i, j = int((c[0] - self.ox) / self.cell), int((c[1] - self.oy) / self.cell)
            g[min(max(j, 0), self.ny - 1), min(max(i, 0), self.nx - 1)] = True
            return g, key, np.array(c[:2], dtype=float)
        if key in self.spaces:
            return self.space_lab == int(key[1:]), key, None
        raise ValueError(f"unknown target {ref}")

    def _graph(self, clear: float):
        from scipy import ndimage
        from scipy.sparse import coo_matrix

        k = round(clear, 3)
        if k in self._graphs:
            return self._graphs[k]
        free = ~self.occ
        # distance from a cell centre to the nearest obstacle *surface* (not its cell centre)
        edt = np.maximum(ndimage.distance_transform_edt(free) * self.cell - self.cell / 2, 0)
        # Inside detected door openings use the door width measured from points (~5 cm),
        # not the grid estimate (conservative by up to one cell per side).
        walls = {w["id"]: w for w in self.S.get("walls", [])}
        jj, ii = np.indices(edt.shape)
        cx = self.ox + (ii + 0.5) * self.cell
        cy = self.oy + (jj + 0.5) * self.cell
        for d in self.S.get("doors", []):
            w = walls.get(d["wall"])
            if not w:
                continue
            t = np.array(w["end"]) - np.array(w["start"])
            t = t / max(np.linalg.norm(t), 1e-9)
            along = (cx - d["center"][0]) * t[0] + (cy - d["center"][1]) * t[1]
            across = -(cx - d["center"][0]) * t[1] + (cy - d["center"][1]) * t[0]
            half = d["width"] / 2
            inside = (np.abs(along) < half) & free
            strip = inside & (np.abs(across) <= 1.5 * self.cell)
            edt[strip] = np.maximum(edt[strip], half - np.abs(along[strip]))
            # approach zone: distance to the jambs, but undo at most one cell of grid bias
            zone = inside & ~strip & (np.abs(across) <= 0.6)
            jamb = np.hypot(half - np.abs(along[zone]), across[zone])
            edt[zone] = np.maximum(edt[zone], np.minimum(jamb, edt[zone] + self.cell))
        T = edt >= clear - 1e-6
        idx = -np.ones(T.shape, np.int64)
        idx[T] = np.arange(int(T.sum()))
        rows, cols, w = [], [], []
        ny, nx = T.shape
        for dj, di, cost in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2))):
            if di >= 0:
                a, b = idx[: ny - dj, : nx - di], idx[dj:, di:]
            else:
                a, b = idx[: ny - dj, 1:], idx[dj:, : nx - 1]
            m = (a >= 0) & (b >= 0)
            rows.append(a[m]); cols.append(b[m]); w.append(np.full(int(m.sum()), cost * self.cell))
        r, c, ww = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
        G = coo_matrix((np.r_[ww, ww], (np.r_[r, c], np.r_[c, r])), shape=(int(T.sum()),) * 2).tocsr()
        from scipy.sparse.csgraph import connected_components
        comp = connected_components(G, directed=False)[1]
        self._graphs[k] = (T, idx, G, edt, comp)
        return self._graphs[k]

    def _shortest(self, start, goal, clear: float):
        # how far (0.5 m steps) a target may grow to reach usable floor: doors 4 m, points and
        # objects 2 m (an object's usable floor sits further out for wider vehicles), spaces 0
        steps = lambda t: 8 if t[1] in self.doors else (4 if (t[2] is not None or t[1] in self.by_id) else 0)  # noqa: E731
        """start / goal: (mask, name, anchor). Returns (length, cells[j, i], edt) or None."""
        from scipy import ndimage
        from scipy.sparse.csgraph import dijkstra

        T, idx, G, edt, comp = self._graph(clear)
        (sm, _, sa), (gm, _, ga) = start, goal
        grow = max(1, int(0.5 / self.cell))
        # anchors grow in 0.5 m steps: [x, y] points up to 2 m, doors up to 4 m (vehicles enter
        # through the whole opening, often past goods staged in front of it)
        s_max, g_max = steps(start), steps(goal)
        box = np.ones((3, 3), bool)  # square growth: reaches past goods staged diagonally in front of doors

        def room_of(t):  # objects / points grow only inside their own space (never through walls)
            if t[1] in self.doors or t[1] in self.spaces:
                return None
            if t[1] in self.by_id and self.by_id[t[1]].get("space") in self.spaces:
                return self.space_lab == int(self.by_id[t[1]]["space"][1:])
            k = np.bincount(self.space_lab[t[0]]).argmax() if t[0].any() else 0
            return self.space_lab == k if k else None

        s_room, g_room = room_of(start), room_of(goal)
        for k in range(max(s_max, g_max) + 1):
            s_nodes, g_nodes = idx[sm & T], idx[gm & T]
            shared = np.intersect1d(comp[s_nodes], comp[g_nodes]) if len(s_nodes) and len(g_nodes) else []
            if len(shared):
                s_nodes = s_nodes[np.isin(comp[s_nodes], shared)]
                g_nodes = g_nodes[np.isin(comp[g_nodes], shared)]
                break
            if k >= max(s_max, g_max):
                return None
            if k < s_max:
                sm = ndimage.binary_dilation(sm, structure=box, iterations=grow, mask=s_room)
            if k < g_max:
                gm = ndimage.binary_dilation(gm, structure=box, iterations=grow, mask=g_room)
        else:
            return None
        dist, pred, _ = dijkstra(G, directed=False, indices=s_nodes, min_only=True, return_predecessors=True)
        best = g_nodes[np.argmin(dist[g_nodes])]
        if not np.isfinite(dist[best]):
            return None
        path = [best]
        while pred[path[-1]] >= 0:
            path.append(pred[path[-1]])
        cells = np.argwhere(T)[path[::-1]]  # (j, i)
        length = float(dist[best])
        to_xy = lambda c: np.array([self.ox + (c[1] + 0.5) * self.cell, self.oy + (c[0] + 0.5) * self.cell])  # noqa: E731
        if sa is not None:
            length += float(np.linalg.norm(to_xy(cells[0]) - sa))
        if ga is not None:
            length += float(np.linalg.norm(to_xy(cells[-1]) - ga))
        return length, cells, edt

    def plan_route(self, start: Any, goal: Any, vehicle_width: float = 0.8, safety_margin: float = 0.2,
                   speed_mps: float = 1.2) -> dict:
        """Shortest route on the floor for a person / wheelchair / vehicle of the given width."""
        try:
            st = self._resolve(start)
            gl = self._resolve(goal)
            sname, gname = st[1], gl[1]
        except ValueError as exc:
            return {"error": str(exc)}
        clear = float(vehicle_width) / 2 + float(safety_margin)
        res = self._shortest(st, gl, clear)
        if res is None:
            lo, hi = 0.0, float(vehicle_width)  # widest vehicle that can make it
            for _ in range(7):
                mid = (lo + hi) / 2
                if self._shortest(st, gl, mid / 2 + float(safety_margin)):
                    lo = mid
                else:
                    hi = mid
            return {"from": sname, "to": gname, "reachable": False, "vehicle_width": vehicle_width,
                    "widest_vehicle_that_fits_m": _r2(lo) if lo > 0.05 else 0.0,
                    "reason": "no path keeps the required clearance from obstacles"}
        length, cells, edt = res
        xy = np.c_[self.ox + (cells[:, 1] + 0.5) * self.cell, self.oy + (cells[:, 0] + 0.5) * self.cell]
        narrow = float(2 * edt[cells[:, 0], cells[:, 1]].min())
        spaces = []
        for j, i in cells:
            k = int(self.space_lab[j, i])
            if k and (not spaces or spaces[-1] != f"S{k}"):
                spaces.append(f"S{k}")
        aisles = [a["id"] for a in self.S.get("aisles", [])
                  if np.any((xy[:, 0] > a["x_range"][0]) & (xy[:, 0] < a["x_range"][1])
                            & (xy[:, 1] > a["y_range"][0]) & (xy[:, 1] < a["y_range"][1]))]
        step = max(1, int(1.0 / self.cell))
        fz = self.S["envelope"]["floor_z"]
        way = [[_r2(x), _r2(y), _r2(fz + 0.3)] for x, y in xy[::step]] + [[_r2(xy[-1, 0]), _r2(xy[-1, 1]), _r2(fz + 0.3)]]
        return {"from": sname, "to": gname, "reachable": True, "vehicle_width": vehicle_width,
                "safety_margin": safety_margin, "length_m": _r2(length), "time_s": round(length / float(speed_mps)),
                "speed_mps": speed_mps, "narrowest_clear_width_m": _r2(narrow),
                "clearance_note": f"floor grid {self.cell} m: widths are conservative by up to {2 * self.cell:g} m except at detected doors (measured from points)", "spaces": spaces, "aisles": aisles,
                "path": way[:150]}


# ---- MEP (systems from seg3d.scene.mep)
def _system_view(self: SceneTools, sy: dict, full: bool = False) -> dict:
    out = {k: sy[k] for k in ("id", "type", "label", "confidence", "counts", "length_m", "lengths_by_size", "lowest_elev_m")}
    if full:
        out["elements"] = [self._slim(self.by_id[e]) for e in sy["elements"] if e in self.by_id and self.by_id[e]["class"] != "hanger"]
        out["hangers"] = sum(1 for e in sy["elements"] if e in self.by_id and self.by_id[e]["class"] == "hanger")
    return out


def list_systems(self: SceneTools, type: str | None = None) -> dict:
    """MEP systems (fire protection, HVAC supply / return, electrical, lighting, plumbing) with sizes and lengths."""
    sys_ = [sy for sy in self.S.get("systems", []) if not type or sy["type"] == type or type.lower() in sy["label"].lower()]
    return {"systems": [_system_view(self, sy) for sy in sys_],
            "note": "lengths_by_size: run length per size; lowest_elev_m: underside of the lowest element above the floor"}


def get_system(self: SceneTools, id: str) -> dict:
    sy = self.systems.get(str(id).upper())
    return _system_view(self, sy, full=True) if sy else {"error": f"unknown system {id}"}


def lowest_overhead(self: SceneTools, x0: float | None = None, y0: float | None = None, x1: float | None = None,
                    y1: float | None = None, aisle: str | None = None) -> dict:
    """Lowest MEP underside over an area (or an aisle id) and the element that sets it."""
    if aisle:
        a = next((a for a in self.S.get("aisles", []) if a["id"] == str(aisle).upper()), None)
        if not a:
            return {"error": f"unknown aisle {aisle}"}
        (x0, x1), (y0, y1) = a["x_range"], a["y_range"]
    if None in (x0, y0, x1, y1):
        return {"error": "give x0, y0, x1, y1 or an aisle id"}
    fz = self.S["envelope"]["floor_z"]
    best = None
    for o in self.S["objects"]:
        if "mep" not in o or o["class"] == "hanger" or o["bbox_min"][2] - fz < 2.2:
            continue
        if o["bbox_max"][0] < x0 or o["bbox_min"][0] > x1 or o["bbox_max"][1] < y0 or o["bbox_min"][1] > y1:
            continue
        z = o["mep"].get("bottom_elev_m", o["bbox_min"][2] - fz)
        if best is None or z < best[0]:
            best = (z, o)
    if best is None:
        return {"area": [x0, y0, x1, y1], "lowest_overhead_m": None, "note": "no MEP over this area"}
    return {"area": [x0, y0, x1, y1], "aisle": aisle, "lowest_overhead_m": _r2(best[0]), "element": self._slim(best[1])}


SceneTools.list_systems = list_systems
SceneTools.get_system = get_system
SceneTools.lowest_overhead = lowest_overhead


def _schema(props: dict | None = None, req: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props or {}, "required": req or []}


_N, _S = {"type": "number"}, {"type": "string"}
TOOL_DEFS: list[tuple[str, str, dict]] = [
    ("get_scene_summary", "Overview: envelope, class counts, racks, totals, free floor area.", _schema()),
    ("list_objects", "List detected objects, optionally filtered by class (column, rack, forklift, pallet, furniture, object, unclassified).", _schema({"class": _S})),
    ("get_object", "Full details of one object by id (e.g. R2, F1, P3, M12), including the segmentation parts it contains; MEP elements (M ids) carry size, length, elevations, system, connects_to, supported_by.", _schema({"id": _S}, ["id"])),
    ("rack_utilization", "Pallet-slot occupancy per rack, overall and by level. Optional rack id and level (1 = floor level).", _schema({"id": _S, "level": _N})),
    ("find_empty_slots", "List empty pallet positions, optionally for one rack and/or level.", _schema({"rack_id": _S, "level": _N, "limit": _N})),
    ("get_aisles", "Aisles between rack rows: width, length, obstructions, effective width.", _schema()),
    ("get_doors", "Openings detected in walls (dock doors) with width and height.", _schema()),
    ("distance_between", "Surface gap and centroid distance between two objects.", _schema({"a": _S, "b": _S}, ["a", "b"])),
    ("objects_near", "Objects within radius (m) of a floor position x, y.", _schema({"x": _N, "y": _N, "radius": _N}, ["x", "y"])),
    ("clearance_at", "Height of objects and free height at a floor position x, y: up to the lowest MEP overhead when there is one, else to the ceiling.", _schema({"x": _N, "y": _N}, ["x", "y"])),
    ("find_free_floor", "Find open floor rectangles of width x depth metres (staging areas).", _schema({"width": _N, "depth": _N, "limit": _N}, ["width", "depth"])),
    ("check_vehicle_routes", "Which aisles and doors a vehicle of the given width (m) can pass, nominal and with current obstructions.", _schema({"vehicle_width": _N, "safety_margin": _N}, ["vehicle_width"])),
    ("list_spaces", "Spaces (rooms / zones) with area, contained objects, clutter score and connections (via doors), most cluttered first.", _schema()),
    ("get_relationships", "Relations of an object or space: in, connects_to, on_top_of, next_to, blocks.", _schema({"id": _S}, ["id"])),
    ("count_in_space", "Count objects in a space, optionally of one class (chair, table, pallet, ...).", _schema({"space": _S, "cls": _S}, ["space"])),
    ("wall_areas", "Wall lengths and areas (gross, openings, net), for the whole scan or the walls around one space (e.g. paint estimates).", _schema({"space": _S})),
    ("accessibility_audit", "Wheelchair audit: door clear widths, aisle widths, and which spaces are reachable. Defaults: doors 0.815 m, routes 0.915 m.", _schema({"door_min_width": _N, "route_min_width": _N})),
    ("list_systems", "MEP systems found overhead: fire protection (sprinkler), HVAC supply / return air, electrical (tray, conduit), lighting, plumbing; element counts, sizes, lengths by size, lowest elevation.", _schema({"type": _S})),
    ("get_system", "One MEP system by id (FP1, HS1, HR1, EL1, LT1, PL1) with every element: size, length, bottom elevation.", _schema({"id": _S}, ["id"])),
    ("lowest_overhead", "Lowest MEP underside over a floor rectangle x0, y0, x1, y1 or over an aisle id (A2), with the element that sets it (forklift mast / headroom checks).", _schema({"x0": _N, "y0": _N, "x1": _N, "y1": _N, "aisle": _S})),
    ("plan_route", "Shortest floor route between two targets (object, door or space id, or [x, y]) for a given width; returns length, time, narrowest point, spaces and aisles crossed, and the path. If blocked, the widest vehicle that fits.", _schema({"start": {}, "goal": {}, "vehicle_width": _N, "safety_margin": _N, "speed_mps": _N}, ["start", "goal"])),
]


def collect_highlights(results: list[Any], scene: dict[str, Any]) -> dict[str, Any]:
    """Turn tool results into viewer highlights, in the ORIGINAL coordinate frame.

    Returns {object_ids, part_ids, boxes:[{id,min,max}], markers:[[x,y,z]], areas:[{min,max}]}.
    """
    ids: set[str] = set()
    space_ids: set[str] = set()
    spaces_by_id = {sp["id"]: sp for sp in scene.get("spaces", [])}
    markers: list[list[float]] = []
    areas: list[tuple[float, float, float, float]] = []

    doors_by_id = {d["id"]: d for d in scene.get("doors", [])}
    door_ids: set[str] = set()
    systems_by_id = {sy["id"]: sy for sy in scene.get("systems", [])}

    def walk(v: Any) -> None:
        if isinstance(v, str):
            if v in spaces_by_id:
                space_ids.add(v)
            elif v in doors_by_id:
                door_ids.add(v)
            return
        if isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, dict):
            if isinstance(v.get("id"), str) and v["id"][:1] in "RCFPUOWHTM" and v["id"][1:].isdigit():
                ids.add(v["id"])
            if isinstance(v.get("id"), str) and v["id"] in systems_by_id and "elements" in v:
                ids.update(e for e in systems_by_id[v["id"]]["elements"])
            if isinstance(v.get("element"), dict) and isinstance(v["element"].get("id"), str):
                ids.add(v["element"]["id"])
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
            if isinstance(v.get("path"), list):
                markers.extend(p for p in v["path"] if isinstance(p, list) and len(p) == 3)
            for k in ("space", "from", "to"):
                if isinstance(v.get(k), str) and v[k] in spaces_by_id:
                    space_ids.add(v[k])
            if isinstance(v.get("id"), str) and v["id"] in spaces_by_id:
                space_ids.add(v["id"])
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
    for did in sorted(door_ids):
        d = doors_by_id[did]
        markers.append([d["center"][0], d["center"][1], fz + min(d.get("height", 2.0), 2.0) / 2])
    for sid in sorted(space_ids):
        sp = spaces_by_id[sid]
        areas.append((*sp["bbox_min"], *sp["bbox_max"]))
    return {"space_ids": sorted(space_ids), "door_ids": sorted(door_ids), "object_ids": sorted(i for i in ids if i in by_id), "part_ids": sorted(set(parts)), "boxes": boxes,
            "markers": [[round(v, 3) for v in back(m)] for m in markers[:200]],
            "areas": [dict(zip(("min", "max"), box((a[0], a[1], fz), (a[2], a[3], fz + 0.05)))) for a in areas]}
