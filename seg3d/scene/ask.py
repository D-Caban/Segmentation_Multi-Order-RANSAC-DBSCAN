"""Answer plain-language questions about a scene graph.

Two modes, same tools and same numbers:
  * "claude"  — Claude picks tools (Anthropic Messages API, tool use). Used when
                ANTHROPIC_API_KEY is set. Model: VOXELMIND_MODEL (default claude-sonnet-5-5).
  * "rules"   — deterministic keyword router. Always available, no network.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

from .tools import TOOL_DEFS, SceneTools, collect_highlights

API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = "claude-sonnet-5-5"


def system_prompt(tools: SceneTools) -> str:
    S = tools.S
    fp = S["envelope"]["footprint"]
    return (
        "You are VoxelMind, a spatial analyst answering questions about one 3D scan. The scan was segmented "
        "into structure (floor, walls, ceiling) and objects, voxelized, and turned into a scene graph.\n"
        f"Coordinates are metres in a Z-up frame: x spans {fp[0]} m, y spans {fp[1]} m, z is height. "
        "Rack levels: 1 = floor level; sides A/B are the halves of a back-to-back row.\n"
        "Ids: R rack, C column, F forklift, P pallet, T table, H chair, O object, W partition wall, "
        "E exterior wall, D door/opening, A aisle, S space (room/zone), M MEP element (pipe, duct, cable tray, "
        "conduit, light, sprinkler head, diffuser, hanger, fitting). MEP systems: FP fire protection, HS HVAC supply, "
        "HR HVAC return, EL electrical, LT lighting, PL plumbing; pipe sizes are nominal inches (from the measured "
        "outside diameter), ducts and trays width x height in inches, elevations are metres above the floor. Relations link objects to spaces "
        "and spaces to each other through doors; use them to reason about where things are and how to get there. "
        "For routes pick a sensible width: walking person 0.6 m, wheelchair 0.7 m + 0.05 m margin, "
        "pallet truck 0.9 m, forklift / reach truck 1.2-1.5 m + 0.3 m margin.\n"
        "Rules: get every number from the tools, never estimate or invent one. Cite object ids (R1, F2, P3, D1, A2). "
        "If the tools cannot answer, say what is missing. Mention classification confidence when it matters. "
        "Plain sentences, under 120 words, no headings.\n"
        f"Scene summary: {json.dumps(tools.get_scene_summary())}"
    )


def ask_claude(question: str, tools: SceneTools, *, history: list[dict] | None = None,
               api_key: str | None = None, model: str | None = None, max_rounds: int = 6) -> dict[str, Any]:
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    model = model or os.environ.get("VOXELMIND_MODEL", DEFAULT_MODEL)
    defs = [{"name": n, "description": d, "input_schema": s} for n, d, s in TOOL_DEFS]
    messages = list(history or []) + [{"role": "user", "content": question}]
    used, results, trace = [], [], []
    for _ in range(max_rounds):
        body = json.dumps({"model": model, "max_tokens": 1024, "system": system_prompt(tools),
                           "tools": defs, "messages": messages}).encode()
        req = urllib.request.Request(API_URL, data=body, method="POST", headers={
            "content-type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                msg = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Claude API error {exc.code}: {exc.read()[:300]!r}") from exc
        messages.append({"role": "assistant", "content": msg["content"]})
        calls = [b for b in msg["content"] if b.get("type") == "tool_use"]
        if msg.get("stop_reason") != "tool_use" or not calls:
            text = "".join(b.get("text", "") for b in msg["content"] if b.get("type") == "text").strip()
            return {"answer": text, "mode": "claude", "model": model, "tools": used, "results": results, "trace": trace}
        out = []
        for c in calls:
            res = tools.call(c["name"], c.get("input") or {})
            used.append(c["name"])
            trace.append({"tool": c["name"], "args": c.get("input") or {},
                          "ok": not (isinstance(res, dict) and "error" in res)})
            results.append(res)
            out.append({"type": "tool_result", "tool_use_id": c["id"], "content": json.dumps(res)[:30000]})
        messages.append({"role": "user", "content": out})
    return {"answer": "I could not finish within the tool-call limit.", "mode": "claude", "model": model,
            "tools": used, "results": results, "trace": trace}


def ask_rules(question: str, T: SceneTools) -> dict[str, Any]:
    q = question.strip()
    s = q.lower()
    S = T.S
    ID = r"\b([RCFPUOWHTSDEAM]\d+)\b"
    m_id = re.search(ID, q, re.I)
    oid = m_id.group(1).upper() if m_id else None
    m_lv = re.search(r"level\s*(\d)", s)
    lv = int(m_lv.group(1)) if m_lv else (1 if re.search(r"floor[- ]level|ground level|bottom", s) else None)
    # numbers that are not part of an id like D1 / R3 (ids are handled separately)
    nums = [float(x) for x in re.findall(r"(?<![a-z\d.])\d+(?:\.\d+)?", s)]
    widths = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*m\b(?!²)", s)]

    def done(tools: list[str], results: list[Any], text: str) -> dict[str, Any]:
        return {"answer": text, "mode": "rules", "tools": tools, "results": results,
                "trace": [{"tool": t, "ok": True} for t in tools]}

    # ---- plan: routes
    if re.search(r"\broute\b|\bpath\b|way (from|to)|get (from|to)|go from|how (long|far) .*(from|to)", s):
        ids = [x.upper() for x in re.findall(ID, q, re.I)]
        coords = [[float(a), float(b)] for a, b in re.findall(r"\(?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)?", q)]
        targets = ids + coords
        if len(targets) >= 2:
            if re.search(r"wheelchair", s):
                w, m = 0.7, 0.05  # needs a 0.80 m opening (doors >= 0.815 m clear pass)
            elif re.search(r"forklift|reach truck|truck|vehicle", s):
                w, m = next((n for n in widths if 0.5 < n <= 6), 1.5), 0.3
            else:
                w, m = next((n for n in widths if 0.3 < n <= 6), 0.6), 0.1
            r = T.plan_route(targets[0], targets[1], vehicle_width=w, safety_margin=m)
            if "error" in r:
                return done(["plan_route"], [], r["error"])
            if not r["reachable"]:
                return done(["plan_route"], [r], f"No route from {r['from']} to {r['to']} for a {w:g} m wide user with "
                            f"{m:g} m margin. The widest that fits is about {r['widest_vehicle_that_fits_m']} m.")
            via = " → ".join(r["spaces"]) if len(r["spaces"]) > 1 else ""
            return done(["plan_route"], [r], f"Route {r['from']} → {r['to']} for a {w:g} m wide user: {r['length_m']} m, "
                        f"about {r['time_s']} s at {r['speed_mps']} m/s. Narrowest point {r['narrowest_clear_width_m']} m."
                        + (f" Through {via}." if via else "") + (f" Aisles: {', '.join(r['aisles'])}." if r["aisles"] else ""))
    # ---- MEP: systems, sizes, overhead clearance
    m_sys = re.search(r"\b(FP|HS|HR|EL|LT|PL|MX)(\d+)\b", q, re.I)
    if m_sys or re.search(r"sprinkler|\bpip(e|es|ing)\b|\bducts?\b|hvac|cable tray|\btray\b|conduit|electrical|lighting|"
                          r"light fixture|plumbing|\bmep\b|overhead|systems?\b|lowest thing|hangs? over", s):
        a_id = re.search(r"\b(A\d+)\b", q, re.I)
        if a_id and re.search(r"clearance|headroom|lowest|low|below|under|height|mast", s):
            r = T.lowest_overhead(aisle=a_id.group(1).upper())
            if "error" in r:
                return done(["lowest_overhead"], [], r["error"])
            if r["lowest_overhead_m"] is None:
                return done(["lowest_overhead"], [r], f"Nothing hangs over {a_id.group(1).upper()}: clear to the roof.")
            e = r["element"]
            return done(["lowest_overhead"], [r], f"Lowest overhead over {r['aisle'].upper()}: {r['lowest_overhead_m']} m above the floor, "
                        f"set by {e['id']} ({e['class'].replace('_', ' ')}{', ' + e['size'] if e.get('size') else ''}"
                        f"{', ' + e['system'] if e.get('system') else ''}).")
        if m_sys:
            r = T.get_system(m_sys.group(0).upper())
            if "error" in r:
                return done(["get_system"], [], r["error"])
            sizes = "; ".join(f"{x['size']} {x['length_m']} m" for x in r["lengths_by_size"][:5])
            cnt = ", ".join(f"{v} {k.replace('_', ' ')}{'s' if v != 1 else ''}" for k, v in sorted(r["counts"].items()))
            return done(["get_system"], [r], f"{r['id']} is {r['label'].lower()} (confidence {r['confidence']}): {cnt}. "
                        + (f"Runs: {sizes}. " if sizes else "") + (f"Lowest point {r['lowest_elev_m']} m above the floor." if r["lowest_elev_m"] is not None else ""))
        r = T.list_systems()
        if not r["systems"]:
            return done(["list_systems"], [r], "No overhead MEP (pipes, ducts, trays, lights) was found in this scan.")
        parts_ = []
        for x in r["systems"]:
            big = x["lengths_by_size"][0] if x["lengths_by_size"] else None
            extra = f", mostly {big['size']} ({big['length_m']} m)" if big else ""
            heads = x["counts"].get("sprinkler")
            parts_.append(f"{x['id']} {x['label'].lower()}{extra}{f', {heads} heads' if heads else ''}, lowest {x['lowest_elev_m']} m")
        return done(["list_systems"], [r], f"{len(r['systems'])} MEP systems: " + "; ".join(parts_) + ".")

    # ---- measure: accessibility, walls
    if re.search(r"wheelchair|accessib|\bada\b", s):
        r = T.accessibility_audit()
        if r["pass"]:
            return done(["accessibility_audit"], [r], "Accessibility check passed: every door is at least 0.815 m wide "
                        "and every space can be reached with 0.915 m clear width.")
        return done(["accessibility_audit"], [r], f"{len(r['issues'])} accessibility issue(s): " + "; ".join(r["issues"]) + ".")
    if re.search(r"paint|wall area|wall surface|square met", s):
        sp = oid if oid and oid.startswith("S") else None
        r = T.wall_areas(space=sp)
        if "error" in r:
            return done(["wall_areas"], [], r["error"])
        return done(["wall_areas"], [r], f"Net wall area{' around ' + sp if sp else ''}: {r['net_area_m2']} m² "
                    f"({len(r['walls'])} walls, door openings subtracted"
                    + ("; one face per wall" if sp else "") + ").")
    # ---- understand: spaces, counts, relations
    m_cnt = re.search(r"how many (\w+?)s? (?:are )?in (?:space |room )?(S\d+)", s, re.I)
    if m_cnt:
        r = T.count_in_space(m_cnt.group(2).upper(), m_cnt.group(1).lower())
        if "error" in r:
            return done(["count_in_space"], [], r["error"])
        return done(["count_in_space"], [r], f"{r['count']} {m_cnt.group(1)}(s) in {r['space']}"
                    + (": " + ", ".join(o["id"] for o in r["objects"]) if r["objects"] else "") + ".")
    if re.search(r"next to|on top|relation|connected to|what is near", s) and oid:
        r = T.get_relationships(oid)
        if "error" in r:
            return done(["get_relationships"], [], r["error"])
        return done(["get_relationships"], [r], f"{oid}: " + "; ".join(
            f"{x['s']} {x['p'].replace('_', ' ')} {x['o']}" + (f" ({x['width_m']} m{', via ' + x['via'] if x.get('via') else ''})" if "width_m" in x else "")
            for x in r["relations"][:12]) + ".")
    if re.search(r"\brooms?\b|\bspaces?\b|\bzones?\b|clutter", s):
        r = T.list_spaces()
        return done(["list_spaces"], [r], f"{len(r['spaces'])} space(s), most cluttered first: " + "; ".join(
            f"{x['id']} {x['area_m2']} m², {len(x['objects'])} objects, clutter {x['clutter']}"
            + (", connects to " + ", ".join(f"{c['space']} ({c['width_m']} m{' via ' + c['via'] if c['via'] else ''})" for c in x["connects_to"]) if x["connects_to"] else "")
            for x in r["spaces"]) + ".")

    if re.search(r"distance|how far|gap between", s):
        ids = [x.upper() for x in re.findall(ID, q, re.I)]
        if len(ids) >= 2:
            r = T.distance_between(ids[0], ids[1])
            return done(["distance_between"], [r], r.get("error") or
                        f"{r['a']} to {r['b']}: {r['surface_gap_m']} m surface gap, {r['centroid_distance_m']} m between centres.")
    if re.search(r"empty|free slot|available|open slot|vacan", s) and not re.search(r"floor for|staging|area", s):
        r = T.find_empty_slots(rack_id=oid, level=lv, limit=12)
        lst = "; ".join(f"{x['rack']} bay {x['bay']} L{x['level']} side {x['side']} pos {x['pos']}" for x in r["slots"][:8])
        return done(["find_empty_slots"], [r], f"{r['count']} empty slot{'s' if r['count'] != 1 else ''}"
                    f"{' in ' + oid if oid else ''}{' on level ' + str(lv) if lv else ''}. {lst}{'; …' if r['count'] > 8 else ''}")
    if re.search(r"full|utili|occup|capacity|how many (pallet|slot)", s) and "floor pallet" not in s:
        r = T.rack_utilization(id=oid, level=lv)
        if not r["racks"]:
            return done(["rack_utilization"], [r], "No pallet racks were detected in this scan.")
        return done(["rack_utilization"], [r], "\n".join(
            f"{x['id']}: {x['occupied']}/{x['total']} slots ({round(x['utilization'] * 100)}%), {x['bays']} bays × "
            f"{x['levels']} levels{' × 2 sides' if x['sides'] > 1 else ''}. By level: "
            + ", ".join(f"L{k} {v}" for k, v in x["by_level"].items()) + "." for x in r["racks"]))
    if re.search(r"aisle|pass|truck|forklift.*(fit|through)|route|wide", s):
        w = next((n for n in widths if 0.5 < n < 4), next((n for n in nums if 0.5 < n < 4), 1.2))
        r = T.check_vehicle_routes(vehicle_width=w)
        if not r["aisles"]:
            return done(["check_vehicle_routes"], [r], "No aisles between rack rows were detected in this scan.")
        lines = [f"{a['id']} ({'–'.join(a['between'])}), {a['width']} m wide: "
                 f"{'passable' if a['passable_now'] else 'blocked now'}"
                 + (f" — {', '.join(a['obstructions'])} leaves {a['effective_width']} m" if a["obstructions"] else "") + "."
                 for a in r["aisles"]]
        return done(["check_vehicle_routes"], [r], f"For a {w} m vehicle with 0.3 m clearance each side:\n" + "\n".join(lines)
                    + f"\nDoors: {sum(d['passable'] for d in r['doors'])} of {len(r['doors'])} wide enough.")
    if re.search(r"door|dock|opening", s):
        r = T.get_doors()
        return done(["get_doors"], [r], f"{len(r['doors'])} wall openings: " + "; ".join(
            f"{d['id']} {d['width']} m wide × {d['height']} m high at x={d['center'][0]}" for d in r["doors"]) + ".")
    if re.search(r"staging|open floor|free floor|space for|room for|area", s):
        w, d = (nums[0], nums[1]) if len(nums) >= 2 else (4.0, 3.0)
        r = T.find_free_floor(width=w, depth=d, limit=5)
        return done(["find_free_floor"], [r], f"{r['found']} open floor area{'s' if r['found'] != 1 else ''} of {w:g} × {d:g} m "
                    "(0.25 m margin): " + "; ".join(f"x {a['x_min']}–{a['x_max']}, y {a['y_min']}–{a['y_max']}" for a in r["areas"]) + ".")
    if re.search(r"headroom|clearance|height above|ceiling", s):
        if oid and oid in T.by_id:
            o = T.get_object(oid)
            fz = S["envelope"]["floor_z"]
            top = o["bbox_max"][2] - fz
            lo = T.lowest_overhead(o["bbox_min"][0], o["bbox_min"][1], o["bbox_max"][0], o["bbox_max"][1])
            if lo.get("lowest_overhead_m") is not None and lo["lowest_overhead_m"] > top:
                e = lo["element"]
                return done(["get_object", "lowest_overhead"], [o, lo],
                            f"{oid} tops out at {top:.2f} m. The lowest thing above it is {e['id']} ({e['class'].replace('_', ' ')}"
                            f"{', ' + e['system'] if e.get('system') else ''}) at {lo['lowest_overhead_m']} m, leaving "
                            f"{lo['lowest_overhead_m'] - top:.2f} m of headroom (ceiling {S['envelope']['clear_height']} m).")
            gap = S["envelope"]["ceiling_z"] - o["bbox_max"][2]
            return done(["get_object"], [o],
                        f"{oid} tops out at {top:.2f} m. Ceiling is at {S['envelope']['clear_height']} m above the floor, "
                        f"leaving {gap:.2f} m of headroom above it.")
        return done(["get_scene_summary"], [], f"Clear height floor to ceiling is {S['envelope']['clear_height']} m. "
                    "Name an object (e.g. R3) for the headroom above it.")
    for pat, c, word in ((r"column", "column", "columns"), (r"forklift|vehicle", "forklift", "forklifts"),
                         (r"pallet", "pallet", "floor pallets"), (r"rack", "rack", "rack rows"),
                         (r"chair", "chair", "chairs"), (r"table|desk", "table", "tables"),
                         (r"furniture", "furniture", "furniture objects")):
        if re.search(pat, s) and not oid:
            r = T.list_objects(**{"class": c})
            return done(["list_objects"], [r], f"{len(r['objects'])} {word}" + (": " + "; ".join(
                f"{o['id']} at ({o['centroid'][0]}, {o['centroid'][1]}), {o['dims']['length']}×{o['dims']['depth']}×{o['dims']['height']} m"
                for o in r["objects"]) if r["objects"] else "") + ".")
    if oid and oid in T.spaces:
        r = T.get_relationships(oid)
        sp = T.spaces[oid]
        return done(["get_relationships"], [r], f"{oid}: {sp['area_m2']} m², contains {', '.join(sp['objects']) or 'no objects'}"
                    + (", connects to " + ", ".join(f"{c['space']} ({c['width_m']} m)" for c in sp["connects_to"]) if sp["connects_to"] else "") + ".")
    if oid:
        o = T.get_object(oid)
        if "error" in o:
            return done(["get_object"], [], o["error"])
        extra = (f" {o['rack']['bays']} bays × {o['rack']['levels']} levels, {o['rack']['slots_occupied']}/"
                 f"{o['rack']['slots_total']} slots occupied." if "rack" in o else "")
        if "mep" in o:
            m = o["mep"]
            extra = (f" {m['size']}" if m.get("size") else "") + (f", {m['length_m']} m long" if m.get("length_m") else "") \
                + (f", underside {m['bottom_elev_m']} m above the floor" if m.get("bottom_elev_m") is not None else "") \
                + (f", part of {m['system']}" if m.get("system") else "") + "."
        return done(["get_object"], [o], f"{o['id']} is a {o['class']} (confidence {o['confidence']}), "
                    f"{o['dims']['length']} × {o['dims']['depth']} × {o['dims']['height']} m, centred at "
                    f"({o['centroid'][0]}, {o['centroid'][1]}).{extra}")
    r = T.get_scene_summary()
    c = r["counts"]
    parts = [f"{v} {k}{'s' if v != 1 else ''}" for k, v in sorted(c.items())]
    racks = f" Racks hold {r['occupied_slots']}/{r['total_slots']} occupied slots." if r["total_slots"] else ""
    return done(["get_scene_summary"], [r], f"This {' × '.join(map(str, S['envelope']['footprint']))} m scan contains "
                f"{', '.join(parts) or 'no separate objects'}, {len(S.get('spaces', []))} space(s), {r['doors']} wall openings "
                f"and {r['free_floor_m2']} m² of open floor."
                f"{racks} Ask about rooms, routes, accessibility, wall areas, utilization, aisles, doors or open floor.")


def ask(question: str, scene: dict[str, Any], *, history: list[dict] | None = None, mode: str = "auto") -> dict[str, Any]:
    """Answer a question. mode: auto (Claude if a key is set, else rules) | claude | rules."""
    T = SceneTools(scene)
    out = None
    if mode in ("auto", "claude") and (mode == "claude" or os.environ.get("ANTHROPIC_API_KEY")):
        try:
            out = ask_claude(question, T, history=history)
        except Exception as exc:  # noqa: BLE001 — fall back, but say why
            if mode == "claude":
                raise
            out = ask_rules(question, T)
            out["fallback_reason"] = str(exc)[:200]
    if out is None:
        out = ask_rules(question, T)
    out["highlight"] = collect_highlights(out.pop("results", []), scene)
    return out
