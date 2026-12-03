"""Deliverables from the scene graph: floor plan (SVG, DXF) and an audit report (HTML).

The "deliver" step of capture -> understand -> deliver -> act: documents people can
hand over. Everything is drawn from measured scene-graph data in the Z-up frame
(metres); nothing is generated.
"""

from __future__ import annotations

import datetime as _dt
import html
from typing import Any

from .tools import SceneTools

LAYERS = {  # name: (DXF colour index, SVG stroke, SVG fill)
    "WALLS": (7, "#1f2933", "none"),
    "PARTITIONS": (8, "#52606d", "none"),
    "DOORS": (30, "#d9822b", "none"),
    "COLUMNS": (8, "#3e4c59", "#9aa5b1"),
    "RACKS": (5, "#2b6cb0", "#dbe8f6"),
    "SLOTS_EMPTY": (3, "#2f855a", "none"),
    "FURNITURE": (6, "#805ad5", "#efe7fb"),
    "VEHICLES": (1, "#c53030", "#fbe3e3"),
    "PALLETS": (2, "#b7791f", "#fcf0d9"),
    "OBJECTS": (9, "#7b8794", "#eef0f2"),
    "AISLES": (4, "#319795", "none"),
    "SPACES": (4, "#319795", "none"),
    "TEXT": (7, "#1f2933", "none"),
}
_LAYER_OF = {"column": "COLUMNS", "rack": "RACKS", "forklift": "VEHICLES", "pallet": "PALLETS",
             "chair": "FURNITURE", "table": "FURNITURE", "furniture": "FURNITURE", "partition": "PARTITIONS"}


def _primitives(scene: dict[str, Any]) -> list[tuple]:
    """('line', layer, x0, y0, x1, y1) | ('rect', layer, x0, y0, x1, y1) | ('text', layer, x, y, h, s)."""
    prim: list[tuple] = []
    doors = {d["id"]: d for d in scene.get("doors", [])}
    for w in scene.get("walls", []):
        layer = "WALLS" if w["kind"] == "exterior" else "PARTITIONS"
        (x0, y0), (x1, y1) = w["start"], w["end"]
        L = max(w["length_m"], 1e-9)
        tx, ty = (x1 - x0) / L, (y1 - y0) / L
        # wall line with gaps at its doors
        cuts = sorted(((((doors[d]["center"][0] - x0) * tx + (doors[d]["center"][1] - y0) * ty), doors[d]["width"])
                       for d in w["doors"] if d in doors))
        s = 0.0
        for c, wd in cuts:
            a, b = max(c - wd / 2, 0), min(c + wd / 2, L)
            if a > s:
                prim.append(("line", layer, x0 + tx * s, y0 + ty * s, x0 + tx * a, y0 + ty * a))
            prim.append(("line", "DOORS", x0 + tx * a, y0 + ty * a, x0 + tx * b, y0 + ty * b))
            s = b
        if s < L:
            prim.append(("line", layer, x0 + tx * s, y0 + ty * s, x1, y1))
    for d in scene.get("doors", []):
        prim.append(("text", "TEXT", d["center"][0], d["center"][1] + 0.3, 0.25, f"{d['id']} {d['width']:.2f} m"))
    for o in scene.get("objects", []):
        if o["class"] == "partition":
            continue
        layer = _LAYER_OF.get(o["class"], "OBJECTS")
        x0, y0 = o["bbox_min"][:2]
        x1, y1 = o["bbox_max"][:2]
        prim.append(("rect", layer, x0, y0, x1, y1))
        prim.append(("text", "TEXT", (x0 + x1) / 2, (y0 + y1) / 2, 0.22 if o["class"] != "rack" else 0.35, o["id"]))
        for sl in o.get("rack", {}).get("slots", []):
            if not sl["occupied"] and sl["level"] == 1:
                cx, cy = sl["center"][:2]
                prim.append(("rect", "SLOTS_EMPTY", cx - 0.2, cy - 0.2, cx + 0.2, cy + 0.2))
    for a in scene.get("aisles", []):
        cx, cy = sum(a["x_range"]) / 2, sum(a["y_range"]) / 2
        prim.append(("text", "AISLES", cx, cy, 0.3, f"{a['id']}  {a['width']:.2f} m"
                     + (f" (clear {a['effective_width']:.2f})" if a["obstructions"] else "")))
    for sp in scene.get("spaces", []):
        if sp["area_m2"] >= 6:
            lx, ly = sp.get("label_point", sp["centroid"])
            prim.append(("text", "SPACES", lx, ly, 0.35,
                         f"{sp['id']}  {sp['area_m2']:.0f} m²"))
    return prim


def floor_plan_svg(scene: dict[str, Any], px_per_m: float = 25.0) -> str:
    prim = _primitives(scene)
    xs = [v for p in prim for v in ((p[2], p[4]) if p[0] != "text" else (p[2],))]
    ys = [v for p in prim for v in ((p[3], p[5]) if p[0] != "text" else (p[3],))]
    if not xs:
        xs, ys = [0, 1], [0, 1]
    pad = 2.0
    x0, x1, y0, y1 = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad + 1.5
    W, H = (x1 - x0) * px_per_m, (y1 - y0) * px_per_m
    X = lambda x: (x - x0) * px_per_m  # noqa: E731
    Y = lambda y: (y1 - y) * px_per_m  # noqa: E731  (north up)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.0f}" height="{H:.0f}" viewBox="0 0 {W:.0f} {H:.0f}" '
           'font-family="Helvetica, Arial, sans-serif">', f'<rect width="{W:.0f}" height="{H:.0f}" fill="#ffffff"/>']
    for p in prim:
        _, stroke, fill = LAYERS[p[1]]
        if p[0] == "line":
            sw = 3 if p[1] in ("WALLS", "PARTITIONS") else 2
            dash = ' stroke-dasharray="4 3"' if p[1] == "DOORS" else ""
            out.append(f'<line x1="{X(p[2]):.1f}" y1="{Y(p[3]):.1f}" x2="{X(p[4]):.1f}" y2="{Y(p[5]):.1f}" '
                       f'stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        elif p[0] == "rect":
            out.append(f'<rect x="{X(p[2]):.1f}" y="{Y(p[5]):.1f}" width="{(p[4] - p[2]) * px_per_m:.1f}" '
                       f'height="{(p[5] - p[3]) * px_per_m:.1f}" stroke="{stroke}" fill="{fill}" stroke-width="1"/>')
        else:
            out.append(f'<text x="{X(p[2]):.1f}" y="{Y(p[3]):.1f}" font-size="{p[4] * px_per_m:.1f}" '
                       f'text-anchor="middle" fill="{stroke}">{html.escape(p[5])}</text>')
    # title block + 5 m scale bar
    name = html.escape(str(scene["meta"].get("name", "scan")))
    ty = H - 0.6 * px_per_m
    out.append(f'<text x="{0.6 * px_per_m:.0f}" y="{ty:.0f}" font-size="{0.45 * px_per_m:.0f}" fill="#1f2933">'
               f'Floor plan — {name} — {_dt.date.today().isoformat()} — VoxelMind (from point cloud, unverified)</text>')
    sx = W - 6.5 * px_per_m
    out.append(f'<line x1="{sx:.0f}" y1="{ty:.0f}" x2="{sx + 5 * px_per_m:.0f}" y2="{ty:.0f}" stroke="#1f2933" stroke-width="3"/>'
               f'<text x="{sx + 2.5 * px_per_m:.0f}" y="{ty - 6:.0f}" font-size="{0.35 * px_per_m:.0f}" text-anchor="middle">5 m</text>')
    out.append("</svg>")
    return "\n".join(out)


def floor_plan_dxf(scene: dict[str, Any]) -> str:
    """ASCII DXF (AutoCAD R12 / AC1009): layers + LINE / closed POLYLINE / TEXT, units metres."""
    g: list[str] = []

    def add(code: int, value: Any) -> None:
        g.extend((str(code), str(value)))

    add(0, "SECTION"); add(2, "HEADER"); add(9, "$ACADVER"); add(1, "AC1009"); add(9, "$INSUNITS"); add(70, 6); add(0, "ENDSEC")
    add(0, "SECTION"); add(2, "TABLES"); add(0, "TABLE"); add(2, "LAYER"); add(70, len(LAYERS))
    for name, (color, _, _) in LAYERS.items():
        add(0, "LAYER"); add(2, name); add(70, 0); add(62, color); add(6, "CONTINUOUS")
    add(0, "ENDTAB"); add(0, "ENDSEC")
    add(0, "SECTION"); add(2, "ENTITIES")
    for p in _primitives(scene):
        if p[0] == "line":
            add(0, "LINE"); add(8, p[1])
            add(10, f"{p[2]:.4f}"); add(20, f"{p[3]:.4f}"); add(30, "0.0")
            add(11, f"{p[4]:.4f}"); add(21, f"{p[5]:.4f}"); add(31, "0.0")
        elif p[0] == "rect":
            add(0, "POLYLINE"); add(8, p[1]); add(66, 1); add(70, 1)
            for x, y in ((p[2], p[3]), (p[4], p[3]), (p[4], p[5]), (p[2], p[5])):
                add(0, "VERTEX"); add(8, p[1]); add(10, f"{x:.4f}"); add(20, f"{y:.4f}"); add(30, "0.0")
            add(0, "SEQEND"); add(8, p[1])
        else:
            text = p[5].replace("²", "2")
            add(0, "TEXT"); add(8, p[1]); add(10, f"{p[2]:.4f}"); add(20, f"{p[3]:.4f}"); add(30, "0.0")
            add(40, f"{p[4]:.3f}"); add(1, text); add(72, 1); add(11, f"{p[2]:.4f}"); add(21, f"{p[3]:.4f}"); add(31, "0.0")
    add(0, "ENDSEC"); add(0, "EOF")
    return "\n".join(g) + "\n"


def audit_report_html(scene: dict[str, Any]) -> str:
    """Hand-over report: summary, spaces, racks, aisles, doors, accessibility, walls."""
    T = SceneTools(scene)
    S = scene
    e = html.escape
    summ = T.get_scene_summary()
    acc = T.accessibility_audit()
    walls = T.wall_areas()

    def table(head: list[str], rows: list[list[Any]]) -> str:
        if not rows:
            return "<p class='muted'>None detected.</p>"
        h = "".join(f"<th>{e(str(x))}</th>" for x in head)
        b = "".join("<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in r) + "</tr>" for r in rows)
        return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"

    racks = [[r["id"], f"{r['occupied']}/{r['total']}", f"{round(r['utilization'] * 100)}%", r["bays"], r["levels"],
              ", ".join(f"L{k} {v}" for k, v in r["by_level"].items())] for r in T.rack_utilization()["racks"]]
    spaces = [[s["id"], s["area_m2"], len(s["objects"]), s["clutter"],
               ", ".join(f"{c['space']} ({c['width_m']} m{' via ' + c['via'] if c['via'] else ''})" for c in s["connects_to"])]
              for s in S.get("spaces", [])]
    aisles = [[a["id"], " – ".join(a["between"]), a["width"], a["effective_width"], ", ".join(a["obstructions"]) or "—"]
              for a in S.get("aisles", [])]
    doors = [[d["id"], d["wall"], d["width"], d["height"]] for d in S.get("doors", [])]
    wall_rows = [[w["id"], w["kind"], w["length_m"], w["height_m"], w["net_area_m2"]] for w in walls["walls"]]
    counts = ", ".join(f"{v} {k}" for k, v in sorted(S["counts"].items()))
    issues = "".join(f"<li>{e(i)}</li>" for i in acc["issues"]) or "<li>No issues found.</li>"
    env = S["envelope"]
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Scan audit — {e(str(S['meta']['name']))}</title>
<style>body{{font:14px/1.5 Helvetica,Arial,sans-serif;color:#1f2933;max-width:900px;margin:32px auto;padding:0 16px}}
h1{{font-size:22px}}h2{{font-size:16px;margin-top:28px;border-bottom:1px solid #cbd2d9;padding-bottom:4px}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{text-align:left;padding:4px 8px;border-bottom:1px solid #e4e7eb}}
th{{font-size:12px;color:#52606d;text-transform:uppercase;letter-spacing:.04em}}.muted{{color:#7b8794}}.fail{{color:#c53030}}.ok{{color:#2f855a}}</style></head><body>
<h1>Scan audit — {e(str(S['meta']['name']))}</h1>
<p class="muted">Generated {_dt.datetime.now().strftime('%Y-%m-%d %H:%M')} by VoxelMind from a point cloud. Measurements come from the
scene graph (pipeline: {e(str(S['meta'].get('pipeline')))}; floor grid {S['floor_grid']['cell']} m). Classes are geometric
rules with stated confidence. Verify critical dimensions on site before acting on them.</p>
<h2>Summary</h2>
<p>Footprint {env['footprint'][0]} × {env['footprint'][1]} m, clear height {env['clear_height']} m.
Detected: {e(counts) or 'no objects'}; {len(S.get('spaces', []))} spaces; {len(S.get('doors', []))} doors / openings;
{summ['free_floor_m2']} m² open floor.{f" Racks hold {summ['occupied_slots']}/{summ['total_slots']} occupied pallet positions." if summ['total_slots'] else ''}</p>
<h2>Accessibility</h2><p class="{'ok' if acc['pass'] else 'fail'}">{'PASS' if acc['pass'] else 'ISSUES FOUND'} — {e(acc['standard'])}</p><ul>{issues}</ul>
<h2>Spaces</h2>{table(['Space', 'Area m²', 'Objects', 'Clutter', 'Connects to'], spaces)}
<h2>Rack utilization</h2>{table(['Rack', 'Occupied', 'Util.', 'Bays', 'Levels', 'By level'], racks)}
<h2>Aisles</h2>{table(['Aisle', 'Between', 'Width m', 'Clear now m', 'Obstructions'], aisles)}
<h2>Doors and openings</h2>{table(['Door', 'Wall', 'Width m', 'Height m'], doors)}
<h2>Walls</h2>{table(['Wall', 'Kind', 'Length m', 'Height m', 'Net area m²'], wall_rows)}
<p>Total net wall area (one face): {walls['net_area_m2']} m².</p>
</body></html>"""


def write_deliverables(scene: dict[str, Any], out_dir) -> dict[str, str]:
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {"floorplan.svg": floor_plan_svg(scene), "floorplan.dxf": floor_plan_dxf(scene),
             "report.html": audit_report_html(scene)}
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8")
    return {k: str(out / k) for k in files}
