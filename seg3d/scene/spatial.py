"""Spaces and relationships: the layer an agent reasons with.

Following the "understand" stack (points -> segments -> semantics -> objects ->
spaces -> scene graph with relationships), this module turns the free floor into
spaces (rooms / zones), links objects to spaces, and records relations:

    in            object  -> space
    connects_to   space   -> space   (width of the shared boundary, via door)
    on_top_of     object  -> object
    next_to       object  -> object  (surface gap < 0.6 m)
    blocks        object  -> aisle
"""

from __future__ import annotations

import base64

import numpy as np
from scipy import ndimage


def segment_spaces(free: np.ndarray, cell: float, core: float = 0.6, min_area: float | None = None) -> np.ndarray:
    """Label free floor cells [j, i] into spaces.

    Seeds are regions wider than 2 x `core` (door openings, ~0.9 m, are
    narrower, so they split rooms); every other free cell joins its nearest seed.
    """
    if min_area is None:  # 4 m2, or 1 % of the floor (pockets between stored goods), at most 10 m2
        min_area = min(max(4.0, 0.01 * float(free.sum()) * cell * cell), 10.0)
    edt = ndimage.distance_transform_edt(free) * cell
    seeds, n = ndimage.label(edt >= core)
    if n == 0:
        return np.zeros(free.shape, np.int32)
    idx = ndimage.distance_transform_edt(seeds == 0, return_distances=False, return_indices=True)
    lab = seeds[idx[0], idx[1]].astype(np.int32)
    lab[~free] = 0
    # drop small regions, then renumber in reading order (south-west first)
    areas = np.bincount(lab.ravel(), minlength=n + 1) * cell * cell
    keep = np.where(areas >= min_area)[0]
    keep = keep[keep > 0]
    coms = ndimage.center_of_mass(np.ones_like(lab), lab, keep) if len(keep) else []
    order = sorted(range(len(keep)), key=lambda k: (round(coms[k][0] * cell / 2), coms[k][1]))
    remap = np.zeros(n + 1, np.int32)
    for new, k in enumerate(order, start=1):
        remap[keep[k]] = new
    return remap[lab]


def _bbox_cells(o: dict, ox: float, oy: float, cell: float, shape: tuple[int, int], pad: int = 0):
    i0 = max(int((o["bbox_min"][0] - ox) / cell) - pad, 0)
    j0 = max(int((o["bbox_min"][1] - oy) / cell) - pad, 0)
    i1 = min(int((o["bbox_max"][0] - ox) / cell) + 1 + pad, shape[1])
    j1 = min(int((o["bbox_max"][1] - oy) / cell) + 1 + pad, shape[0])
    return slice(j0, j1), slice(i0, i1)


def build_spaces_and_relations(scene: dict, free: np.ndarray) -> None:
    """Adds scene['spaces'], scene['relations'] and floor_grid['space_labels'] (in place)."""
    g = scene["floor_grid"]
    cell = g["cell"]
    ox, oy = scene["meta"]["grid_origin"][:2]
    labels = segment_spaces(free, cell)
    n = int(labels.max())
    edt = ndimage.distance_transform_edt(free) * cell
    spaces = []
    for k in range(1, n + 1):
        m = labels == k
        jj, ii = np.nonzero(m)
        spaces.append({"id": f"S{k}", "area_m2": round(float(m.sum() * cell * cell), 1),
                       "centroid": [round(float(ox + (ii.mean() + 0.5) * cell), 2), round(float(oy + (jj.mean() + 0.5) * cell), 2)],
                       "bbox_min": [round(float(ox + ii.min() * cell), 2), round(float(oy + jj.min() * cell), 2)],
                       "bbox_max": [round(float(ox + (ii.max() + 1) * cell), 2), round(float(oy + (jj.max() + 1) * cell), 2)],
                       "max_clear_width_m": round(float(2 * edt[m].max()), 2),
                       "label_point": [round(float(ox + (np.argwhere(m & (edt == edt[m].max()))[0][1] + 0.5) * cell), 2),
                                       round(float(oy + (np.argwhere(m & (edt == edt[m].max()))[0][0] + 0.5) * cell), 2)],
                       "objects": [], "connects_to": [], "footprint_m2": 0.0})
    rel: list[dict] = []

    # objects -> space (most common space label in a ring around the footprint)
    for o in scene["objects"]:
        if o["class"] in ("partition", "column") or "mep" in o:
            continue  # structure bounds spaces and MEP hangs overhead; neither is clutter on the floor
        sl = _bbox_cells(o, ox, oy, cell, labels.shape, pad=3)
        ring = labels[sl]
        ring = ring[ring > 0]
        if not len(ring):
            continue
        k = int(np.bincount(ring).argmax())
        o["space"] = f"S{k}"
        sp = spaces[k - 1]
        sp["objects"].append(o["id"])
        sp["footprint_m2"] += o["dims"]["length"] * o["dims"]["depth"]
        rel.append({"s": o["id"], "p": "in", "o": f"S{k}"})
    for sp in spaces:
        sp["footprint_m2"] = round(sp["footprint_m2"], 1)
        sp["clutter"] = round(sp["footprint_m2"] / max(sp["footprint_m2"] + sp["area_m2"], 1e-6), 3)

    # space <-> space: boundary length between labels (4-neighbourhood)
    # Connection width = clear width at the narrowest point of the shared boundary
    # (2 x distance-to-obstacle), so a 0.9 m door reads as 0.9 m.
    pairs: dict[tuple[int, int], float] = {}
    counts: dict[tuple[int, int], int] = {}
    for a, b, ea, eb in ((labels[:, :-1], labels[:, 1:], edt[:, :-1], edt[:, 1:]),
                         (labels[:-1, :], labels[1:, :], edt[:-1, :], edt[1:, :])):
        m = (a > 0) & (b > 0) & (a != b)
        for x, y, w in zip(a[m], b[m], np.maximum(ea[m], eb[m])):
            key = (int(min(x, y)), int(max(x, y)))
            pairs[key] = max(pairs.get(key, 0.0), float(w))
            counts[key] = counts.get(key, 0) + 1
    # a real connection shares at least 0.4 m of boundary (corner leaks share a cell or two)
    pairs = {k: v for k, v in pairs.items() if counts[k] * cell >= 0.4}
    doors = scene.get("doors", [])
    jj_all, ii_all = np.indices(labels.shape)
    for (a, b), half in sorted(pairs.items()):
        width = round(2 * half + cell, 2)  # estimate from the grid; replaced by a matched door's width
        via = None
        # the door whose centre sits on the a|b boundary
        bd = np.zeros(labels.shape, bool)
        bd[:, :-1] |= ((labels[:, :-1] == a) & (labels[:, 1:] == b)) | ((labels[:, :-1] == b) & (labels[:, 1:] == a))
        bd[:-1, :] |= ((labels[:-1, :] == a) & (labels[1:, :] == b)) | ((labels[:-1, :] == b) & (labels[1:, :] == a))
        bx = ox + (ii_all[bd] + 0.5) * cell
        by = oy + (jj_all[bd] + 0.5) * cell
        for d in doors:
            if len(bx) and np.min(np.hypot(bx - d["center"][0], by - d["center"][1])) < max(1.0, d["width"]):
                via, width = d["id"], d["width"]
                break
        spaces[a - 1]["connects_to"].append({"space": f"S{b}", "width_m": width, "via": via})
        spaces[b - 1]["connects_to"].append({"space": f"S{a}", "width_m": width, "via": via})
        rel.append({"s": f"S{a}", "p": "connects_to", "o": f"S{b}", "width_m": width, "via": via})

    # MEP: part_of system, connects_to, supported_by (hanger), serves (terminal -> space below it)
    for o in scene["objects"]:
        m = o.get("mep")
        if not m:
            continue
        if m.get("system"):
            rel.append({"s": o["id"], "p": "part_of", "o": m["system"]})
        for other in m.get("connects_to", []):
            if int(other[1:]) > int(o["id"][1:]):
                rel.append({"s": o["id"], "p": "connects_to", "o": other})
        for h in m.get("supported_by", []):
            rel.append({"s": o["id"], "p": "supported_by", "o": h})
        if o["class"] in ("sprinkler", "diffuser", "light"):
            i = int((o["centroid"][0] - ox) / cell)
            j = int((o["centroid"][1] - oy) / cell)
            if 0 <= j < labels.shape[0] and 0 <= i < labels.shape[1] and labels[j, i] > 0:
                m["serves"] = f"S{labels[j, i]}"
                rel.append({"s": o["id"], "p": "serves", "o": m["serves"]})

    # object <-> object: on_top_of / next_to
    objs = [o for o in scene["objects"] if "mep" not in o]
    for i, a in enumerate(objs):
        for b in objs[i + 1:]:
            ox_ = min(a["bbox_max"][0], b["bbox_max"][0]) - max(a["bbox_min"][0], b["bbox_min"][0])
            oy_ = min(a["bbox_max"][1], b["bbox_max"][1]) - max(a["bbox_min"][1], b["bbox_min"][1])
            for top, base in ((a, b), (b, a)):
                fp = (top["bbox_max"][0] - top["bbox_min"][0]) * (top["bbox_max"][1] - top["bbox_min"][1])
                if ox_ > 0 and oy_ > 0 and ox_ * oy_ > 0.5 * fp and -0.1 < top["bbox_min"][2] - base["bbox_max"][2] < 0.2:
                    rel.append({"s": top["id"], "p": "on_top_of", "o": base["id"]})
            gap = np.sqrt(sum(max(0.0, a["bbox_min"][k] - b["bbox_max"][k], b["bbox_min"][k] - a["bbox_max"][k]) ** 2
                              for k in range(3)))
            if gap < 0.6:
                rel.append({"s": a["id"], "p": "next_to", "o": b["id"], "gap_m": round(float(gap), 2)})
    for a in scene.get("aisles", []):
        for oid in a["obstructions"]:
            rel.append({"s": oid, "p": "blocks", "o": a["id"], "leaves_m": a["effective_width"]})

    scene["spaces"] = spaces
    scene["relations"] = rel
    g["space_labels"] = base64.b64encode(labels.astype("<u2").ravel()).decode()
