"""VoxelMind scene graph: points -> Z-up voxel grid -> instances -> classes -> analytics.

numpy + scipy only (no Open3D), so it runs anywhere and is fully testable.

Two ways in:
  build_scene(points)                    standalone: own RANSAC envelope
  build_scene(points, structure=[...])   reuse seg3d structure planes (floor/wall/ceiling)
  build_scene_from_selectables(out_dir)  read a `seg3d selectables` export

Everything inside the scene graph is in a Z-up frame (metres, z = height above
the floor plane's frame). `scene["frame"]` holds the rotation back to the
original coordinates; tools.py converts highlights back for viewers.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from ..orient import UpAxis, detect_up_axis
from . import mep as mep_mod
from .spatial import build_spaces_and_relations

CLS = {"unclassified": 0, "floor": 1, "wall": 2, "ceiling": 3, "column": 4, "rack": 5,
       "load": 6, "forklift": 7, "pallet": 8, "furniture": 9, "object": 10, "partition": 11,
       "chair": 12, "table": 13,
       # MEP (seg3d.scene.mep); ids M1.., grouped into systems FP / HS / HR / EL / LT / PL
       "pipe": 14, "duct": 15, "cable_tray": 16, "conduit": 17, "light": 18, "sprinkler": 19,
       "diffuser": 20, "hanger": 21, "fitting": 22, "mep": 23}
MEP_CODES = [CLS[c] for c in mep_mod.MEP_CLASSES]
# Ids: E = exterior (envelope) wall, W = interior partition, D = door, A = aisle, S = space.
PREFIX = {"column": "C", "rack": "R", "forklift": "F", "pallet": "P", "furniture": "O",
          "object": "O", "unclassified": "U", "partition": "W", "chair": "H", "table": "T"}
BODY_BAND = (0.1, 2.0)  # height band (m above floor) that blocks people and vehicles
_rng = np.random.default_rng(0)


# ---------------------------------------------------------------- envelope
def ransac_plane(P: np.ndarray, thr: float = 0.05, it: int = 300, vertical: bool | None = None):
    best, bn, bd = None, None, None
    n = len(P)
    if n < 3:
        return np.zeros(n, bool), np.array([0, 0, 1.0]), 0.0
    for _ in range(it):
        a, b, c = P[_rng.integers(0, n, 3)]
        nv = np.cross(b - a, c - a)
        nn = np.linalg.norm(nv)
        if nn < 1e-9:
            continue
        nv = nv / nn
        if vertical is True and abs(nv[2]) > 0.1:
            continue
        if vertical is False and abs(nv[2]) < 0.95:
            continue
        d = -nv @ a
        inl = np.abs(P @ nv + d) < thr
        if best is None or inl.sum() > best.sum():
            best, bn, bd = inl, nv, d
    if best is None:
        return np.zeros(n, bool), np.array([0, 0, 1.0]), 0.0
    return best, bn, float(bd)


def _hull_band(xy: np.ndarray, sample: np.ndarray, width: float) -> np.ndarray:
    hull = ConvexHull(sample)
    dist = np.min(np.stack([np.abs(xy @ e[:2] + e[2]) for e in hull.equations]), 0)
    return dist < width


def _vertical_plane(P: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares vertical plane through P (normal forced horizontal)."""
    c = P[:, :2].mean(0)
    _, _, vt = np.linalg.svd(P[:, :2] - c, full_matrices=False)
    n2 = vt[-1] / max(np.linalg.norm(vt[-1]), 1e-12)
    n = np.array([n2[0], n2[1], 0.0])
    return n, -float(n[:2] @ c)


def _ransac_walls(P: np.ndarray, lab: np.ndarray, sample2d: np.ndarray, fz: float, cz: float) -> list[dict]:
    """Vertical planes on the outer hull spanning most of the height (labels them in `lab`)."""
    walls: list[dict] = []
    free = np.where(lab == 0)[0]
    if len(free) <= 100:
        return walls
    cand = free[_hull_band(P[free, :2], sample2d, 0.6)]
    min_inl = max(300, int(0.002 * len(P)))  # scale with the scan, not a fixed count
    for _ in range(16):  # thick walls show two faces (inside and outside) in meshes and some scans
        rem = cand[lab[cand] == 0]
        if len(rem) < min_inl:
            break
        inl, nv, d = ransac_plane(P[rem], vertical=True)
        if inl.sum() < min_inl or np.ptp(P[rem[inl], 2]) < 0.7 * (cz - fz):
            break
        lab[rem[inl]] = CLS["wall"]
        walls.append({"normal": nv.tolist(), "d": float(d), "idx": rem[inl]})
    return walls


def envelope(P: np.ndarray, structure: list[dict] | None = None):
    """Label floor / ceiling / walls. Returns (labels, floor_z, ceiling_z, walls).

    With `structure` (from seg3d), candidate planes are validated before being
    trusted: walls must sit on the outer hull and span most of the height, so a
    rack face or a shelf that RANSAC called a "wall" stays an object.
    """
    lab = np.zeros(len(P), np.uint8)
    z = P[:, 2]
    zlo, zhi = np.percentile(z, 0.5), np.percentile(z, 99.5)
    walls: list[dict] = []
    sample2d = P[:: max(1, len(P) // 20000), :2]

    if structure:
        floors = [s for s in structure if s["label"] == "floor"]
        ceils = [s for s in structure if s["label"] == "ceiling"]
        # a horizontal plane is the floor / roof only at the bottom / top of the scan: RANSAC with a plane
        # budget also returns rack beam levels ("floor" at 2 m) and duct bottoms or light rows ("ceiling")
        tol = max(0.3, 0.04 * (zhi - zlo))
        for s in floors:
            if np.median(z[s["idx"]]) < zlo + tol:
                lab[s["idx"]] = CLS["floor"]
        for s in ceils:
            if np.median(z[s["idx"]]) > zhi - tol:
                lab[s["idx"]] = CLS["ceiling"]
        fz = float(np.median(z[lab == CLS["floor"]])) if (lab == CLS["floor"]).any() else float(zlo)
        cz = float(np.median(z[lab == CLS["ceiling"]])) if (lab == CLS["ceiling"]).any() else float(zhi)
        for s in structure:
            if s["label"] != "wall":
                continue
            W = P[s["idx"]]
            on_hull = _hull_band(W[:: max(1, len(W) // 2000), :2], sample2d, 0.8).mean() > 0.8
            tall = np.ptp(W[:, 2]) > 0.7 * (cz - fz)
            if on_hull and tall:
                lab[s["idx"]] = CLS["wall"]
                n, d = _vertical_plane(W)
                walls.append({"normal": n.tolist(), "d": d, "idx": s["idx"], "source": s.get("id")})
        # a segmenter with a fixed plane budget (multi-order RANSAC, 6 planes) often spends it on rack faces
        # and leaves the ceiling or the real walls as "objects": find whatever it missed ourselves
        if not (lab == CLS["ceiling"]).any():
            idx = np.where((lab == 0) & (z > zhi - 0.3))[0]
            if len(idx) >= 50:
                inl, _, _ = ransac_plane(P[idx], vertical=False)
                lab[idx[inl]] = CLS["ceiling"]
                cz = float(np.median(P[idx[inl], 2]))
        if not walls:
            walls = _ransac_walls(P, lab, sample2d, fz, cz)
    else:
        planes = {}
        for name, band in (("floor", z < zlo + 0.3), ("ceiling", z > zhi - 0.3)):
            idx = np.where(band)[0]
            if len(idx) < 50:
                continue
            inl, _, _ = ransac_plane(P[idx], vertical=False)
            lab[idx[inl]] = CLS[name]
            planes[name] = float(np.median(P[idx[inl], 2]))
        fz = planes.get("floor", float(zlo))
        cz = planes.get("ceiling", float(zhi))
        walls = _ransac_walls(P, lab, sample2d, fz, cz)
    # residual points hugging the floor belong to it; so does anything below it (slab undersides, noise)
    lab[(lab == 0) & (z < fz + 0.06)] = CLS["floor"]
    lab[(lab == 0) & (z > cz + 0.05)] = CLS["ceiling"]  # roof above the ceiling plane
    return lab, fz, cz, walls


# ---------------------------------------------------------------- instances
def voxel_instances(P: np.ndarray, mask: np.ndarray, vs: float = 0.2, min_vox: int = 15):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    ijk = np.floor((P[idx] - P[idx].min(0)) / vs).astype(np.int32)
    grid = np.zeros(ijk.max(0) + 1, bool)
    grid[tuple(ijk.T)] = True
    lbl, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    pl = lbl[tuple(ijk.T)]
    sizes = np.bincount(lbl.ravel(), minlength=n + 1)
    order = np.argsort(pl, kind="stable")
    bounds = np.searchsorted(pl[order], np.arange(1, n + 2))
    out = []
    for k in range(1, n + 1):
        if sizes[k] < min_vox:
            continue
        out.append({"pidx": idx[order[bounds[k - 1]:bounds[k]]], "nvox": int(sizes[k])})
    return out


def _split_partitions(P: np.ndarray, comps: list[dict], room_h: float, vs: float) -> list[dict]:
    """Interior walls that meet (L / T junctions) form one voxel component; peel them
    apart into one component per vertical plane that spans most of the room height."""
    out = []
    for comp in comps:
        Q = P[comp["pidx"]]
        if np.ptp(Q[:, 2]) < 0.8 * room_h or len(Q) < 200 or max(np.ptp(Q[:, 0]), np.ptp(Q[:, 1])) < 2.0:
            out.append(comp)
            continue
        idx = comp["pidx"]
        rem = np.ones(len(idx), bool)
        planes = []
        for _ in range(6):
            r = np.where(rem)[0]
            if len(r) < 200:
                break
            inl, _, _ = ransac_plane(Q[r], thr=0.06, it=200, vertical=True)
            if inl.sum() < max(150, 0.1 * len(Q)) or np.ptp(Q[r[inl], 2]) < 0.8 * room_h:
                break
            planes.append(r[inl])
            rem[r[inl]] = False
        if len(planes) < 2:
            out.append(comp)
            continue
        for pl in planes:
            out.append({"pidx": idx[pl], "nvox": max(1, int(len(pl) * comp["nvox"] / len(idx)))})
        left = np.where(rem)[0]
        if len(left) > 50:
            out.extend({"pidx": idx[left][c["pidx"]], "nvox": c["nvox"]}
                       for c in voxel_instances(Q[left], np.ones(len(left), bool), vs=vs))
    return out


def describe(P: np.ndarray, nvox: int, vs: float) -> dict:
    mn, mx = P.min(0), P.max(0)
    c = P[:, :2] - P[:, :2].mean(0)
    w, V = np.linalg.eigh(np.cov(c.T) if len(c) > 2 else np.eye(2))
    if V[0, 1] < 0 or (abs(V[0, 1]) < 1e-6 and V[1, 1] < 0):
        V[:, 1] *= -1
    V[:, 0] = [-V[1, 1], V[0, 1]]
    u = c @ V[:, 1]
    v = c @ V[:, 0]
    L, D, H = float(np.ptp(u)), float(np.ptp(v)), float(mx[2] - mn[2])
    if w[1] < 1.5 * w[0]:  # near-isotropic footprint: PCA axes arbitrary, use axis-aligned extents
        L, D = sorted([float(mx[0] - mn[0]), float(mx[1] - mn[1])], reverse=True)
    return {"min": mn, "max": mx, "length": L, "depth": D, "height": H, "axis": V[:, 1].tolist(),
            "fill": nvox * vs**3 / max(L * D * H, 1e-3)}


def classify(f: dict, room_h: float, floor_z: float, hint: str | None = None,
             pack: str = "warehouse") -> tuple[str, float]:
    """Geometric class rules (v0). `pack` is "warehouse" (clear height > 4.5 m) or "indoor".

    These are size/shape rules, not a trained classifier: confidences are
    deliberately modest and a seg3d / learned label should replace them.
    """
    L, D, H = f["length"], f["depth"], f["height"]
    on_floor = f["min"][2] - floor_z < 0.3
    if H > 0.8 * room_h and L < 1.2 and D < 1.2 and D >= 0.12 and D / max(L, 1e-6) >= 0.25:
        return "column", 0.95  # roughly square section; a thin full-height strip is a wall fragment, not a column
    if H > 0.8 * room_h and D < 0.4 and L > 1.5:
        return "partition", 0.85
    if pack == "warehouse":
        if L > 6 and H > 3:
            return "rack", 0.9
        if 1.8 < L < 4.5 and 2.5 < H < 5 and on_floor:
            return "forklift", 0.7
        if L < 2.2 and D < 2.2 and H < 2.5 and on_floor:
            return "pallet", 0.85 if hint in (None, "furniture", "unknown") else 0.6
    else:
        if on_floor and L <= 0.8 and D <= 0.8 and 0.7 <= H <= 1.3:
            return "chair", 0.5
        if on_floor and 0.9 <= L <= 3.0 and 0.5 <= D <= 1.6 and 0.6 <= H <= 1.5:
            return "table", 0.5
    if hint == "furniture" or (pack == "indoor" and on_floor and H < 2.2):
        return "furniture", 0.4
    return ("object", 0.4) if hint else ("unclassified", 0.3)


# ---------------------------------------------------------------- analytics
def _clusters_1d(vals: np.ndarray, gap: float) -> list[np.ndarray]:
    vals = np.sort(vals)
    cut = np.where(np.diff(vals) > gap)[0]
    return [g for g in np.split(vals, cut + 1) if len(g)]


def min_area_axis(xy: np.ndarray, hint: np.ndarray) -> np.ndarray:
    """Long-side direction of the minimum-area bounding rectangle (rotating calipers).

    PCA is pulled off-axis by uneven contents (e.g. partly loaded racks); the
    tightest rectangle follows the frame itself.
    """
    sample = xy[:: max(1, len(xy) // 20000)]
    hull = sample[ConvexHull(sample).vertices]
    best, best_dir = np.inf, hint
    for k in range(len(hull)):
        e = hull[(k + 1) % len(hull)] - hull[k]
        n = np.linalg.norm(e)
        if n < 1e-9:
            continue
        d = e / n
        perp = np.array([-d[1], d[0]])
        u, v = hull @ d, hull @ perp
        area = np.ptp(u) * np.ptp(v)
        if area < best:
            best, best_dir = area, (d if np.ptp(u) >= np.ptp(v) else perp)
    return best_dir if best_dir @ hint >= 0 else -best_dir


def rack_analysis(P: np.ndarray, f: dict, floor_z: float):
    ax = min_area_axis(P[:, :2], np.array(f["axis"]))
    ax_perp = np.array([-ax[1], ax[0]])
    c0 = P[:, :2].mean(0)
    u = (P[:, :2] - c0) @ ax
    v = (P[:, :2] - c0) @ ax_perp
    z = P[:, 2] - floor_z
    top = z.max()
    ups = [float(g.mean()) for g in _clusters_1d(u[z > top - 0.5], 0.5)]
    lab = np.full(len(P), CLS["rack"], np.uint8)
    if len(ups) < 2:
        return None, lab
    vmin, vmax = np.percentile(v, 0.5), np.percentile(v, 99.5)
    front = (v < vmin + 0.15) & (v > vmin - 0.05)
    ub = np.floor((u[front] - ups[0]) / 0.2).astype(int)
    zb = np.floor(z[front] / 0.1).astype(int)
    nub = max(int((ups[-1] - ups[0]) / 0.2), 1)
    layers = []
    for zz in np.unique(zb):
        m = (zb == zz) & (ub >= 0) & (ub < nub)
        if len(np.unique(ub[m])) > 0.92 * nub and 0.5 < zz * 0.1 < top - 0.6:
            layers.append(zz * 0.1)
    beams = [(float(g.min()), float(g.max() + 0.1)) for g in _clusters_1d(np.array(layers), 0.15)] if layers else []
    bases = [0.0] + [b[1] for b in beams]
    depth = vmax - vmin
    sides = [(vmin, vmax)] if depth < 1.8 else [(vmin, vmin + depth / 2), (vmin + depth / 2, vmax)]
    slots = []
    for bi in range(len(ups) - 1):
        a, b = ups[bi], ups[bi + 1]
        npos = max(1, int(round((b - a - 0.1) / 1.3)))
        step = (b - a - 0.2) / npos
        for li, base in enumerate(bases):
            for si, (va, vb) in enumerate(sides):
                for k in range(npos):
                    ua = a + 0.1 + k * step + 0.15
                    ubb = a + 0.1 + (k + 1) * step - 0.15
                    m = (u > ua) & (u < ubb) & (v > va) & (v < vb) & (z > base + 0.2) & (z < base + 1.0)
                    cnt = int(m.sum())
                    xy = c0 + (ua + ubb) / 2 * ax + (va + vb) / 2 * ax_perp
                    slots.append({"bay": bi + 1, "level": li + 1, "side": "AB"[si] if len(sides) > 1 else "A",
                                  "pos": k + 1, "occupied": cnt > 25, "pts": cnt,
                                  "center": [round(float(xy[0]), 2), round(float(xy[1]), 2),
                                             round(float(base + floor_z + 0.6), 2)]})
    for bi in range(len(ups) - 1):
        a, b = ups[bi] + 0.12, ups[bi + 1] - 0.02
        for base in bases:
            m = (u > a) & (u < b) & (z > base + 0.02) & (z < base + 1.35) & (v > vmin + 0.03) & (v < vmax - 0.03)
            lab[m] = CLS["load"]
    occ = sum(s["occupied"] for s in slots)
    return {"bays": len(ups) - 1, "bay_width": round(float(np.median(np.diff(ups))), 2),
            "levels": len(bases), "beam_heights": [round(b[0], 2) for b in beams],
            "sides": len(sides), "slots_total": len(slots), "slots_occupied": occ,
            "utilization": round(occ / max(len(slots), 1), 3), "slots": slots}, lab


def wall_openings(P: np.ndarray, wall: dict, floor_z: float, ceil_z: float) -> list[dict]:
    """Door-like gaps in a wall: runs of 5 cm columns with no points between 0.3 and
    1.8 m (below any door head), at least 0.6 m wide, not at the wall ends.

    Columns are closed by +/-10 cm before searching so sparse walls do not produce
    ragged edges; the run is widened back by the same amount.
    """
    W = P[wall["idx"]]
    n = np.array(wall["normal"], dtype=np.float64)
    t = np.array([-n[1], n[0], 0.0])
    s = W @ t
    s0 = s.min()
    step, r = 0.05, 2
    sb = np.floor((s - s0) / step).astype(int)
    nb = int(sb.max()) + 1
    low = (W[:, 2] > floor_z + 0.3) & (W[:, 2] < floor_z + 1.8)
    filled = np.zeros(nb, bool)
    filled[np.unique(sb[low])] = True
    filled = ndimage.binary_dilation(filled, iterations=r)
    out, i = [], 0
    while i < nb:
        if filled[i]:
            i += 1
            continue
        j = i
        while j < nb and not filled[j]:
            j += 1
        w = (j - i + 2 * r) * step
        if w >= 0.6 and i > r and j < nb - r:
            # door head: lowest point above the opening where the wall really starts, i.e. with
            # at least 3 points in the 20 cm above it (isolated stray points are skipped)
            zs = np.sort(W[(sb >= i) & (sb < j) & (W[:, 2] > floor_z + 1.8), 2])
            dense = np.where(np.searchsorted(zs, zs + 0.2) - np.arange(len(zs)) >= 3)[0]
            hgt = float((zs[dense[0]] if len(dense) else (zs[0] if len(zs) else ceil_z)) - floor_z)
            c = (s0 + (i + j) / 2 * step) * t - wall["d"] * n
            out.append({"width": round(w, 2), "height": round(hgt, 2),
                        "center": [round(float(c[0]), 2), round(float(c[1]), 2)]})
        i = j
    return out


# ---------------------------------------------------------------- build
def build_scene(
    points: np.ndarray,
    *,
    up: UpAxis | None = None,
    up_axis: str = "auto",
    structure: list[dict] | None = None,
    parts: tuple[np.ndarray, list[dict]] | None = None,
    name: str = "scan",
    seg_voxel: float = 0.2,
    include_voxels: bool = True,
    detect_mep: bool = True,
) -> tuple[dict[str, Any], np.ndarray]:
    """Build the scene graph. Returns (scene, per-point class labels).

    detect_mep: segment overhead MEP (pipes, ducts, trays, conduit, lights, heads...) into
               elements M1.. and systems (scene["systems"]); see seg3d.scene.mep.

    structure: [{"label": "floor"|"wall"|"ceiling", "idx": int array, "id": str}, ...]
    parts:     (per-point part index or -1, [{"id": str, "label": str}, ...]) — seg3d objects,
               used as class hints and so viewers can highlight their own selectables.
    """
    global _rng
    _rng = np.random.default_rng(0)  # deterministic: the same scan always gives the same scene graph
    pts = np.asarray(points, dtype=np.float64)
    if up is None:
        planes = None
        if structure:
            planes = []
            for s in structure:
                if s["label"] in ("floor", "ceiling") and len(s["idx"]) > 3:
                    Q = pts[s["idx"]][:: max(1, len(s["idx"]) // 5000)]
                    _, _, vt = np.linalg.svd(Q - Q.mean(0), full_matrices=False)
                    nrm = vt[-1]
                    planes.append((nrm, -float(nrm @ Q.mean(0)), len(s["idx"])))
        up = detect_up_axis(pts, planes or None, force=up_axis)
    P = up.to_zup(pts)

    lab, fz, cz, walls = envelope(P, structure)
    room_h = cz - fz
    part_idx, part_meta = parts if parts is not None else (None, [])

    pack = "warehouse" if room_h > 4.5 else "indoor"
    comps = _split_partitions(P, voxel_instances(P, lab == 0, vs=seg_voxel), room_h, seg_voxel)
    # MEP: hung from the structure (or risers feeding it) -> its own segmentation, not floor objects
    assigned = np.zeros(len(P), bool)
    mep_parts = []
    keep = []
    for comp in comps:
        assigned[comp["pidx"]] = True
        if detect_mep and mep_mod.is_candidate(P[comp["pidx"]], fz, room_h):
            mep_parts.append(comp["pidx"])
        else:
            keep.append(comp)
    comps = keep
    mep_info: dict[str, Any] = {}
    mep_objs, systems = [], []
    if detect_mep and room_h >= 2.6:
        loose = np.where((lab == 0) & ~assigned & (P[:, 2] > fz + mep_mod.SUSPENDED_Z))[0]  # too sparse for an instance
        mep_idx = np.concatenate(mep_parts + [loose]) if mep_parts else loose
        if len(mep_idx) >= 30:
            els, systems, mep_info = mep_mod.detect_mep(P, mep_idx, fz, cz, yaw=mep_mod.building_yaw(walls))
            for el in els:
                Q = P[el["_pidx"]]
                lab[el["_pidx"]] = CLS[el["class"]]
                m = el["mep"]
                if "length_m" in m:
                    cross = sorted([m.get("diameter_m") or m.get("width_m") or 0.0, m.get("diameter_m") or m.get("height_m") or 0.0], reverse=True)
                    dims = {"length": m["length_m"], "depth": round(cross[0], 2), "height": round(cross[1], 2)} if m.get("axis") != "z" \
                        else {"length": round(cross[0], 2), "depth": round(cross[1], 2), "height": m["length_m"]}
                else:
                    e = Q.max(0) - Q.min(0)
                    dims = {"length": round(float(max(e[0], e[1])), 2), "depth": round(float(min(e[0], e[1])), 2), "height": round(float(e[2]), 2)}
                members = []
                if parts is not None:
                    pi = parts[0][el["_pidx"]]
                    pi = pi[pi >= 0]
                    if len(pi):
                        ids_, cnt = np.unique(pi, return_counts=True)
                        members = [parts[1][int(k)]["id"] for k, c in zip(ids_, cnt) if c >= max(5, 0.05 * len(Q)) or c == cnt.max()]
                mep_objs.append({"id": el["id"], "class": el["class"], "confidence": el["confidence"], "points": int(len(Q)),
                                 "voxels": 0, "bbox_min": [round(float(x), 2) for x in Q.min(0)],
                                 "bbox_max": [round(float(x), 2) for x in Q.max(0)], "dims": dims,
                                 "centroid": [round(float(x), 2) for x in Q.mean(0)], "parts": members, "mep": m,
                                 "_pidx": el["_pidx"], "_f": None})
    objs = []
    for comp in comps:
        Q = P[comp["pidx"]]
        f = describe(Q, comp["nvox"], seg_voxel)
        hint, members = None, []
        if part_idx is not None:
            pi = part_idx[comp["pidx"]]
            pi = pi[pi >= 0]
            if len(pi):
                ids, cnt = np.unique(pi, return_counts=True)
                hint = part_meta[int(ids[np.argmax(cnt)])].get("label")
                members = [part_meta[int(k)]["id"] for k, c in zip(ids, cnt) if c >= max(20, 0.05 * len(Q)) or c == cnt.max()]
        cls, conf = classify(f, room_h, fz, hint, pack)
        objs.append({"class": cls, "confidence": conf, "points": int(len(Q)), "voxels": comp["nvox"],
                     "bbox_min": [round(float(x), 2) for x in f["min"]],
                     "bbox_max": [round(float(x), 2) for x in f["max"]],
                     "dims": {"length": round(f["length"], 2), "depth": round(f["depth"], 2),
                              "height": round(f["height"], 2)},
                     "centroid": [round(float(x), 2) for x in Q.mean(0)],
                     "parts": members, "_pidx": comp["pidx"], "_f": f})
        lab[comp["pidx"]] = CLS[cls]

    for o in objs:
        if o["class"] == "rack":
            info, rl = rack_analysis(P[o["_pidx"]], o["_f"], fz)
            if info and info["beam_heights"]:
                o["rack"] = info
                lab[o["_pidx"]] = rl
            else:  # long and tall but no beam levels: not a pallet rack
                o["class"], o["confidence"] = "object", 0.4
                lab[o["_pidx"]] = CLS["object"]
    objs.sort(key=lambda o: (o["class"], round(o["centroid"][1]), o["centroid"][0]))
    counters: dict[str, int] = {}
    for o in objs:
        counters[o["class"]] = counters.get(o["class"], 0) + 1
        o["id"] = f'{PREFIX[o["class"]]}{counters[o["class"]]}'

    racks = sorted([o for o in objs if o["class"] == "rack"], key=lambda o: o["centroid"][1])
    aisles = []
    for a, b in zip(racks, racks[1:]):
        x0 = max(a["bbox_min"][0], b["bbox_min"][0]); x1 = min(a["bbox_max"][0], b["bbox_max"][0])
        y0, y1 = a["bbox_max"][1], b["bbox_min"][1]
        if x1 - x0 < 1 or y1 - y0 < 0.5:
            continue
        obst = [o for o in objs if o["class"] != "rack" and o["bbox_max"][1] > y0 and o["bbox_min"][1] < y1
                and o["bbox_max"][0] > x0 and o["bbox_min"][0] < x1
                and o["bbox_min"][2] < fz + BODY_BAND[1]]  # overhead items do not narrow the aisle floor
        eff = y1 - y0
        for o in obst:
            eff = min(eff, max(o["bbox_min"][1] - y0, y1 - o["bbox_max"][1]))
        aisles.append({"id": f"A{len(aisles) + 1}", "between": [a["id"], b["id"]], "width": round(y1 - y0, 2),
                       "length": round(x1 - x0, 2), "x_range": [round(x0, 2), round(x1, 2)],
                       "y_range": [round(y0, 2), round(y1, 2)], "obstructions": [o["id"] for o in obst],
                       "effective_width": round(eff, 2)})

    objs.extend(mep_objs)  # after racks / aisles: MEP has its own ids (M1..) and never blocks floor routes from above

    # Walls: exterior (envelope planes, E*) and interior partitions (W*), with openings.
    wall_list, doors = [], []
    for o in objs:
        if o["class"] == "partition":
            n, d = _vertical_plane(P[o["_pidx"]])
            walls.append({"normal": n.tolist(), "d": d, "idx": o["_pidx"], "id": o["id"]})
    ext = 0
    for w in walls:
        if "id" not in w:
            ext += 1
            w["id"] = f"E{ext}"
        W = P[w["idx"]]
        n = np.array(w["normal"], dtype=np.float64)
        t = np.array([-n[1], n[0], 0.0])
        s = W @ t
        a, b = (float(s.min()) * t - w["d"] * n)[:2], (float(s.max()) * t - w["d"] * n)[:2]
        top = float(np.percentile(W[:, 2], 99.5)) - fz
        ops = wall_openings(P, w, fz, cz)
        for op in ops:
            op["wall"] = w["id"]
            doors.append(op)
        length = float(s.max() - s.min())
        open_area = sum(op["width"] * min(op["height"], top) for op in ops)
        wall_list.append({"id": w["id"], "kind": "exterior" if w["id"][0] == "E" else "partition",
                          "start": [round(float(a[0]), 2), round(float(a[1]), 2)],
                          "end": [round(float(b[0]), 2), round(float(b[1]), 2)],
                          "length_m": round(length, 2), "height_m": round(top, 2),
                          "gross_area_m2": round(length * top, 1), "openings_m2": round(open_area, 1),
                          "net_area_m2": round(length * top - open_area, 1),
                          "doors": ops})
    # one door per opening: a thick wall's two faces each see the same gap
    uniq: list[dict] = []
    for d in sorted(doors, key=lambda d: -d["width"]):
        if not any(np.hypot(d["center"][0] - u["center"][0], d["center"][1] - u["center"][1]) < max(0.5, 0.6 * u["width"])
                   for u in uniq):
            uniq.append(d)
    keep = {id(d) for d in uniq}
    for wl in wall_list:
        wl["doors"] = [op for op in wl["doors"] if id(op) in keep]
        wl["openings_m2"] = round(sum(op["width"] * min(op["height"], wl["height_m"]) for op in wl["doors"]), 1)
        wl["net_area_m2"] = round(wl["gross_area_m2"] - wl["openings_m2"], 1)
    doors = uniq
    # stable door ids by position (south to north, then west to east), independent of fit direction
    doors.sort(key=lambda d: (round(d["center"][1], 1), d["center"][0]))
    for k, d in enumerate(doors, start=1):
        d["id"] = f"D{k}"
    for wl in wall_list:
        wl["doors"] = [op["id"] for op in wl["doors"]]

    # floor grid: 10 cm (doors ~0.8-1 m, routing clearances), 25 cm above 5000 m2
    g = 0.1 if np.ptp(P[:, 0]) * np.ptp(P[:, 1]) < 5000 else 0.25
    gx0, gy0 = float(P[:, 0].min()), float(P[:, 1].min())
    nx = int(np.ceil(np.ptp(P[:, 0]) / g)) + 1
    ny = int(np.ceil(np.ptp(P[:, 1]) / g)) + 1
    objm = lab == CLS["wall"]
    for o in objs:
        objm[o["_pidx"]] = True
    gi = ((P[objm, 0] - gx0) / g).astype(int)
    gj = ((P[objm, 1] - gy0) / g).astype(int)
    hz = P[objm, 2] - fz
    is_mep = np.isin(lab[objm], MEP_CODES)
    topz = np.zeros((nx, ny), np.float32)  # top of floor-standing objects (MEP overhead excluded)
    np.maximum.at(topz, (gi[~is_mep], gj[~is_mep]), hz[~is_mep])
    over = np.full((nx, ny), 255.0, np.float32)  # bottom of the lowest overhead MEP (25.5 m = none)
    hi = is_mep & (hz > mep_mod.SUSPENDED_Z)
    np.minimum.at(over, (gi[hi], gj[hi]), hz[hi])
    lowm = (hz >= BODY_BAND[0]) & (hz < BODY_BAND[1])
    occ2 = np.zeros((nx, ny), bool)
    occ2[gi[lowm], gj[lowm]] = True
    if ext:
        occ2[0, :] = occ2[-1, :] = occ2[:, 0] = occ2[:, -1] = True
        if g < 0.2:  # thin walls: close one more ring so the outside is never "free"
            occ2[1, :] = occ2[-2, :] = occ2[:, 1] = occ2[:, -2] = True

    scene: dict[str, Any] = {
        "meta": {"name": name, "points": int(len(P)), "units": "scan units (usually m)",
                 "voxel_size_segmentation": seg_voxel, "pack": pack, "grid_origin": [round(gx0, 3), round(gy0, 3), round(fz, 3)],
                 "pipeline": "seg3d structure + VoxelMind voxel instances" if structure else "VoxelMind standalone"},
        "frame": up.to_dict(),
        "envelope": {"floor_z": round(fz, 3), "ceiling_z": round(cz, 3), "clear_height": round(room_h, 2),
                     "footprint": [round(float(np.ptp(P[:, 0])), 2), round(float(np.ptp(P[:, 1])), 2)],
                     "walls": ext, "partitions": len(walls) - ext,
                     "floor_area": round(float(np.ptp(P[:, 0]) * np.ptp(P[:, 1])), 1)},
        "counts": {}, "objects": objs, "aisles": aisles, "doors": doors, "walls": wall_list,
        "floor_grid": {"cell": g, "nx": nx, "ny": ny, "free_area_m2": round(float((~occ2).sum() * g * g), 1),
                       "occupied_bits": base64.b64encode(np.packbits(occ2.T.ravel())).decode(),
                       "top_height_dm": base64.b64encode(np.clip(topz.T * 10, 0, 255).astype(np.uint8).ravel()).decode(),
                       # underside of the lowest overhead MEP per cell, cm above the floor (uint16, 65535 = none)
                       "overhead_bottom_cm": base64.b64encode(np.where(over.T < 255, np.clip(np.floor(over.T * 100), 0, 65534), 65535)
                                                              .astype("<u2").ravel()).decode()},
        "classes": CLS,
        "systems": systems,
    }
    if mep_info:
        scene["meta"]["mep"] = {**mep_info, "method": "overhead voxel runs + cross-section fits (seg3d.scene.mep v0)"}
    if include_voxels:
        scene["voxels"] = _voxel_payload(P, lab, objs, (gx0, gy0, fz))
    for o in objs:
        o.pop("_pidx"); o.pop("_f")
        scene["counts"][o["class"]] = scene["counts"].get(o["class"], 0) + 1
    build_spaces_and_relations(scene, ~occ2.T)
    return scene, lab


def _voxel_payload(P, lab, objs, origin, vs: float = 0.25) -> dict:
    keep = lab != CLS["ceiling"]
    ijk = np.clip(np.floor((P[keep] - np.array(origin)) / vs).astype(np.int64), 0, 255)
    key = (ijk[:, 0] << 16) | (ijk[:, 1] << 8) | ijk[:, 2]
    order = np.argsort(key)
    key, lk = key[order], lab[keep][order]
    uk, first = np.unique(key, return_index=True)
    vl = np.maximum.reduceat(lk, first)
    oid = np.full(len(P), -1, np.int32)
    for k, o in enumerate(objs):
        oid[o["_pidx"]] = k
    vo = np.maximum.reduceat(oid[keep][order], first)
    vox = np.stack([(uk >> 16) & 255, (uk >> 8) & 255, uk & 255, vl]).T.astype(np.uint8)
    return {"size": vs, "n": int(len(vox)), "data": base64.b64encode(vox.ravel()).decode(),
            "obj": base64.b64encode(vo.astype(np.int16).ravel()).decode()}


# ---------------------------------------------------------------- seg3d bridge
def transfer_labels(src: np.ndarray, labels: np.ndarray, dst: np.ndarray, max_dist: float = 0.15) -> np.ndarray:
    """Nearest-neighbour label transfer from a (downsampled) labelled cloud to the full-resolution one.

    Points farther than `max_dist` from any labelled point get -1 (unlabelled): the scene graph then
    segments them itself, which is what thin MEP (rods, heads, conduit) removed by downsampling and
    outlier filtering needs.
    """
    from scipy.spatial import cKDTree

    d, i = cKDTree(src).query(dst, k=1, distance_upper_bound=max_dist, workers=-1)
    out = np.full(len(dst), -1, np.int64)
    ok = np.isfinite(d)
    out[ok] = labels[i[ok]]
    return out


def build_scene_from_selectables(out_dir: str | Path, points: np.ndarray | str | Path | bool | None = None,
                                 **kw) -> tuple[dict[str, Any], np.ndarray]:
    """Build the scene from a `seg3d selectables` export (overview.ply + labels.npy + manifest.json).

    points: the full-resolution scan (array or any format seg3d reads). The export is downsampled and
    outlier-filtered for segmentation; with `points`, its labels are transferred to every original point
    and the scene graph (MEP above all) works at full resolution. None (default): use the manifest's
    `source` scan when that file still exists. False: the export only.
    """
    from .plyio import read_ply_xyz

    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    pts = read_ply_xyz(out_dir / manifest.get("outputs", {}).get("overview", "overview.ply"))
    labels = np.load(out_dir / "labels.npy")
    if len(labels) != len(pts):
        raise ValueError("labels.npy does not match overview.ply; re-run seg3d selectables with labels enabled")
    if points is None:
        src = manifest.get("source")
        points = src if src and Path(src).is_file() else None
    if points is not None and points is not False:
        if not isinstance(points, np.ndarray):
            from ..formats import load_any
            points = load_any(points, max_points=None).points
        full = np.asarray(points, dtype=np.float64)
        labels = transfer_labels(np.asarray(pts, np.float64), labels, full)
        pts = full
        kw.setdefault("name", Path(str(manifest.get("source") or out_dir.name)).name)
    objects = manifest["objects"]
    if any("index" not in o for o in objects):
        raise ValueError("manifest has no object 'index' field; re-run with seg3d >= 0.3")
    by_index = {int(o["index"]): k for k, o in enumerate(objects)}
    lut = np.full(max(by_index, default=0) + 1, -1, np.int64)
    for k_index, k in by_index.items():
        lut[k_index] = k
    part_idx = np.full(len(pts), -1, np.int64)
    valid = (labels >= 0) & (labels < len(lut))
    part_idx[valid] = lut[labels[valid]]
    structure = [{"label": o["label"], "idx": np.where(labels == int(o["index"]))[0], "id": o["id"]}
                 for o in objects if o["kind"] == "structure" and o["label"] in ("floor", "wall", "ceiling")]
    up = None
    if "up_axis" in manifest:
        R = np.array(manifest["up_axis"]["rotation_to_zup"], dtype=np.float64)
        up = UpAxis(np.array(manifest["up_axis"]["up"]), R, manifest["up_axis"].get("source", "manifest"))
    meta = [{"id": o["id"], "label": o["label"]} for o in objects]
    kw.setdefault("name", Path(str(manifest.get("source") or out_dir.name)).name)
    return build_scene(pts, up=up, structure=structure, parts=(part_idx, meta), **kw)
