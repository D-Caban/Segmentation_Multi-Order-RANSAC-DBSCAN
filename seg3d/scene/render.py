"""Any scan -> VoxelMind viewer payloads (voxels.json + imperial scene.json).

    process_file(path)  read (seg3d.formats) -> units -> recentre -> scene graph -> voxel model

Voxel model (VoxelForge-style look):
  * voxel size adapts to the scan (about 1/400 of its size, 1 in .. 6 in), capped at ~1.6 M voxels
  * one class per voxel from the scene graph; per-class closing fills scan gaps so surfaces read solid
  * colour: the scan's own RGB averaged per voxel when the file has colour; otherwise class
    materials (concrete, wall panels, rack steel, cartons, pallet wood...) with low-frequency mottling
  * the browser meshes exposed faces with per-vertex ambient occlusion, sun shadows, tone mapping
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from .core import CLS, MEP_CODES, build_scene

FT = 3.280839895
UNITS = {"m": 1.0, "ft": 0.3048, "usft": 1200 / 3937, "in": 0.0254, "cm": 0.01, "mm": 0.001}


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def hash01(*ints: np.ndarray) -> np.ndarray:
    h = np.zeros_like(ints[0], dtype=np.uint64)
    for k, v in enumerate(ints):
        h ^= (v.astype(np.uint64) + np.uint64(0x9E3779B9 + k)) * np.uint64(0x85EBCA6B)
        h = (h ^ (h >> np.uint64(13))) * np.uint64(0xC2B2AE35)
    return ((h >> np.uint64(40)) & np.uint64(0xFFFF)).astype(np.float64) / 65535.0


def value_noise(x: np.ndarray, y: np.ndarray, scale: float, seed: int = 1) -> np.ndarray:
    gx, gy = x / scale, y / scale
    x0, y0 = np.floor(gx).astype(np.int64), np.floor(gy).astype(np.int64)
    fx, fy = gx - x0, gy - y0
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    s = np.full_like(x0, seed)
    a, b = hash01(x0, y0, s), hash01(x0 + 1, y0, s)
    c, d = hash01(x0, y0 + 1, s), hash01(x0 + 1, y0 + 1, s)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def guess_units(P: np.ndarray) -> str:
    """Scans are usually metres. A building over 2 km across is almost certainly millimetres."""
    span = float(np.ptp(P, 0).max())
    return "mm" if span > 2000 else "m"


def choose_voxel(P_zup: np.ndarray, lab: np.ndarray, max_voxels: int = 1_600_000) -> float:
    span = float(np.ptp(P_zup, 0).max())
    vs = float(np.clip(span / 400.0, 0.0254, 0.1524))  # 1 in .. 6 in
    keep = lab != CLS["ceiling"]
    for _ in range(16):
        n = len(np.unique(np.floor(P_zup[keep] / vs).astype(np.int64) @ np.array([1, 1 << 21, 1 << 42])))
        # enough voxels to stay under the cap (closing adds ~20-30 %), and enough points per voxel
        # (~5) that surfaces come out solid rather than pitted
        if (n <= max_voxels / 1.3 and keep.sum() / max(n, 1) >= 5) or vs >= 0.1524:
            break
        vs *= 1.12
    return vs


def voxel_payload(P: np.ndarray, lab: np.ndarray, scene: dict, colors: np.ndarray | None = None,
                  vs: float | None = None, materials: bool = True) -> dict:
    """P: points in the scene frame (Z-up, metres). Returns the viewer's voxels.json dict (feet)."""
    fz = scene["envelope"]["floor_z"]
    vs = vs or choose_voxel(P, lab)
    oid = np.full(len(P), -1, np.int32)
    mep_pts = np.where(np.isin(lab, MEP_CODES))[0]
    Pm, lm = P[mep_pts], lab[mep_pts]
    for k, o in enumerate(scene["objects"]):
        mn, mx = np.array(o["bbox_min"]) - 0.02, np.array(o["bbox_max"]) + 0.02
        if "mep" in o:  # MEP boxes overlap (a head under its branch): match the element's own class too
            sel = mep_pts[np.all((Pm >= mn) & (Pm <= mx), axis=1) & (lm == CLS[o["class"]])]
            oid[sel[oid[sel] < 0]] = k
            continue
        m = np.all((P >= mn) & (P <= mx), axis=1) & (lab >= CLS["column"]) & ~np.isin(lab, MEP_CODES)
        oid[m & (oid < 0)] = k

    keep = lab != CLS["ceiling"]  # cutaway: no roof
    Pk, lk, ok = P[keep], lab[keep], oid[keep]
    origin = Pk.min(0)
    ijk = np.floor((Pk - origin) / vs).astype(np.int64)
    shape = tuple(int(s) for s in ijk.max(0) + 1)
    cls_grid = np.zeros(shape, np.uint8)
    obj_grid = np.full(shape, -1, np.int16)
    # de-speckle: a flat surface straddling a voxel boundary scatters points over two layers, and the
    # thinly hit layer shows as single-voxel bumps. Drop voxels with little support (< 30 % of their
    # class's median hits) when a well-supported voxel of the same class is face-adjacent; closing below
    # fills any hole this leaves.
    flat = np.ravel_multi_index(tuple(ijk.T), shape)
    u, inv, hits = np.unique(flat, return_inverse=True, return_counts=True)
    vcls = np.zeros(len(u), np.int64)
    np.maximum.at(vcls, inv, lk.astype(np.int64))
    med = np.zeros(int(vcls.max()) + 1)
    for c in np.unique(vcls):
        med[c] = np.median(hits[vcls == c])
    support = np.zeros(shape, np.float32)
    support.ravel()[u] = hits / np.maximum(med[vcls], 1)
    strong = ndimage.binary_dilation(support >= 0.6, structure=ndimage.generate_binary_structure(3, 1))
    weak = (support > 0) & (support < 0.3) & strong & (np.median(hits) >= 4)
    keep_pt = ~weak.ravel()[flat]
    ijk, lk, ok = ijk[keep_pt], lk[keep_pt], ok[keep_pt]
    if colors is not None:
        colors = np.asarray(colors)[keep][keep_pt]
        keep = slice(None)
    order = np.argsort(lk, kind="stable")  # higher class code wins a shared voxel
    cls_grid[tuple(ijk[order].T)] = lk[order] + 1
    obj_grid[tuple(ijk[order].T)] = ok[order]

    # scan colour, averaged per voxel
    col_grid = None
    if colors is not None:
        flat = np.ravel_multi_index(tuple(ijk.T), shape)
        u, inv = np.unique(flat, return_inverse=True)
        cnt = np.bincount(inv)
        mean = np.stack([np.bincount(inv, np.asarray(colors)[keep][:, c]) for c in range(3)], 1) / cnt[:, None]
        col_grid = np.zeros(shape + (3,), np.float32)
        col_grid.reshape(-1, 3)[u] = mean

    for c in np.unique(cls_grid[cls_grid > 0]):  # close scan gaps per class, inside the class's own box
        where = np.argwhere(cls_grid == c)
        lo, hi = np.maximum(where.min(0) - 2, 0), np.minimum(where.max(0) + 3, cls_grid.shape)
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        cg, og = cls_grid[box], obj_grid[box]
        m = cg == c
        closed = ndimage.binary_closing(m, structure=np.ones((3, 3, 3)), iterations=1)
        new = closed & (cg == 0)
        if not new.any():
            continue
        cg[new] = c
        near = ndimage.grey_dilation(np.where(m, og + 1, 0), size=(3, 3, 3))
        og[new] = (near[new] - 1).astype(np.int16)
        if col_grid is not None:  # filled voxels take the mean colour of their filled neighbours
            cb = col_grid[box]
            w = ndimage.uniform_filter(m.astype(np.float32), 3)
            for ch in range(3):
                s = ndimage.uniform_filter(np.where(m, cb[..., ch], 0), 3)
                cb[..., ch][new] = s[new] / np.maximum(w[new], 1e-6)

    _fill_planar_gaps(cls_grid, obj_grid, col_grid)

    vi = np.argwhere(cls_grid > 0)
    cls = cls_grid[tuple(vi.T)] - 1
    obj = obj_grid[tuple(vi.T)]
    c = origin + (vi + 0.5) * vs
    x, y, z = c[:, 0], c[:, 1], c[:, 2] - fz

    jit = hash01(vi[:, 0], vi[:, 1], vi[:, 2])[:, None] - 0.5
    if col_grid is not None:
        rgb = np.clip(col_grid[tuple(vi.T)] * (1 + 0.04 * jit * 2), 0, 1)
        source = "scan colour (mean RGB per voxel)"
    else:
        rgb = class_materials(x, y, z, cls, obj, vi, scene, jit) if materials else np.full((len(vi), 3), 0.6)
        source = "class materials (the scan has no colour)"
    return {"voxel_size_ft": vs * FT, "origin_ft": [float(v * FT) for v in origin[:2]] + [float((origin[2] - fz) * FT)],
            "dims": [int(v) for v in shape], "n": int(len(vi)),
            "ijk": b64(vi.astype("<u2")), "rgb": b64((rgb * 255).round().astype(np.uint8)),
            "cls": b64(cls.astype(np.uint8)), "obj": b64(obj.astype("<i2")),
            "classes": dict(CLS), "colour_source": source, "note": f"Colour: {source}."}


PLANAR = ("floor", "wall", "partition")


def _fill_planar_gaps(cls_grid: np.ndarray, obj_grid: np.ndarray, col_grid: np.ndarray | None,
                      iterations: int = 5, min_neighbours: int = 4) -> None:
    """Close sampling gaps inside walls, floors and partitions.

    A scanned wall thinner than the scan's point spacing leaves a voxel layer that is only partly filled
    (about half at 4 in voxels for a typical scan), which reads as a sieve. The 3-D closing in
    voxel_payload cannot fix a one-voxel-thick surface, so this works in the surface's own plane: an empty
    cell with at least `min_neighbours` (4) of its 8 in-plane neighbours in a planar class joins that
    class, repeated until nothing changes. A cell just outside the straight edge of a real opening (a door,
    a window) has only 3 such neighbours, so openings stay open.
    """
    kernel = np.ones((3, 3), np.int32)
    kernel[1, 1] = 0
    for name in PLANAR:
        code = CLS.get(name)
        if code is None:
            continue
        c = code + 1
        where = np.argwhere(cls_grid == c)
        if len(where) < 50:
            continue
        lo, hi = np.maximum(where.min(0) - 1, 0), np.minimum(where.max(0) + 2, cls_grid.shape)
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        cg, og = cls_grid[box], obj_grid[box]
        for _ in range(iterations):
            m = cg == c
            add = np.zeros_like(m)
            for axis in range(3):  # the plane normal to each axis in turn
                k3 = np.expand_dims(kernel, axis)
                n = ndimage.convolve(m.astype(np.int32), k3, mode="constant")
                add |= (n >= min_neighbours)
            add &= cg == 0
            if not add.any():
                break
            cg[add] = c
            og[add] = -1
            if col_grid is not None:  # filled voxels take the mean colour of their filled neighbours
                cb = col_grid[box]
                w = ndimage.uniform_filter(m.astype(np.float32), 3)
                for ch in range(3):
                    s_ = ndimage.uniform_filter(np.where(m, cb[..., ch], 0), 3)
                    cb[..., ch][add] = s_[add] / np.maximum(w[add], 1e-6)


def class_materials(x, y, z, cls, obj, vi, scene, jit) -> np.ndarray:
    rgb = np.zeros((len(cls), 3))
    low = value_noise(x, y, 2.5)[:, None] - 0.5

    def put(mask, col, grain=0.06, mottle=0.08):
        rgb[mask] = np.clip(np.array(col) / 255.0 * (1 + grain * jit[mask] * 2 + mottle * low[mask] * 2), 0, 1)

    floor = cls == CLS["floor"]
    put(floor, (148, 146, 140), 0.05, 0.14)                              # sealed concrete
    for a in scene.get("aisles", []):                                     # aisle safety lines
        (x0, x1), (y0, y1) = a["x_range"], a["y_range"]
        for ye in (y0 + 0.15, y1 - 0.15):
            put(floor & (x > x0) & (x < x1) & (np.abs(y - ye) < 0.06), (228, 182, 22), 0.04, 0.05)
    rgb[floor & ((np.abs(((x + 3) % 6) - 3) < 0.04) | (np.abs(((y + 3) % 6) - 3) < 0.04))] *= 0.82
    wall = (cls == CLS["wall"]) | (cls == CLS["partition"])
    put(wall, (196, 200, 204), 0.03, 0.05)
    rgb[wall & (np.abs(((x + y + 0.5) % 1.0) - 0.5) < 0.04)] *= 0.86
    rgb[wall & (z < 1.0)] *= 0.9
    col = cls == CLS["column"]
    put(col, (130, 128, 124), 0.04, 0.06)
    put(col & (z < 1.2), (232, 186, 24), 0.03, 0.03)
    rack = cls == CLS["rack"]
    put(rack, (30, 78, 158), 0.04, 0.03)
    beams = {round(h, 2) for o in scene["objects"] if "rack" in o for h in o["rack"]["beam_heights"]}
    for h in beams:
        put(rack & (z >= h - 0.05) & (z <= h + 0.2), (226, 102, 27), 0.04, 0.03)
    tone = hash01(np.floor(x / 1.2).astype(np.int64), np.floor(z / 1.8).astype(np.int64),
                  np.floor(y / 1.1).astype(np.int64))[:, None]
    carton = np.array([181, 140, 92]) * (0.85 + 0.25 * tone) + np.array([12, 10, 8]) * (tone > 0.8)
    load = cls == CLS["load"]
    rgb[load] = np.clip(carton[load] / 255.0 * (1 + 0.05 * jit[load] * 2), 0, 1)
    put(load & ((z % 1.8) < 0.14), (162, 122, 76), 0.08, 0.04)
    pal = cls == CLS["pallet"]
    rgb[pal] = np.clip(carton[pal] / 255.0, 0, 1)
    put(pal & (z < 0.15), (162, 122, 76), 0.08, 0.04)
    fk = cls == CLS["forklift"]
    put(fk, (236, 176, 10), 0.03, 0.03)
    put(fk & (z > 2.15), (52, 54, 58), 0.04, 0.02)
    put(fk & (z < 0.35), (28, 28, 30), 0.03, 0.02)
    # MEP: painted sprinkler pipe, copper water pipe, galvanised duct / tray, EMT, white fixtures
    objs = scene["objects"]
    stype = np.array([(o.get("mep") or {}).get("system_type") or "" for o in objs] + [""], dtype=object)[np.where(obj >= 0, obj, len(objs))]
    pipe = (cls == CLS["pipe"]) | (cls == CLS["fitting"])
    put(pipe, (128, 132, 138), 0.04, 0.02)
    put(pipe & (stype == "fire_protection"), (178, 30, 36), 0.04, 0.02)
    put(pipe & (stype == "plumbing"), (176, 112, 62), 0.05, 0.03)
    put(cls == CLS["conduit"], (182, 186, 190), 0.04, 0.02)
    put(cls == CLS["duct"], (176, 182, 188), 0.05, 0.03)
    put(cls == CLS["cable_tray"], (150, 156, 162), 0.05, 0.03)
    put(cls == CLS["light"], (236, 236, 230), 0.02, 0.01)
    put((cls == CLS["light"]) & (z < np.array([o["bbox_min"][2] for o in objs] + [0.0])[np.where(obj >= 0, obj, len(objs))] - scene["envelope"]["floor_z"] + 0.06),
        (255, 246, 214), 0.01, 0.0)  # lens
    put(cls == CLS["sprinkler"], (206, 172, 84), 0.04, 0.02)
    put(cls == CLS["diffuser"], (232, 233, 230), 0.02, 0.01)
    put(cls == CLS["hanger"], (92, 95, 100), 0.03, 0.02)
    put(cls == CLS["mep"], (140, 142, 146), 0.05, 0.03)
    put(cls == CLS["furniture"], (120, 98, 78), 0.05, 0.04)
    put(cls == CLS["table"], (150, 116, 82), 0.05, 0.04)
    put(cls == CLS["chair"], (70, 74, 82), 0.05, 0.04)
    other = rgb.sum(1) == 0                                               # generic objects: muted hue per object
    if other.any():
        h = hash01(obj[other].astype(np.int64) + 7)[:, None]
        base = np.array([[150, 140, 128], [120, 135, 150], [140, 150, 128], [158, 132, 120]])[(h[:, 0] * 4).astype(int) % 4]
        rgb[other] = np.clip(base / 255.0 * (1 + 0.06 * jit[other] * 2), 0, 1)
    return rgb


LEN = {"bbox_min", "bbox_max", "centroid", "center", "x_range", "y_range", "width", "length", "depth", "height",
       "effective_width", "bay_width", "beam_heights", "clear_height", "footprint", "start", "end", "label_point",
       "length_m", "height_m", "max_clear_width_m", "width_m", "cell", "floor_z", "ceiling_z", "gap_m", "leaves_m",
       "diameter_m", "bottom_elev_m", "top_elev_m", "lowest_elev_m", "deflector_elev_m", "fit_rms_m", "range_noise_m",
       "lowest_overhead_m"}
AREA = {"free_area_m2", "floor_area", "area_m2", "gross_area_m2", "net_area_m2", "openings_m2", "footprint_m2"}


def to_imperial(scene: dict) -> dict:
    """Feet / square feet everywhere; heights (z) measured from the floor."""
    fz = scene["envelope"]["floor_z"]

    def conv(v, f):
        if isinstance(v, list):
            return [conv(x, f) for x in v]
        return round(v * f, 2) if isinstance(v, (int, float)) and not isinstance(v, bool) else v

    def walk(d):
        if isinstance(d, dict):
            out = {}
            for k, v in d.items():
                nk = k.replace("_m2", "_ft2").replace("_m", "_ft") if (k in LEN or k in AREA) and k.endswith(("_m", "_m2")) else k
                if k in AREA:
                    out[nk] = conv(v, FT * FT)
                elif k in LEN:
                    out[nk] = conv(v, FT)
                elif k == "dims" and isinstance(v, dict):
                    out[k] = {a: conv(b, FT) for a, b in v.items()}
                else:
                    out[nk] = walk(v)
            return out
        if isinstance(d, list):
            return [walk(x) for x in d]
        return d

    sc = walk({k: v for k, v in scene.items() if k not in ("voxels",)})
    for o in sc["objects"]:
        for key in ("bbox_min", "bbox_max", "centroid"):
            o[key][2] = round(o[key][2] - fz * FT, 2)
        for s in o.get("rack", {}).get("slots", []):
            s["center"][2] = round(s["center"][2] - fz * FT, 2)
        for key in ("start", "end"):  # MEP centreline ends: heights from the floor like everything else
            if key in o.get("mep", {}):
                o["mep"][key][2] = round(o["mep"][key][2] - fz * FT, 2)
    sc["meta"]["grid_origin"] = [round(v * FT, 6) for v in scene["meta"]["grid_origin"][:2]] + [0.0]
    sc["floor_grid"]["cell"] = scene["floor_grid"]["cell"] * FT  # exact: rounding drifts across the grid
    sc["envelope"]["floor_ft"] = 0.0
    sc["meta"]["units"] = "ft"
    return sc


def process_cloud(cloud, name: str = "scan", units: str = "auto", up_axis: str = "auto",
                  progress=lambda stage: None) -> tuple[dict[str, Any], dict[str, Any]]:
    """seg3d.formats.Cloud -> (imperial scene.json dict, voxels.json dict)."""
    P = np.asarray(cloud.points, np.float64)
    u = guess_units(P) if units == "auto" else units
    if u not in UNITS:
        raise ValueError(f"units must be one of auto, {', '.join(UNITS)}")
    offset = P.min(0)
    P = (P - offset) * UNITS[u]  # recentre (georeferenced coordinates) and convert to metres
    progress("scene graph")
    scene, lab = build_scene(P, up_axis=up_axis, name=name, include_voxels=False)
    R = np.array(scene["frame"]["rotation_to_zup"])
    progress("voxel model")
    vox = voxel_payload(P @ R.T, lab, scene, cloud.colors)
    sc = to_imperial(scene)
    sc["source"] = {**{k: v for k, v in cloud.info.items() if isinstance(v, (int, float, str))},
                    "units_in_file": u, "units_guessed": units == "auto",
                    "offset_removed": [round(float(v), 4) for v in offset]}
    return sc, vox


def process_file(path: str | Path, units: str = "auto", up_axis: str = "auto", max_points: int = 5_000_000,
                 progress=lambda stage: None) -> tuple[dict[str, Any], dict[str, Any]]:
    from ..formats import load_any

    progress("reading file")
    cloud = load_any(path, max_points=max_points)
    return process_cloud(cloud, name=Path(path).name, units=units, up_axis=up_axis, progress=progress)
