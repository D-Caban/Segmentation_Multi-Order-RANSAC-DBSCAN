"""MEP segmentation (v0): overhead points -> straight runs -> pipes, ducts, trays, conduit, lights -> systems.

numpy + scipy only, in the scene's Z-up frame (metres).

  1. Candidates: suspended voxel instances (nothing within 2.2 m of the floor), instances that are
     mostly overhead with only a pipe-thin part below 2.2 m (risers), and overhead points too sparse
     to form an instance.
  2. Fine voxel grid (8 cm; coarser for very large scans), closed once so thin pipes read continuous.
  3. Per voxel, the longest straight run through it along x, y and z. A voxel joins the axis of its
     longest run when that run is >= 0.45 m; the rest are compact blobs (heads, fittings, diffusers).
  4. Same-axis runs and blobs become elements; collinear pieces split by tees merge back.
  5. Cross-section fit in the plane normal to the run: circle (diameter) vs rectangle (width x
     height, open top allowed) -> pipe / conduit / round or rectangular duct / cable tray / light.
  6. Element contact graph -> systems: sprinkler heads => fire protection; rectangular duct => HVAC
     (supply when it feeds drops / diffusers, else return); tray => electrical (+ conduit); isolated
     fixtures in rows => lighting; other pipe => plumbing. Rods that reach the roof are hangers and
     support what they touch.

Runs are assumed parallel to the building axes (walls give the yaw). Sizes snap to nominal tables:
NPS pipe OD, EMT conduit OD, whole-inch ducts, standard tray widths. Labels are geometric rules with
modest confidences, tuned on synthetic data: a labelled real benchmark has to come before accuracy
claims on real scans.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage

IN = 0.0254
NPS = [(0.5, 0.840), (0.75, 1.050), (1, 1.315), (1.25, 1.660), (1.5, 1.900), (2, 2.375), (2.5, 2.875), (3, 3.5),
       (4, 4.5), (5, 5.563), (6, 6.625), (8, 8.625), (10, 10.75), (12, 12.75)]
EMT = [(0.5, 0.706), (0.75, 0.922), (1, 1.163), (1.25, 1.510), (1.5, 1.740), (2, 2.197)]
TRAY_W = [6, 9, 12, 18, 24, 30, 36]
SYSTEM_TYPES = {  # prefix, label, colour (Revizto-style system palette)
    "fire_protection": ("FP", "Fire protection (sprinkler)", "#d7263d"),
    "hvac_supply": ("HS", "HVAC supply air", "#1f6fd1"),
    "hvac_return": ("HR", "HVAC return air", "#2e9e4f"),
    "electrical": ("EL", "Electrical (tray and conduit)", "#f08a24"),
    "lighting": ("LT", "Lighting", "#f2c230"),
    "plumbing": ("PL", "Plumbing / process pipe", "#7b4fb8"),
    "unknown": ("MX", "Unclassified MEP", "#8a8f98"),
}
MEP_CLASSES = ("pipe", "duct", "cable_tray", "conduit", "light", "sprinkler", "diffuser", "hanger", "fitting", "mep")
RUN_CLASSES = ("pipe", "duct", "cable_tray", "conduit")
SUSPENDED_Z = 2.2  # m above the floor: nothing floor-standing below this means "hung from the structure"
_ORDER = {c: k for k, c in enumerate(("pipe", "conduit", "duct", "cable_tray", "light", "sprinkler", "diffuser",
                                      "fitting", "mep", "hanger"))}


# ------------------------------------------------------------------ candidates
def is_candidate(Q: np.ndarray, fz: float, room_h: float) -> bool:
    """Suspended (nothing within 2.2 m of the floor), or mostly overhead with a pipe-thin part below (a riser)."""
    if room_h < 2.6:
        return False
    below = Q[:, 2] - fz < SUSPENDED_Z
    if not below.any():
        return True
    B = Q[below]
    return bool(np.ptp(B[:, 0]) < 0.35 and np.ptp(B[:, 1]) < 0.35 and below.mean() < 0.5)


def building_yaw(walls: list[dict]) -> float:
    """Yaw of the building grid from the longest walls (radians, in [-45, 45) degrees)."""
    if not walls:
        return 0.0
    angs, wts = [], []
    for w in walls:
        n = np.asarray(w["normal"], float)
        angs.append(math.atan2(n[1], n[0]))
        wts.append(len(w["idx"]))
    a = np.asarray(angs) * 4  # 90-degree symmetric mean
    m = math.atan2(float(np.sum(np.sin(a) * wts)), float(np.sum(np.cos(a) * wts))) / 4
    return float(m)


# ------------------------------------------------------------------ voxel runs
def _run_lengths(mask: np.ndarray, axis: int) -> np.ndarray:
    """Length (voxels) of the straight run of True through every voxel along `axis`."""
    m = np.moveaxis(mask, axis, -1)
    n = m.shape[-1]
    dt = np.int16 if n < 32000 else np.int32
    pos = np.arange(n, dtype=dt)
    neg = dt(-1)
    f = pos - np.maximum.accumulate(np.where(m, neg, pos), axis=-1)
    mr = m[..., ::-1]
    b = (pos - np.maximum.accumulate(np.where(mr, neg, pos), axis=-1))[..., ::-1]
    return np.moveaxis(np.where(m, f + b - 1, 0).astype(dt), -1, axis)


def _line(axis: int) -> np.ndarray:
    s = [1, 1, 1]
    s[axis] = 3
    return np.ones(s, bool)


def _contacts(lab: np.ndarray) -> dict[tuple[int, int], int]:
    """Element pairs whose voxels touch (26-neighbourhood) -> number of touching voxel pairs."""
    out: dict[tuple[int, int], int] = {}
    shape = lab.shape
    n1 = int(lab.max()) + 1
    offsets = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) > (0, 0, 0)]
    for off in offsets:  # the 13 "forward" neighbours cover every 26-neighbour pair once
        sa = tuple(slice(max(0, -d), n - max(0, d)) for d, n in zip(off, shape))
        sb = tuple(slice(max(0, d), n - max(0, -d)) for d, n in zip(off, shape))
        a, b = lab[sa], lab[sb]
        m = (a > 0) & (b > 0) & (a != b)
        if not m.any():
            continue
        lo, hi = np.minimum(a[m], b[m]).astype(np.int64), np.maximum(a[m], b[m]).astype(np.int64)
        key, cnt = np.unique(lo * n1 + hi, return_counts=True)
        for kk, c in zip(key.tolist(), cnt.tolist()):
            p = (kk // n1, kk % n1)
            out[p] = out.get(p, 0) + c
    return out


# ------------------------------------------------------------------ cross-section fits
def fit_circle(u: np.ndarray, v: np.ndarray) -> dict:
    """Geometric circle fit (Kasa start, Gauss-Newton, robust trim). r is corrected for range noise."""
    def gn(cu, cv, r, uu, vv):
        for _ in range(12):
            du, dv = uu - cu, vv - cv
            d = np.maximum(np.hypot(du, dv), 1e-9)
            res = d - r
            J = np.c_[-du / d, -dv / d, -np.ones_like(d)]
            step = np.linalg.lstsq(J, -res, rcond=None)[0]
            cu, cv, r = cu + step[0], cv + step[1], r + step[2]
            if np.abs(step).max() < 1e-6:
                break
        return cu, cv, abs(r)

    if len(u) < 6:
        return {"ok": False}
    A = np.c_[2 * u, 2 * v, np.ones_like(u)]
    sol = np.linalg.lstsq(A, u * u + v * v, rcond=None)[0]
    cu, cv = sol[0], sol[1]
    r = math.sqrt(max(sol[2] + cu * cu + cv * cv, 1e-8))
    if len(u) >= 12:  # RANSAC start: a few stray points must not drag the algebraic fit
        rng = np.random.default_rng(len(u))
        tol = 0.015  # fixed band: a radius-scaled band lets big circles grazing a thin pipe win
        best = (np.sum(np.abs(np.hypot(u - cu, v - cv) - r) < tol), cu, cv, r)
        for _ in range(60):
            i, j, k = rng.choice(len(u), 3, replace=False)
            ax_, ay, bx, by, cx_, cy = u[i], v[i], u[j], v[j], u[k], v[k]
            d = 2 * (ax_ * (by - cy) + bx * (cy - ay) + cx_ * (ay - by))
            if abs(d) < 1e-12:
                continue
            ux = ((ax_ ** 2 + ay ** 2) * (by - cy) + (bx ** 2 + by ** 2) * (cy - ay) + (cx_ ** 2 + cy ** 2) * (ay - by)) / d
            uy = ((ax_ ** 2 + ay ** 2) * (cx_ - bx) + (bx ** 2 + by ** 2) * (ax_ - cx_) + (cx_ ** 2 + cy ** 2) * (bx - ax_)) / d
            rr = math.hypot(ax_ - ux, ay - uy)
            if not 0.003 < rr < 0.6:
                continue
            n_in = np.sum(np.abs(np.hypot(u - ux, v - uy) - rr) < tol)
            if n_in > best[0]:
                best = (n_in, ux, uy, rr)
        _, cu, cv, r = best
    inl = np.abs(np.hypot(u - cu, v - cv) - r) < 0.015
    cu, cv, r = gn(cu, cv, r, u[inl], v[inl]) if inl.sum() >= 6 else gn(cu, cv, r, u, v)
    keep = np.ones(len(u), bool)
    for _ in range(3):  # trim strays (a hanger or tray point in the run) and refit
        res_all = np.hypot(u - cu, v - cv) - r
        mad = 1.4826 * np.median(np.abs(res_all[keep] - np.median(res_all[keep]))) + 1e-4
        new = np.abs(res_all) < 3 * mad + 0.002
        if new.sum() < 6 or np.array_equal(new, keep):
            break
        keep = new
        cu, cv, r = gn(cu, cv, r, u[keep], v[keep])
    res = np.hypot(u[keep] - cu, v[keep] - cv) - r
    span = max(float(np.ptp(u)), float(np.ptp(v)), 1e-3)
    if not (np.isfinite(cu) and np.isfinite(cv) and np.isfinite(r)) or r > 2 * span or \
            abs(cu - np.median(u)) > 2 * span or abs(cv - np.median(v)) > 2 * span:
        return {"ok": False}  # diverged (a flat strip, not an arc)
    s = float(1.4826 * np.median(np.abs(res - np.median(res))))  # robust: stray points do not inflate it
    rc = math.sqrt(max(r * r - s * s, (0.5 * r) ** 2))  # E|p - c| ~ sqrt(R^2 + s^2) for range noise s
    ang = np.arctan2(v - cv, u - cu)
    cover = len(np.unique(np.floor((ang + np.pi) / (np.pi / 12)))) / 24  # share of 15-degree sectors hit
    # mean distance over a wide band for the noise correction: the symmetric trim above clips the long
    # outer tail of the (Rice) distance distribution and would bias thin pipes small
    d_all = np.hypot(u - cu, v - cv)
    wide = np.abs(d_all - r) < max(3.5 * s, 0.015)
    r_raw = float(d_all[wide].mean()) if wide.sum() >= 6 else float(r)
    return {"ok": True, "cu": float(cu), "cv": float(cv), "r": float(rc), "r_raw": r_raw,
            "rms": float(np.sqrt(np.mean(res ** 2))), "noise": s, "cover": cover}


def rice_radius(mean_dist: float, sigma: float) -> float:
    """True radius R of a circle whose noisy points (2-D Gaussian, sigma per axis) sit at mean distance
    `mean_dist` from the centre: inverts the Rice mean. Matters when the pipe is not much larger than
    the scanner noise (3/4 in conduit at 8 mm noise reads ~1/3 in too big otherwise)."""
    from scipy.special import i0e, i1e

    if sigma <= 0:
        return mean_dist

    def mean(R):
        t = R * R / (4 * sigma * sigma)
        return sigma * math.sqrt(math.pi / 2) * ((1 + 2 * t) * i0e(t) + 2 * t * i1e(t))

    if mean_dist <= mean(0.0) * 1.0001:
        return 0.5 * mean_dist
    lo, hi = 0.0, mean_dist
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean(mid) < mean_dist else (lo, mid)
    return (lo + hi) / 2


def fit_rect(u: np.ndarray, v: np.ndarray) -> dict:
    """Axis-aligned rectangle in (u horizontal, v up): faces from the extreme clusters; open top allowed."""
    if len(u) < 8:
        return {"ok": False}
    lo_u, hi_u = np.percentile(u, [2, 98])
    lo_v, hi_v = np.percentile(v, [2, 98])
    win = max(0.025, 0.04 * max(hi_u - lo_u, hi_v - lo_v))
    left = float(np.median(u[u <= lo_u + win]))
    right = float(np.median(u[u >= hi_u - win]))
    bottom = float(np.median(v[v <= lo_v + win]))
    sides = (np.abs(u - left) < win) | (np.abs(u - right) < win)
    inner = (u > left + win) & (u < right - win)
    topband = v >= hi_v - win
    floor_pts = max(int((inner & (v <= lo_v + win)).sum()), 1)
    closed = bool((inner & topband).sum() > 0.3 * floor_pts) and right - left > 2.5 * win
    # range noise from the side faces away from the corners (corner points belong to other faces)
    mid = (v > bottom + 0.25 * (hi_v - lo_v)) & (v < hi_v - 0.25 * (hi_v - lo_v))
    sl = u[(np.abs(u - left) < win) & mid]
    noise = float(1.4826 * np.median(np.abs(sl - np.median(sl)))) if len(sl) > 10 else 0.0
    if closed:
        top = float(np.median(v[topband]))
    else:  # open top (unseen from below): the side faces' upper edge
        sv = v[sides] if sides.any() else v
        top = float(np.percentile(sv, 99))
    d = np.minimum(np.minimum(np.abs(u - left), np.abs(u - right)), np.abs(v - bottom))
    if closed:
        d = np.minimum(d, np.abs(v - top))
    return {"ok": True, "left": left, "right": right, "bottom": bottom, "top": top, "closed_top": closed,
            "w": right - left, "h": max(top - bottom, 0.0), "rms": float(np.sqrt(np.mean(d ** 2))), "noise": noise}


def _nominal(od_m: float, table) -> tuple[float, float]:
    od_in = od_m / IN
    nom, od = min(table, key=lambda t: abs(t[1] - od_in))
    return float(nom), float(od)


def size_label(nom: float) -> str:
    whole, frac = int(nom), nom - int(nom)
    f = {0.25: "1/4", 0.5: "1/2", 0.75: "3/4"}.get(round(frac * 4) / 4, "")
    return (f"{whole}-{f}" if whole and f else (f or str(whole))) + '"'


# ------------------------------------------------------------------ main entry
def detect_mep(P: np.ndarray, idx: np.ndarray, fz: float, cz: float, *, yaw: float = 0.0, vs: float = 0.08,
               min_run: float = 0.45, max_cells: float = 6e7) -> tuple[list[dict], list[dict], dict]:
    """Segment MEP from candidate points P[idx]. Returns (elements, systems, info).

    elements: {"_pidx", "class", "confidence", "mep": {...}} with ids M1.. already assigned.
    systems:  {"id", "type", "label", "colour", "elements", ...}.
    """
    idx = np.asarray(idx, np.int64)
    info = {"voxel_size": vs, "candidates": int(len(idx)), "yaw_deg": round(math.degrees(yaw), 2)}
    if len(idx) < 30:
        return [], [], info
    c, s = math.cos(-yaw), math.sin(-yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    Q = P[idx] @ Rz.T
    o = Q.min(0) - 2.5 * vs
    while np.prod(np.ceil((Q.max(0) - o + 2.5 * vs) / vs)) > max_cells:
        vs *= 1.25
        o = Q.min(0) - 2.5 * vs
    info["voxel_size"] = round(vs, 4)
    shape = tuple(int(x) for x in np.ceil((Q.max(0) - o + 2.5 * vs) / vs) + 1)
    ijk = np.floor((Q - o) / vs).astype(np.int64)
    flat = np.ravel_multi_index(tuple(ijk.T), shape)
    occ = np.zeros(shape, bool)
    occ.ravel()[flat] = True

    # longest straight run through each voxel; gaps of up to 2 voxels are bridged along the run's own
    # axis only (sparse thin pipes), never sideways (hanger pairs, parallel pipes stay apart)
    closed = [ndimage.binary_closing(occ, structure=_line(a)) | occ for a in range(3)]
    best = np.zeros(shape, np.int16)
    second = np.zeros(shape, np.int16)
    dom = np.full(shape, 3, np.int8)
    for a in range(3):
        r = _run_lengths(closed[a], a)
        upd = occ & (r > best)
        second = np.where(upd, best, np.maximum(second, np.where(occ, r, 0))).astype(np.int16)
        best[upd], dom[upd] = r[upd], a
        del r
    # linear, not planar: a square plate (diffuser face, duct end cap) or a tee is a blob, not a run
    dom[(best * vs < min_run) | (best < 1.5 * second)] = 3
    del best, second
    lab = np.zeros(shape, np.int32)
    axis_of = [0]  # element 0 = background
    full = np.ones((3, 3, 3), bool)
    del closed
    for a in (0, 1, 2, 3):
        m = occ & (dom == a)
        if a < 3:  # bridge gaps between this axis' own voxels only (not across a hollow drop or duct)
            m |= ndimage.binary_closing(m, structure=_line(a)) & ~occ & (lab == 0)
        L, n = ndimage.label(m, structure=full)
        if n:
            lab[m] = L[m] + len(axis_of) - 1
            axis_of += [a if a < 3 else -1] * n
    del dom
    pe = lab.ravel()[flat]  # element of every candidate point
    E = len(axis_of)
    contacts = _contacts(lab)
    roots = np.arange(E)

    def geom(sel: np.ndarray, a: int) -> dict:
        X = Q[sel]
        g: dict[str, Any] = {"axis": a, "n": int(len(X)), "min": X.min(0), "max": X.max(0), "c": X.mean(0)}
        if a >= 0:
            along = X[:, a]
            u, v = (X[:, [1, 2]].T if a == 0 else X[:, [0, 2]].T if a == 1 else X[:, [0, 1]].T)
            lo, hi = np.percentile(along, [0.3, 99.7])
            g.update(lo=float(lo), hi=float(hi), length=float(hi - lo), u=u, v=v, along=along,
                     ub=np.percentile(u, [1, 99]), vb=np.percentile(v, [1, 99]))
            g["circ"] = fit_circle(u, v)
            g["rect"] = fit_rect(u, v)
            ext = max(float(np.ptp(np.percentile(u, [2, 98]))), float(np.ptp(np.percentile(v, [2, 98]))))
            g["ext"] = ext
            ci, re = g["circ"], g["rect"]
            if not re.get("ok"):  # too few points: bounding extents stand in for faces
                (l, r_), (b_, t_) = np.percentile(u, [0, 100]), np.percentile(v, [0, 100])
                re = g["rect"] = {"ok": False, "left": float(l), "right": float(r_), "bottom": float(b_), "top": float(t_),
                                  "closed_top": True, "w": float(r_ - l), "h": float(t_ - b_), "rms": 1.0, "noise": 0.0}
            if not ci.get("ok"):
                g["shape"] = "rect"
            elif ext < 0.14:
                g["shape"] = "rect" if re.get("ok") and re["rms"] < 0.5 * ci["rms"] and ci["cover"] < 0.4 else "round"
            else:
                g["shape"] = "round" if (re.get("ok") is False or ci["rms"] < 0.6 * re["rms"]) and ci["cover"] > 0.45 else "rect"
            if g["shape"] == "round":
                g["cu"], g["cv"], g["size"] = ci["cu"], ci["cv"], 2 * ci["r"]
            else:
                g["cu"], g["cv"] = (re["left"] + re["right"]) / 2, (re["bottom"] + re["top"]) / 2
                g["size"] = max(re["w"], re["h"])
        return g

    # ---- elements: one per root; runs keep their axis
    members: dict[int, np.ndarray] = {}
    order = np.argsort(pe, kind="stable")
    bounds = np.searchsorted(pe[order], np.arange(E + 1))
    for e in range(1, E):
        if roots[e] == e and bounds[e + 1] > bounds[e]:
            members[e] = order[bounds[e]:bounds[e + 1]]
    G = {e: geom(m, axis_of[e]) for e, m in members.items()}

    # ---- merge collinear same-size runs (a tee or fitting splits a main into pieces)
    rparent = {e: e for e in G}

    def rfind(x):
        while rparent[x] != x:
            rparent[x] = rparent[rparent[x]]
            x = rparent[x]
        return x

    # pieces inside a bigger run's envelope (end caps, a fixture's end faces, closing slivers) belong to it
    mg = 1.5 * vs
    cross_axes = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
    raw_nb: dict[int, set[int]] = {}
    for (a, b) in contacts:
        raw_nb.setdefault(a, set()).add(b)
        raw_nb.setdefault(b, set()).add(a)

    def inside(B: dict, A: dict) -> bool:
        a = A["axis"]
        if a < 0:  # blob host: its box
            return bool(np.all(B["min"] >= A["min"] - mg) and np.all(B["max"] <= A["max"] + mg))
        cu, cv = cross_axes[a]
        return (B["min"][a] >= A["lo"] - mg and B["max"][a] <= A["hi"] + mg
                and B["min"][cu] >= A["ub"][0] - mg and B["max"][cu] <= A["ub"][1] + mg
                and B["min"][cv] >= A["vb"][0] - mg and B["max"][cv] <= A["vb"][1] + mg)

    for b in sorted(G, key=lambda e: G[e]["n"]):
        hosts = [a for a in raw_nb.get(b, ()) if a in G and G[a]["n"] > G[b]["n"] and inside(G[b], G[a])
                 and (G[a]["axis"] >= 0 or (G[b]["axis"] < 0 or G[b]["length"] < 1.0))]
        if hosts:
            rparent[rfind(b)] = rfind(max(hosts, key=lambda a: G[a]["n"]))
    # thin vertical pieces stacked on one line are one rod (sparse hanger returns)
    thin = [e for e, g in G.items() if max(g["max"][0] - g["min"][0], g["max"][1] - g["min"][1]) <= 0.1
            and rfind(e) == e]
    thin.sort(key=lambda e: G[e]["min"][2])
    for i, a in enumerate(thin):
        for b in thin[i + 1:]:
            ga, gb = G[a], G[b]
            if math.hypot(ga["c"][0] - gb["c"][0], ga["c"][1] - gb["c"][1]) <= 0.06 and gb["min"][2] - ga["max"][2] <= 0.3:
                rparent[rfind(b)] = rfind(a)

    runs_e = [e for e, g in G.items() if g["axis"] >= 0 and g["n"] >= 8 and rfind(e) == e]
    for i, a in enumerate(runs_e):
        ga = G[a]
        for b in runs_e[i + 1:]:
            gb = G[b]
            if ga["axis"] != gb["axis"] or ga["shape"] != gb["shape"]:
                continue
            sz = max(ga["size"], gb["size"])
            if abs(ga["size"] - gb["size"]) > max(0.03, 0.25 * sz):
                continue
            if math.hypot(ga["cu"] - gb["cu"], ga["cv"] - gb["cv"]) > max(0.05, 0.3 * sz):
                continue
            gap = max(ga["lo"], gb["lo"]) - min(ga["hi"], gb["hi"])
            if gap > max(0.8, 2 * sz):  # same size on the same centreline: a fitting or an unscanned stretch
                continue
            rparent[rfind(a)] = rfind(b)
    groups: dict[int, list[int]] = {}
    for e in G:
        groups.setdefault(rfind(e), []).append(e)
    elems: dict[int, dict] = {}
    remap = {}
    for root, es in groups.items():
        sel = np.concatenate([members[e] for e in es])
        g = geom(sel, G[root]["axis"]) if len(es) > 1 else G[root]
        g["sel"] = sel
        elems[root] = g
        for e in es:
            remap[e] = root
    enb: dict[int, dict[int, int]] = {e: {} for e in elems}
    for (a, b), cnt in contacts.items():
        ra, rb = remap.get(int(roots[a])), remap.get(int(roots[b]))
        if ra is None or rb is None or ra == rb:
            continue
        enb[ra][rb] = enb[ra].get(rb, 0) + cnt
        enb[rb][ra] = enb[rb].get(ra, 0) + cnt

    # ---- range noise of this scan, from well-sampled large pipes and duct faces; then true pipe radii
    nz = [g["circ"]["noise"] for g in elems.values() if g["axis"] >= 0 and g["n"] >= 150 and g.get("shape") == "round"
          and g["size"] >= 0.08 and g["circ"].get("ok")]
    nz += [g["rect"]["noise"] for g in elems.values() if g["axis"] >= 0 and g["n"] >= 150 and g.get("shape") == "rect"
           and g["rect"].get("ok") and g["rect"]["noise"] > 0]
    sigma = float(np.median(nz)) if nz else None
    info["range_noise_m"] = round(sigma, 4) if sigma else None
    if sigma:
        for g in elems.values():
            if g["axis"] >= 0 and g.get("shape") == "round" and g["circ"].get("ok"):
                g["size"] = 2 * rice_radius(g["circ"]["r_raw"], sigma)

    # ---- a blob touching a horizontal pipe gives back the points inside the pipe's tube (a head that
    # swallowed a stretch of its branch keeps only the drop and the head)
    for e in [e for e, g in elems.items() if g["axis"] < 0]:
        g = elems[e]
        for k in list(enb[e]):
            h = elems.get(k)
            if h is None or h["axis"] not in (0, 1) or h.get("shape") != "round" or h["size"] > 0.15:
                continue
            X = Q[g["sel"]]
            a = h["axis"]
            uu, vv = (X[:, 1], X[:, 2]) if a == 0 else (X[:, 0], X[:, 2])
            tube = (np.hypot(uu - h["cu"], vv - h["cv"]) <= h["size"] / 2 + 0.03) & (X[:, a] >= h["lo"] - 0.1) & (X[:, a] <= h["hi"] + 0.1)
            if not tube.any():
                continue
            h["sel"] = np.concatenate([h["sel"], g["sel"][tube]])
            g["sel"] = g["sel"][~tube]
            if len(g["sel"]) == 0:
                break
        if len(g["sel"]) == 0:  # fully absorbed: whatever it touched now touches the pipe that took it
            nbs = enb.pop(e)
            heirs = [k for k in nbs if k in elems and elems[k]["axis"] in (0, 1) and elems[k].get("shape") == "round"]
            for k in nbs:
                enb[k].pop(e, None)
            for h in heirs:
                for k, c in nbs.items():
                    if k != h:
                        enb[h][k] = enb[h].get(k, 0) + c
                        enb[k][h] = enb[k].get(h, 0) + c
            del elems[e]
        elif len(g["sel"]) != g["n"]:
            X = Q[g["sel"]]
            g.update(n=int(len(X)), min=X.min(0), max=X.max(0), c=X.mean(0))

    # ---- classify elements
    zc = cz - 0.0
    for e, g in elems.items():
        X = Q[g["sel"]]
        dims = np.percentile(X, 98, axis=0) - np.percentile(X, 2, axis=0) if len(X) >= 20 else g["max"] - g["min"]
        g["dims"] = dims  # robust extents: a few points of a neighbour do not stretch a blob
        g["cls"], g["conf"] = "mep", 0.3
        top_near_roof = g["max"][2] > zc - 0.35
        if g["axis"] == 2 and top_near_roof and max(np.ptp(np.percentile(g["u"], [5, 95])), np.ptp(np.percentile(g["v"], [5, 95]))) <= 0.1:
            g["cls"], g["conf"] = "hanger", 0.6
        elif g["axis"] < 0 and max(dims[0], dims[1]) <= 0.1 and dims[2] >= 0.25 and top_near_roof:
            g["cls"], g["conf"] = "hanger", 0.5
    # a rod landing on a small pipe puts points on its crown that read as a bigger pipe: refit without them
    for e, g in elems.items():
        if g["axis"] not in (0, 1) or g.get("shape") != "round" or g["size"] > 0.2:
            continue
        rods = [elems[k]["c"][g["axis"]] for k in enb[e] if elems[k]["cls"] == "hanger"]
        if not rods:
            continue
        drop = np.zeros(len(g["u"]), bool)
        for t in rods:
            drop |= (np.abs(g["along"] - t) < 0.05) & (g["v"] > g["cv"])
        if drop.any() and (~drop).sum() >= 12:
            f = fit_circle(g["u"][~drop], g["v"][~drop])
            if f.get("ok"):
                g["circ"], g["cu"], g["cv"] = f, f["cu"], f["cv"]
                g["size"] = 2 * (rice_radius(f["r_raw"], sigma) if sigma else f["r"])
    for e, g in elems.items():
        if g["cls"] == "hanger":
            continue
        dims = g["dims"]
        nb = [k for k in enb[e] if elems[k]["cls"] != "hanger"]
        if g["axis"] >= 0:
            if g["shape"] == "round":
                g["cls"], g["conf"] = ("pipe", 0.75) if g["size"] <= 0.2 else ("duct", 0.6)
            else:
                re = g["rect"]
                w, h = (re["w"], re["h"]) if g["axis"] < 2 else (max(re["w"], re["h"]), min(re["w"], re["h"]))
                if g["axis"] < 2 and g["length"] >= 1.5 and 0.1 <= w and h <= 0.17 and w >= 2 * h:
                    g["cls"], g["conf"] = "cable_tray", 0.6
                elif g["length"] < 1.0 and w >= 0.3 and h <= 0.2 and any(elems[k]["axis"] == 2 and elems[k]["c"][2] > g["c"][2] for k in nb):
                    g["cls"], g["conf"] = "diffuser", 0.6
                elif not nb and 0.4 <= g["length"] <= 2.6 and h <= 0.2 and 0.08 <= w <= 0.7:
                    g["cls"], g["conf"] = "light", 0.6
                elif g["size"] >= 0.12:
                    g["cls"], g["conf"] = "duct", 0.7
                else:  # too small for a duct: a pipe, sized by its circle even if a box fitted a bit better
                    g["cls"], g["conf"] = "pipe", 0.4
                    if g["circ"].get("ok"):
                        g["shape"], g["cu"], g["cv"] = "round", g["circ"]["cu"], g["circ"]["cv"]
                        g["size"] = 2 * (rice_radius(g["circ"]["r_raw"], sigma) if sigma else g["circ"]["r"])
        else:
            big = max(dims)
            above = [k for k in nb if elems[k]["axis"] in (0, 1) and elems[k]["c"][2] > g["c"][2]
                     and elems[k].get("shape") == "round" and elems[k]["size"] <= 0.075]
            if not above and big <= 0.35:  # drop not scanned: a small pipe just above the blob
                for k, h in elems.items():
                    if h["axis"] in (0, 1) and h.get("shape") == "round" and h["size"] <= 0.075 and \
                            h["lo"] - 0.1 <= g["c"][h["axis"]] <= h["hi"] + 0.1 and \
                            abs(g["c"][1 - h["axis"]] - h["cu"]) < 0.12 and 0 < h["cv"] - g["max"][2] < 0.35:
                        above = [k]
                        enb[e][k] = enb[k][e] = 1
                        nb.append(k)
                        break
            vert_above = [k for k in nb if elems[k]["axis"] == 2 and elems[k]["c"][2] > g["c"][2]]
            if big <= 0.35 and above:
                g["cls"], g["conf"] = "sprinkler", 0.7
            elif min(dims[0], dims[1]) >= 0.3 and dims[2] <= 0.45 and vert_above:  # may hold the neck of its drop
                g["cls"], g["conf"] = "diffuser", 0.6
            elif not nb and 0.3 <= max(dims[0], dims[1]) <= 2.6 and dims[2] <= 0.2:
                g["cls"], g["conf"] = "light", 0.5
            elif len(nb) >= 2:
                g["cls"], g["conf"] = "fitting", 0.5
            elif nb and g["n"] < 40:
                g["cls"], g["conf"] = "fitting", 0.4

    # ---- a run whose end stops short of another element connects to it: within 30 cm of its end, or
    # within 60 cm straight ahead along the run (scans leave gaps at joints, and a run's last stretch
    # next to a main is often sparse)
    boxes = {k: (h["min"], h["max"]) for k, h in elems.items() if h["cls"] != "hanger" and h["n"] >= 8}
    for e, g in elems.items():
        if g["axis"] < 0 or g["cls"] in ("hanger", "light") or g["n"] < 8:
            continue
        a = g["axis"]
        ca, cb = cross_axes[a]
        for t, sgn in ((min(g["lo"], g["min"][a]), -1.0), (max(g["hi"], g["max"][a]), 1.0)):
            p = np.zeros(3)
            p[a], p[ca], p[cb] = t, g["cu"], g["cv"]
            ray = np.repeat(p[None], 13, 0)
            ray[:, a] += sgn * np.linspace(0, 0.6, 13)
            for k, (mn, mx) in boxes.items():
                if k == e or k in enb[e]:
                    continue
                near = float(np.linalg.norm(np.maximum(0, np.maximum(mn - p, p - mx)))) < 0.3
                ahead = bool(np.any(np.all((ray >= mn - 0.05) & (ray <= mx + 0.05), axis=1)))
                if near or ahead:
                    enb[e][k] = enb[k][e] = 1

    # ---- systems: connected elements (hangers excluded), typed by what they contain
    keyset = [e for e, g in elems.items() if g["cls"] != "hanger" and g["n"] >= 8]
    seen: set[int] = set()
    comps: list[list[int]] = []
    for e in keyset:
        if e in seen:
            continue
        stack, comp = [e], []
        seen.add(e)
        while stack:
            x = stack.pop()
            comp.append(x)
            for k in enb[x]:
                if k not in seen and elems[k]["cls"] != "hanger" and elems[k]["n"] >= 8:
                    seen.add(k)
                    stack.append(k)
        comps.append(comp)
    sys_list: list[dict] = []
    lights: list[int] = []
    for comp in comps:
        cls = [elems[e]["cls"] for e in comp]
        if cls == ["light"]:
            lights.append(comp[0])
            continue
        has = set(cls)
        if "sprinkler" in has:
            typ, conf = "fire_protection", 0.8
        elif "duct" in has and any(elems[e]["cls"] == "duct" and elems[e].get("shape") == "rect" for e in comp):
            feeds = "diffuser" in has or any(elems[e]["cls"] == "duct" and elems[e]["axis"] == 2 and elems[e].get("shape") == "round"
                                              for e in comp)
            typ, conf = ("hvac_supply", 0.6) if feeds else ("hvac_return", 0.5)
        elif "cable_tray" in has:
            typ, conf = "electrical", 0.6
        elif "pipe" in has:
            sizes = [elems[e]["size"] for e in comp if elems[e]["cls"] == "pipe"]
            typ, conf = ("electrical", 0.45) if max(sizes) <= 1.25 * IN else ("plumbing", 0.4)
        elif "duct" in has:
            typ, conf = "hvac_supply", 0.4
        else:
            typ, conf = "unknown", 0.3
        sys_list.append({"type": typ, "confidence": conf, "members": comp})
    # lighting: isolated fixtures in rows (same axis line, same height)
    lights.sort(key=lambda e: (round(elems[e]["c"][1], 1), elems[e]["c"][0]))
    rows: list[list[int]] = []
    for e in lights:
        g = elems[e]
        ax = int(np.argmax(g["dims"][:2]))
        for row in rows:
            h = elems[row[0]]
            if int(np.argmax(h["dims"][:2])) == ax and abs(h["c"][1 - ax] - g["c"][1 - ax]) < 0.5 and abs(h["c"][2] - g["c"][2]) < 0.3:
                row.append(e)
                break
        else:
            rows.append([e])
    for row in rows:
        sys_list.append({"type": "lighting", "confidence": 0.6 if len(row) >= 3 else 0.4, "members": row})
    # re-label members by system context
    for sy in sys_list:
        for e in sy["members"]:
            g = elems[e]
            if sy["type"] in ("hvac_supply", "hvac_return") and g["cls"] == "pipe" and g["size"] > 0.1:
                g["cls"], g["conf"] = "duct", 0.6
            if sy["type"] == "electrical" and g["cls"] == "pipe" and g["size"] <= 1.6 * IN:
                g["cls"], g["conf"] = "conduit", 0.6
    # hangers -> what they hold up
    sys_of = {e: k for k, sy in enumerate(sys_list) for e in sy["members"]}
    for e, g in elems.items():
        if g["cls"] != "hanger":
            continue
        cand = [k for k in enb[e] if k in sys_of]
        if not cand:  # nearest element just below the rod
            best_d, best_k = 0.3, None
            for k in sys_of:
                h = elems[k]
                if h["max"][2] <= g["min"][2] + 0.15:
                    dxy = max(0.0, h["min"][0] - g["c"][0], g["c"][0] - h["max"][0]) + max(0.0, h["min"][1] - g["c"][1], g["c"][1] - h["max"][1])
                    dz = g["min"][2] - h["max"][2]
                    if dxy + max(dz, 0.0) < best_d:
                        best_d, best_k = dxy + max(dz, 0.0), k
            cand = [best_k] if best_k is not None else []
        g["holds"] = cand
        if cand:
            sys_list[sys_of[max(cand, key=lambda k: elems[k]["n"])]]["members"].append(e)

    # ---- ids, records
    for sy in sys_list:
        cs = np.array([elems[e]["c"] for e in sy["members"]])
        sy["_key"] = (list(SYSTEM_TYPES).index(sy["type"]), round(float(cs[:, 1].mean())), float(cs[:, 0].mean()))
    sys_list.sort(key=lambda sy: sy["_key"])
    counters: dict[str, int] = {}
    for sy in sys_list:
        pre = SYSTEM_TYPES[sy["type"]][0]
        counters[pre] = counters.get(pre, 0) + 1
        sy["id"] = f"{pre}{counters[pre]}"
    eid: dict[int, str] = {}
    ordered: list[tuple[int, str | None]] = []
    for sy in sys_list:
        for e in sorted(sy["members"], key=lambda e: (_ORDER.get(elems[e]["cls"], 99), round(float(elems[e]["c"][1]), 1), float(elems[e]["c"][0]))):
            ordered.append((e, sy["id"]))
    in_sys = {e for e, _ in ordered}
    for e in sorted(elems, key=lambda e: (float(elems[e]["c"][1]), float(elems[e]["c"][0]))):
        if e not in in_sys and elems[e]["n"] >= 8:
            ordered.append((e, None))
    for k, (e, _) in enumerate(ordered, start=1):
        eid[e] = f"M{k}"

    back = Rz.T  # rotated -> scene frame
    sys_by_id = {sy["id"]: sy for sy in sys_list}
    out: list[dict] = []
    for e, sid in ordered:
        g = elems[e]
        sy = sys_by_id.get(sid)
        rec: dict[str, Any] = {"kind": g["cls"], "system": sid, "system_type": sy["type"] if sy else None}
        if g["axis"] >= 0 and g["cls"] in RUN_CLASSES + ("light",):
            a = g["axis"]
            p0, p1 = np.zeros(3), np.zeros(3)
            for p, t in ((p0, g["lo"]), (p1, g["hi"])):
                p[a] = t
                if a == 0:
                    p[1], p[2] = g["cu"], g["cv"]
                elif a == 1:
                    p[0], p[2] = g["cu"], g["cv"]
                else:
                    p[0], p[1] = g["cu"], g["cv"]
            rec["axis"] = "xyz"[a]
            rec["start"] = [round(float(x), 3) for x in back @ p0]
            rec["end"] = [round(float(x), 3) for x in back @ p1]
            rec["length_m"] = round(g["length"], 2)
            rec["shape"] = g["shape"]
            if g["shape"] == "round":
                d = g["size"]
                rec["diameter_m"] = round(d, 4)
                if g["cls"] == "conduit":
                    nom, od = _nominal(d, EMT)
                    rec.update(nominal_in=nom, nominal=size_label(nom) + " EMT", od_in=od)
                elif g["cls"] == "pipe":
                    nom, od = _nominal(d, NPS)
                    rec.update(nominal_in=nom, nominal=size_label(nom), od_in=od)
                else:
                    rec.update(nominal_in=float(round(d / IN)), nominal=f'{round(d / IN)}" round')
                rec["size"] = rec["nominal"]
                r = d / 2
                if a < 2:
                    rec["bottom_elev_m"] = round(g["cv"] - r - fz, 3)
                    rec["top_elev_m"] = round(g["cv"] + r - fz, 3)
            else:
                re = g["rect"]
                w, h = re["w"], re["h"]
                if a == 2:
                    w, h = max(w, h), min(w, h)
                rec["width_m"], rec["height_m"] = round(w, 3), round(h, 3)
                if g["cls"] == "cable_tray":
                    wn = min(TRAY_W, key=lambda t: abs(t - w / IN))
                    rec["size"] = f'{wn} x {max(2, round(h / IN))} in'
                    rec["width_in"], rec["height_in"] = wn, max(2, round(h / IN))
                else:
                    rec["size"] = f'{round(w / IN)} x {round(h / IN)} in'
                    rec["width_in"], rec["height_in"] = round(w / IN), round(h / IN)
                if a < 2:
                    rec["bottom_elev_m"] = round(re["bottom"] - fz, 3)
                    rec["top_elev_m"] = round(re["top"] - fz, 3)
                rec["open_top"] = not re["closed_top"]
            if a < 2 and g["length"] > 1.0:  # slope of the bottom line
                nb_ = max(2, min(8, int(g["length"] / 0.5)))
                edges = np.linspace(g["lo"], g["hi"], nb_ + 1)
                xs, ys = [], []
                low = g["v"] < (g["cv"] if g["shape"] == "round" else g["rect"]["bottom"] + 0.05)
                for k in range(nb_):
                    m = low & (g["along"] >= edges[k]) & (g["along"] < edges[k + 1])
                    if m.sum() >= 3:
                        xs.append((edges[k] + edges[k + 1]) / 2)
                        ys.append(float(np.median(g["v"][m])))
                if len(xs) >= 2:
                    rec["slope"] = round(float(np.polyfit(xs, ys, 1)[0]), 4)
            rec["fit_rms_m"] = round(float((g["circ"] if g["shape"] == "round" else g["rect"]).get("rms", 0.0)), 4)
        else:
            zs = Q[g["sel"], 2]
            p2, p98 = np.percentile(zs, [2, 98])  # lowest / highest surface: median of the extreme cluster
            z_lo, z_hi = float(np.median(zs[zs <= p2 + 0.025])), float(np.median(zs[zs >= p98 - 0.025]))
            if g["cls"] == "sprinkler":
                rec["deflector_elev_m"] = round(z_lo - fz, 3)
            rec["bottom_elev_m"] = round(z_lo - fz, 3)
            rec["top_elev_m"] = round(z_hi - fz, 3)
        rec["connects_to"] = sorted((eid[k] for k in enb[e] if k in eid and elems[k]["cls"] != "hanger"), key=lambda s: int(s[1:]))
        if g["cls"] == "hanger":
            rec["holds"] = [eid[k] for k in g.get("holds", []) if k in eid]
        else:
            rec["supported_by"] = sorted((eid[k] for k in enb[e] if k in eid and elems[k]["cls"] == "hanger"
                                          and e in elems[k].get("holds", [])), key=lambda s: int(s[1:]))
        out.append({"id": eid[e], "class": g["cls"], "confidence": round(g["conf"], 2), "_pidx": idx[g["sel"]],
                    "_axis": g["axis"], "mep": rec})
    # hangers found by proximity also list what they hold
    by_id = {r["id"]: r for r in out}
    for r in out:
        if r["class"] == "hanger":
            for h in r["mep"].get("holds", []):
                if r["id"] not in by_id[h]["mep"].setdefault("supported_by", []):
                    by_id[h]["mep"]["supported_by"].append(r["id"])

    systems = []
    for sy in sys_list:
        pre, label, colour = SYSTEM_TYPES[sy["type"]]
        mem = [eid[e] for e, sid in ordered if sid == sy["id"]]
        recs = [by_id[m] for m in mem]
        counts: dict[str, int] = {}
        for r in recs:
            counts[r["class"]] = counts.get(r["class"], 0) + 1
        by_size: dict[str, float] = {}
        for r in recs:
            if r["class"] in RUN_CLASSES and "length_m" in r["mep"]:
                k = f'{r["class"].replace("_", " ")} {r["mep"]["size"]}'
                by_size[k] = by_size.get(k, 0.0) + r["mep"]["length_m"]
        lows = [r["mep"]["bottom_elev_m"] for r in recs if r["class"] != "hanger" and "bottom_elev_m" in r["mep"]]
        systems.append({"id": sy["id"], "type": sy["type"], "label": label, "colour": colour,
                        "confidence": sy["confidence"], "elements": mem, "counts": counts,
                        "length_m": round(sum(by_size.values()), 2),
                        "lengths_by_size": [{"size": k, "length_m": round(v, 2)} for k, v in sorted(by_size.items(), key=lambda kv: -kv[1])],
                        "lowest_elev_m": round(min(lows), 3) if lows else None})
    info["elements"] = len(out)
    return out, systems, info


# ------------------------------------------------------------------ validation (synthetic ground truth)
def validate_mep(scene: dict, gt: dict) -> dict:
    """Compare detected MEP with synthetic ground truth (metric scene, Z-up frame = synth frame).

    Runs match when they share the axis, their centrelines are within max(8 cm, half the size) and they
    overlap along the axis; recall = matched truth length / truth length, precision = matched detected
    length / detected length, per system type. Size error compares each truth run with the detected
    run that overlaps it most: pipe / conduit OD in inches, duct / tray width and height in inches.
    """
    fz = scene["envelope"]["floor_z"]
    objs = [o for o in scene["objects"] if "mep" in o]
    sys_type = {s["id"]: s["type"] for s in gt["systems"]}
    det_runs = [o for o in objs if o["class"] in RUN_CLASSES and "axis" in o["mep"]]

    def cross(p, ax):
        return [p[k] for k in range(3) if k != ax]

    rows: dict[str, dict] = {}
    for t in dict.fromkeys(sys_type.values()):
        rows[t] = {"type": t, "label": SYSTEM_TYPES[t][1], "truth_m": 0.0, "matched_truth_m": 0.0, "det_m": 0.0,
                   "matched_det_m": 0.0, "size_err_in": [], "systems_truth": 0, "systems_found": 0}
    for s in gt["systems"]:
        rows[s["type"]]["systems_truth"] += 1
    for s in scene.get("systems", []):
        if s["type"] in rows:
            rows[s["type"]]["systems_found"] += 1
    det_used = {o["id"]: 0.0 for o in det_runs}
    for g in gt["runs"]:
        ax = "xyz".index(g["axis"])
        a, b = np.array(g["a"]), np.array(g["b"])
        lo, hi = sorted((a[ax], b[ax]))
        size_m = (g["size_in"] if not isinstance(g["size_in"], list) else max(g["size_in"])) * IN
        row = rows[sys_type[g["system"]]]
        row["truth_m"] += hi - lo
        best, best_ov, cov = None, 0.0, []
        for o in det_runs:
            m = o["mep"]
            if "xyz".index(m["axis"]) != ax:
                continue
            ds, de = np.array(m["start"]), np.array(m["end"])
            if math.dist(cross(ds, ax), cross(a, ax)) > max(0.08, 0.5 * size_m):
                continue
            d0, d1 = sorted((ds[ax], de[ax]))
            ov = min(hi, d1) - max(lo, d0)
            if ov <= 0:
                continue
            cov.append((max(lo, d0), min(hi, d1)))
            det_used[o["id"]] += ov
            if ov > best_ov:
                best, best_ov = o, ov
        cov.sort()
        tot, cur = 0.0, None
        for s0, s1 in cov:
            if cur is None or s0 > cur[1]:
                if cur:
                    tot += cur[1] - cur[0]
                cur = [s0, s1]
            else:
                cur[1] = max(cur[1], s1)
        if cur:
            tot += cur[1] - cur[0]
        row["matched_truth_m"] += tot
        if best is not None:
            m = best["mep"]
            if g["shape"] == "round" and "diameter_m" in m:
                row["size_err_in"].append(abs(m["diameter_m"] / IN - g["size_in"]))
            elif g["shape"] == "rect" and "width_m" in m:
                row["size_err_in"].append(max(abs(m["width_m"] / IN - g["size_in"][0]), abs(m["height_m"] / IN - g["size_in"][1])))
    for o in det_runs:
        t = o["mep"].get("system_type")
        if t in rows:
            rows[t]["det_m"] += o["mep"]["length_m"]
            rows[t]["matched_det_m"] += min(det_used[o["id"]], o["mep"]["length_m"])
    out_rows = []
    for r in rows.values():
        out_rows.append({"type": r["type"], "label": r["label"], "systems": [r["systems_found"], r["systems_truth"]],
                         "recall": round(r["matched_truth_m"] / r["truth_m"], 3) if r["truth_m"] else None,
                         "precision": round(r["matched_det_m"] / r["det_m"], 3) if r["det_m"] else None,
                         "size_err_in_max": round(max(r["size_err_in"]), 2) if r["size_err_in"] else None,
                         "runs_sized": len(r["size_err_in"])})
    # terminals: matched within 0.3 m horizontally
    terms = []
    for kind in ("sprinkler", "diffuser", "light"):
        truth = [t for t in gt["terminals"] if t["kind"] == kind]
        det = [o for o in objs if o["class"] == kind]
        hit = 0
        used: set[str] = set()
        for t in truth:
            for o in det:
                if o["id"] not in used and math.hypot(o["centroid"][0] - t["at"][0], o["centroid"][1] - t["at"][1]) < 0.3:
                    used.add(o["id"])
                    hit += 1
                    break
        terms.append({"kind": kind, "found": len(det), "truth": len(truth), "matched": hit})
    heads = [o for o in objs if o["class"] == "sprinkler"]
    defl = [abs(o["mep"]["deflector_elev_m"] - (t["at"][2] - fz)) for o in heads for t in gt["terminals"]
            if t["kind"] == "sprinkler" and math.hypot(o["centroid"][0] - t["at"][0], o["centroid"][1] - t["at"][1]) < 0.3]
    return {"note": "Ground truth exists only because this scan is synthetic.", "systems": out_rows, "terminals": terms,
            "hangers": [sum(o["class"] == "hanger" for o in objs), gt.get("hangers", 0)],
            "deflector_err_in_max": round(max(defl) / IN, 2) if defl else None,
            "tolerances": {"pipe_od_in": 0.5, "duct_in": 2.0}}
