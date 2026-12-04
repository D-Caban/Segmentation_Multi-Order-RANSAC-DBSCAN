"""Synthetic warehouse point cloud (TLS-like) with per-point ground truth.

For tests and demos only: exact ground truth lets us check counts and rack
occupancy. Real scans need a labelled benchmark. Units: metres, origin at a
building corner, Z up (pass y_up=True for a COLMAP/splat-style Y-up copy).
"""
import numpy as np

SEM = {"floor": 1, "wall": 2, "ceiling": 3, "column": 4, "rack": 5,
       "load": 6, "forklift": 7, "pallet": 8, "pipe": 9, "duct": 10, "cable_tray": 11,
       "conduit": 12, "light": 13, "sprinkler": 14, "diffuser": 15, "hanger": 16}
IN = 0.0254  # metres per inch
MEP_DENSITY = 600.0  # points per m² of visible MEP surface at density 1 (pipes need enough points per metre to fit)


_DENSITY = [1.0]  # sampling multiplier (tests use 1; renders use a denser, more scanner-like cloud)


def _box(rng, mn, mx, dens, skip_bottom=True):
    mn, mx = np.asarray(mn, float), np.asarray(mx, float)
    d, out = mx - mn, []
    for ax in range(3):
        a, b = [i for i in range(3) if i != ax]
        n = max(int(d[a] * d[b] * dens * _DENSITY[0]), 6)
        for side in (0, 1):
            if ax == 2 and side == 0 and skip_bottom and mn[2] < 0.05:
                continue
            p = np.empty((n, 3))
            p[:, a] = rng.uniform(mn[a], mx[a], n)
            p[:, b] = rng.uniform(mn[b], mx[b], n)
            p[:, ax] = mx[ax] if side else mn[ax]
            out.append(p)
    return np.vstack(out)


def _frame(t):
    """Unit axis t -> (e1, e2) spanning the cross-section; e2 points up for horizontal runs."""
    t = np.asarray(t, float) / np.linalg.norm(t)
    if abs(t[2]) > 0.9:
        e1 = np.array([1.0, 0, 0]) - t[0] * t
        e1 /= np.linalg.norm(e1)
        return e1, np.cross(t, e1)
    e2 = np.array([0, 0, 1.0]) - t[2] * t
    e2 /= np.linalg.norm(e2)
    return np.cross(e2, t), e2


def _cyl(rng, a, b, r, dens, below=True):
    """Cylinder surface from a to b (centreline), radius r. Horizontal runs are seen from below only:
    the upper ~140 degrees, whose normals face the roof, get no points (as from a floor-standing scanner)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    t = (b - a) / L
    e1, e2 = _frame(t)
    vertical = abs(t[2]) > 0.9
    lo, hi = (np.pi - np.arcsin(0.35), 2 * np.pi + np.arcsin(0.35)) if below and not vertical else (0.0, 2 * np.pi)
    n = max(int(r * (hi - lo) * L * dens), 6)
    s, th = rng.uniform(0, L, n), rng.uniform(lo, hi, n)
    return a + np.outer(s, t) + r * (np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2))


def _rect_tube(rng, a, b, w, h, dens, top=False, caps=(False, False)):
    """Rectangular duct / tray from a to b (centre of the section). Horizontal: w across, h vertical; the top
    is unseen unless top=True. Vertical: w along y, h along x, four sides. caps: closed end faces at a / b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    t = (b - a) / L
    e1, e2 = _frame(t)
    vertical = abs(t[2]) > 0.9
    if vertical:
        e1, e2 = np.array([0, 1.0, 0]), np.array([1.0, 0, 0])
    faces = [(None, -h / 2, w), (-w / 2, None, h), (w / 2, None, h)]
    if top or vertical:
        faces.append((None, h / 2, w))
    out = []
    for fu, fv, span in faces:
        n = max(int(span * L * dens), 6)
        s = rng.uniform(0, L, n)
        u = rng.uniform(-w / 2, w / 2, n) if fu is None else np.full(n, fu)
        v = rng.uniform(-h / 2, h / 2, n) if fv is None else np.full(n, fv)
        out.append(a + np.outer(s, t) + np.outer(u, e1) + np.outer(v, e2))
    for end, closed in zip((a, b), caps):
        if closed:
            n = max(int(w * h * dens), 6)
            out.append(end + np.outer(rng.uniform(-w / 2, w / 2, n), e1) + np.outer(rng.uniform(-h / 2, h / 2, n), e2))
    return np.vstack(out)


def _box5(rng, mn, mx, dens):
    """Closed box seen from below: every face but the top (dens is absolute, points per m²)."""
    mn, mx = np.asarray(mn, float), np.asarray(mx, float)
    ext, out = mx - mn, []
    for ax, side in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0)):
        a, b = [i for i in range(3) if i != ax]
        n = max(int(ext[a] * ext[b] * dens), 6)
        p = np.empty((n, 3))
        p[:, a] = rng.uniform(mn[a], mx[a], n)
        p[:, b] = rng.uniform(mn[b], mx[b], n)
        p[:, ax] = mx[ax] if side else mn[ax]
        out.append(p)
    return np.vstack(out)


def _add_mep(rng, add, density):
    """Exposed MEP under a 10 m roof, clear of racks (top 7.5 m) and columns. Returns ground truth.

    Systems: fire protection (4 in riser + cross main, eight 1-1/4 in branch lines, 80 pendent heads),
    HVAC supply (24 x 16 in duct, 10 in round drops, 24 x 24 in diffusers), HVAC return (20 x 20 in),
    electrical (12 x 4 in cable tray + 3/4 in EMT conduit), lighting (three rows of 4 ft linear high-bays),
    plumbing (2 in domestic water riser + main). Hangers (3/8 in rods / duct straps) tie them to the roof.
    """
    d = MEP_DENSITY * density
    H = 10.0
    runs, terms, systems = [], [], []
    nh = [0]

    def run(sys, kind, shape, size, a, b, pts, sem):
        add(pts, sem)
        a, b = np.round(np.asarray(a, float), 4), np.round(np.asarray(b, float), 4)
        ax = "xyz"[int(np.argmax(np.abs(b - a)))]
        runs.append({"system": sys, "kind": kind, "shape": shape, "size_in": size, "axis": ax,
                     "a": a.tolist(), "b": b.tolist()})

    def hanger(x, y, z0, r=0.0048):
        add(_cyl(rng, (x, y, z0), (x, y, H), r, 3 * d, below=False), "hanger")
        nh[0] += 1

    # ---- fire protection: wet riser in the NE corner, cross main along y, branch lines along x
    systems.append({"id": "FP1", "type": "fire_protection"})
    R4, R1 = 4.5 * IN / 2, 1.66 * IN / 2
    zf = 9.3
    run("FP1", "pipe", "round", 4.5, (35.5, 23.6, 0.0), (35.5, 23.6, zf - R4), _cyl(rng, (35.5, 23.6, 0), (35.5, 23.6, zf - R4), R4, d), "pipe")
    run("FP1", "pipe", "round", 4.5, (35.5, 1.7, zf), (35.5, 23.6 + R4, zf), _cyl(rng, (35.5, 1.7, zf), (35.5, 23.6 + R4, zf), R4, d), "pipe")
    for y in (3.5, 6.5, 9.5, 12.5, 15.5, 18.5, 21.5):
        hanger(35.5, y, zf + R4)
    for y in (2.0, 5.0, 8.0, 11.0, 14.0, 17.0, 20.0, 23.0):
        run("FP1", "pipe", "round", 1.66, (4.5, y, zf), (35.5 - R4, y, zf), _cyl(rng, (4.5, y, zf), (35.5 - R4, y, zf), R1, d), "pipe")
        for x in np.arange(6.0, 33.5, 3.0):
            head = np.vstack([_cyl(rng, (x, y, 9.14), (x, y, zf - R1), 1.315 * IN / 2, d, below=False),
                              _cyl(rng, (x, y, 9.10), (x, y, 9.14), 0.028, 2 * d, below=False)])
            rr, th = 0.028 * np.sqrt(rng.uniform(0, 1, 12)), rng.uniform(0, 2 * np.pi, 12)
            add(np.vstack([head, np.c_[x + rr * np.cos(th), y + rr * np.sin(th), np.full(12, 9.10)]]), "sprinkler")
            terms.append({"system": "FP1", "kind": "sprinkler", "at": [round(float(x), 3), y, 9.10]})
        for x in (7.5, 13.5, 19.5, 25.5, 31.5):
            hanger(x, y, zf + R1)

    # ---- HVAC supply: 24 x 16 in along x over aisle A2, up to a rooftop unit at the east end
    systems.append({"id": "HS1", "type": "hvac_supply"})
    w, h, yc, zb = 24 * IN, 16 * IN, 12.4, 8.3
    zc = zb + h / 2
    run("HS1", "duct", "rect", [24, 16], (5.0, yc, zc), (34.0, yc, zc), _rect_tube(rng, (5.0, yc, zc), (34.0, yc, zc), w, h, d, caps=(True, True)), "duct")
    xv = 34.0 - h / 2
    run("HS1", "duct", "rect", [24, 16], (xv, yc, zb + h), (xv, yc, H), _rect_tube(rng, (xv, yc, zb + h), (xv, yc, H), w, h, d), "duct")
    for x in (11.0, 17.0, 23.0, 29.0):
        run("HS1", "duct", "round", 10.0, (x, yc, 7.68), (x, yc, zb), _cyl(rng, (x, yc, 7.68), (x, yc, zb), 5 * IN, d, below=False), "duct")
        add(_box5(rng, (x - 12 * IN, yc - 12 * IN, 7.60), (x + 12 * IN, yc + 12 * IN, 7.68), d), "diffuser")
        terms.append({"system": "HS1", "kind": "diffuser", "at": [x, yc, 7.60]})
    for x in np.arange(6.2, 33.0, 2.4):
        for s in (-1, 1):
            hanger(round(float(x), 2), yc + s * (w / 2 + 0.012), zc)

    # ---- HVAC return: 20 x 20 in along x over aisle A3, open grille end at the west
    systems.append({"id": "HR1", "type": "hvac_return"})
    w = h = 20 * IN
    yc, zb = 18.0, 8.6
    zc = zb + h / 2
    run("HR1", "duct", "rect", [20, 20], (6.0, yc, zc), (30.0, yc, zc), _rect_tube(rng, (6.0, yc, zc), (30.0, yc, zc), w, h, d, caps=(False, True)), "duct")
    xv = 30.0 - h / 2
    run("HR1", "duct", "rect", [20, 20], (xv, yc, zb + h), (xv, yc, H), _rect_tube(rng, (xv, yc, zb + h), (xv, yc, H), w, h, d), "duct")
    for x in np.arange(7.2, 29.0, 2.4):
        for s in (-1, 1):
            hanger(round(float(x), 2), yc + s * (w / 2 + 0.012), zc)

    # ---- electrical: 12 x 4 in tray along x over aisle A1, two 3/4 in EMT runs north to R2
    systems.append({"id": "EL1", "type": "electrical"})
    w, h, yc, zb = 12 * IN, 4 * IN, 6.0, 8.0
    zc = zb + h / 2
    run("EL1", "cable_tray", "rect", [12, 4], (1.0, yc, zc), (30.0, yc, zc), _rect_tube(rng, (1.0, yc, zc), (30.0, yc, zc), w, h, d), "cable_tray")
    for x in np.arange(2.2, 29.5, 2.4):
        for s in (-1, 1):
            hanger(round(float(x), 2), yc + s * (w / 2 + 0.01), zb)
    rc = 0.922 * IN / 2
    for x in (11.0, 23.0):
        run("EL1", "conduit", "round", 0.922, (x, yc + w / 2, 8.05), (x, 10.0, 8.05), _cyl(rng, (x, yc + w / 2, 8.05), (x, 10.0, 8.05), rc, d), "conduit")
        hanger(x, 9.0, 8.05 + rc)

    # ---- lighting: rows of 4 ft x 1 ft linear high-bays over the aisles
    for k, yl in enumerate((6.8, 11.3, 17.1), start=1):
        systems.append({"id": f"LT{k}", "type": "lighting"})
        for x in (8.0, 14.0, 20.0, 26.0, 32.0):
            add(_box5(rng, (x - 0.6096, yl - 0.1524, 7.95), (x + 0.6096, yl + 0.1524, 7.95 + 4 * IN), d), "light")
            terms.append({"system": f"LT{k}", "kind": "light", "at": [x, yl, 7.95]})

    # ---- plumbing: 2 in domestic water riser in the NW corner, main along x
    systems.append({"id": "PL1", "type": "plumbing"})
    R2 = 2.375 * IN / 2
    run("PL1", "pipe", "round", 2.375, (1.2, 23.8, 0.0), (1.2, 23.8, 8.8 - R2), _cyl(rng, (1.2, 23.8, 0), (1.2, 23.8, 8.8 - R2), R2, d), "pipe")
    run("PL1", "pipe", "round", 2.375, (1.2 - R2, 23.8, 8.8), (16.0, 23.8, 8.8), _cyl(rng, (1.2 - R2, 23.8, 8.8), (16.0, 23.8, 8.8), R2, d), "pipe")
    for x in (4.0, 7.0, 10.0, 13.0):
        hanger(x, 23.8, 8.8 + R2)

    return {"systems": systems, "runs": runs, "terminals": terms, "hangers": nh[0],
            "note": "sizes: pipes and conduit by outside diameter (in), ducts and trays width x height (in)"}


def make_warehouse(seed=7, fill=0.7, y_up=False, density=1.0, mep=True):
    rng = np.random.default_rng(seed)
    _DENSITY[0] = density
    L, W, H = 40.0, 25.0, 10.0
    P, S, I = [], [], []
    gt = {"racks": [], "doors": [], "columns": 0, "forklifts": 0, "pallets": 0}
    inst = [0]

    def add(p, sem):
        inst[0] += 1
        P.append(p); S.append(np.full(len(p), SEM[sem])); I.append(np.full(len(p), inst[0]))

    # floor + ceiling
    n = int(L * W * 30 * density)
    add(np.c_[rng.uniform(0, L, n), rng.uniform(0, W, n), np.zeros(n)], "floor")
    n = int(L * W * 8 * density)
    add(np.c_[rng.uniform(0, L, n), rng.uniform(0, W, n), np.full(n, H)], "ceiling")

    # walls; three dock doors in the south wall (y=0)
    doors = [(6, 9.5), (14, 17.5), (22, 25.5)]
    gt["doors"] = [{"x0": a, "x1": b, "h": 4.2} for a, b in doors]
    for (x0, y0, x1, y1) in [(0, 0, L, 0), (0, W, L, W), (0, 0, 0, W), (L, 0, L, W)]:
        length = np.hypot(x1 - x0, y1 - y0); n = int(length * H * 20 * density)
        t, z = rng.uniform(0, 1, n), rng.uniform(0, H, n)
        p = np.c_[x0 + t * (x1 - x0), y0 + t * (y1 - y0), z]
        if y0 == 0 and y1 == 0:
            keep = np.ones(n, bool)
            for a, b in doors:
                keep &= ~((p[:, 0] > a) & (p[:, 0] < b) & (p[:, 2] < 4.2))
            p = p[keep]
        add(p, "wall")

    # columns
    for x in (3.0, 37.0):
        for y in (7.0, 12.4, 17.9):
            add(_box(rng, (x - .25, y - .25, 0), (x + .25, y + .25, H), 40), "column")
            gt["columns"] += 1

    # selective pallet racking: rows of 10 bays x 2.7 m, 4 levels, 2 positions
    rows = [("R1", [(4.0, 5.1)]), ("R2", [(8.5, 9.6), (9.6, 10.7)]),
            ("R3", [(14.1, 15.2), (15.2, 16.3)]), ("R4", [(19.7, 20.8)])]
    bays, bw, x0, beams, top = 10, 2.7, 6.0, (1.8, 3.6, 5.4), 7.5
    bases = [0.0] + [b + .15 for b in beams]
    for name, units in rows:
        occ = 0; total = 0
        for (ya, yb) in units:
            for i in range(bays + 1):
                for yy in (ya, yb - .1):
                    add(_box(rng, (x0 + i * bw, yy, 0), (x0 + i * bw + .1, yy + .1, top), 120), "rack")
            for bz in beams:
                for yy in (ya, yb - .08):
                    add(_box(rng, (x0, yy, bz), (x0 + bays * bw + .1, yy + .08, bz + .15), 120), "rack")
            for i in range(bays):
                for base in bases:
                    for k in range(2):
                        total += 1
                        if rng.random() < fill:
                            occ += 1
                            u = x0 + i * bw + .2 + k * 1.2
                            add(_box(rng, (u, ya + .05, base), (u + 1.1, yb - .05, base + 1.2), 60), "load")
        gt["racks"].append({"name": name, "slots": total, "occupied": occ})

    # forklifts: body + mast (one object each)
    for body, mast in [(((34, 2, 0), (35.2, 4.6, 2.1)), ((34.1, 4.6, 0), (35.1, 4.8, 4.0))),
                       (((18, 11.6, 0), (20.6, 12.8, 2.1)), ((20.6, 11.7, 0), (20.8, 12.7, 4.0)))]:
        add(np.vstack([_box(rng, *body, 80), _box(rng, *mast, 80)]), "forklift")
        gt["forklifts"] += 1

    # floor pallets: dock staging + back storage
    spots = [(7, 1.4), (9.2, 1.4), (15, 1.4), (23, 1.4)] + [(8 + 2 * j, 22.6) for j in range(6)]
    for (x, y) in spots:
        h = float(rng.choice([0.15, 0.9, 1.3, 1.6]))
        add(_box(rng, (x, y, 0), (x + 1.2, y + 1.0, h), 60), "pallet")
        gt["pallets"] += 1

    if mep:  # added last, so the racks, loads and pallets above are identical with or without MEP
        gt["mep"] = _add_mep(rng, add, density)

    _DENSITY[0] = 1.0
    xyz = np.vstack(P) + rng.normal(0, 0.008, (sum(map(len, P)), 3))
    if y_up:  # (x, y, z) -> (x, z, -y): height becomes +Y
        xyz = np.c_[xyz[:, 0], xyz[:, 2], -xyz[:, 1]]
    return xyz.astype(np.float32), np.concatenate(S).astype(np.uint8), np.concatenate(I).astype(np.int32), gt


def _wall(rng, a, b, h, dens, gaps=()):
    """Vertical wall from a to b (xy), height h, with door gaps [(s0, s1, head_height)] along it."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    n = int(L * h * dens)
    t, z = rng.uniform(0, L, n), rng.uniform(0, h, n)
    keep = np.ones(n, bool)
    for s0, s1, hh in gaps:
        keep &= ~((t > s0) & (t < s1) & (z < hh))
    t, z = t[keep], z[keep]
    d = (b - a) / L
    return np.c_[a[0] + t * d[0], a[1] + t * d[1], z]


def make_office(seed=3, y_up=False):
    """20 x 12 x 3 m office: 3 rooms, one entrance, two interior doors (one too narrow for a wheelchair)."""
    rng = np.random.default_rng(seed)
    L, W, H = 20.0, 12.0, 3.0
    P = []
    n = int(L * W * 40)
    P.append(np.c_[rng.uniform(0, L, n), rng.uniform(0, W, n), np.zeros(n)])
    n = int(L * W * 10)
    P.append(np.c_[rng.uniform(0, L, n), rng.uniform(0, W, n), np.full(n, H)])
    P.append(_wall(rng, (0, 0), (L, 0), H, 30, gaps=[(4.0, 5.0, 2.1)]))       # entrance 1.0 m
    P.append(_wall(rng, (0, W), (L, W), H, 30))
    P.append(_wall(rng, (0, 0), (0, W), H, 30))
    P.append(_wall(rng, (L, 0), (L, W), H, 30))
    P.append(_wall(rng, (10, 0), (10, W), H, 60, gaps=[(5.0, 5.9, 2.1)]))     # W room <-> E rooms, 0.9 m
    P.append(_wall(rng, (10, 6), (L, 6), H, 60, gaps=[(4.0, 4.75, 2.1)]))     # NE <-> SE, 0.75 m (narrow)
    furn = {"tables": 0, "chairs": 0, "monitors": 0}
    for (x, y) in [(2, 8), (5, 8), (13, 9), (16, 9), (13, 2.5)]:
        P.append(_box(rng, (x, y, 0), (x + 1.6, y + 0.8, 0.75), 120)); furn["tables"] += 1
        P.append(_box(rng, (x + 0.55, y + 0.3, 0.76), (x + 1.05, y + 0.35, 1.1), 400)); furn["monitors"] += 1
        # chair pulled out 0.6 m: at 0.2 m voxels, touching furniture merges unless seg3d splits it
        P.append(_box(rng, (x + 0.55, y - 1.1, 0), (x + 1.05, y - 0.6, 0.9), 150)); furn["chairs"] += 1
    xyz = np.vstack(P) + rng.normal(0, 0.006, (sum(map(len, P)), 3))
    if y_up:
        xyz = np.c_[xyz[:, 0], xyz[:, 2], -xyz[:, 1]]
    gt = {"rooms": 3, "doors": 3, "partitions": 2, "narrow_doors": 1, **furn}
    return xyz.astype(np.float32), gt


if __name__ == "__main__":
    import sys
    from .plyio import write_ply_xyz
    out = sys.argv[1] if len(sys.argv) > 1 else "warehouse.ply"
    xyz, _, _, gt = make_warehouse()
    write_ply_xyz(out, xyz)
    print(f"{len(xyz)} points -> {out}; ground truth: {gt}")
