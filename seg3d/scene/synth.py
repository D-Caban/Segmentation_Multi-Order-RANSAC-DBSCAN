"""Synthetic warehouse point cloud (TLS-like) with per-point ground truth.

For tests and demos only: exact ground truth lets us check counts and rack
occupancy. Real scans need a labelled benchmark. Units: metres, origin at a
building corner, Z up (pass y_up=True for a COLMAP/splat-style Y-up copy).
"""
import numpy as np

SEM = {"floor": 1, "wall": 2, "ceiling": 3, "column": 4, "rack": 5,
       "load": 6, "forklift": 7, "pallet": 8}


def _box(rng, mn, mx, dens, skip_bottom=True):
    mn, mx = np.asarray(mn, float), np.asarray(mx, float)
    d, out = mx - mn, []
    for ax in range(3):
        a, b = [i for i in range(3) if i != ax]
        n = max(int(d[a] * d[b] * dens), 6)
        for side in (0, 1):
            if ax == 2 and side == 0 and skip_bottom and mn[2] < 0.05:
                continue
            p = np.empty((n, 3))
            p[:, a] = rng.uniform(mn[a], mx[a], n)
            p[:, b] = rng.uniform(mn[b], mx[b], n)
            p[:, ax] = mx[ax] if side else mn[ax]
            out.append(p)
    return np.vstack(out)


def make_warehouse(seed=7, fill=0.7, y_up=False):
    rng = np.random.default_rng(seed)
    L, W, H = 40.0, 25.0, 10.0
    P, S, I = [], [], []
    gt = {"racks": [], "doors": [], "columns": 0, "forklifts": 0, "pallets": 0}
    inst = [0]

    def add(p, sem):
        inst[0] += 1
        P.append(p); S.append(np.full(len(p), SEM[sem])); I.append(np.full(len(p), inst[0]))

    # floor + ceiling
    n = int(L * W * 30)
    add(np.c_[rng.uniform(0, L, n), rng.uniform(0, W, n), np.zeros(n)], "floor")
    n = int(L * W * 8)
    add(np.c_[rng.uniform(0, L, n), rng.uniform(0, W, n), np.full(n, H)], "ceiling")

    # walls; three dock doors in the south wall (y=0)
    doors = [(6, 9.5), (14, 17.5), (22, 25.5)]
    gt["doors"] = [{"x0": a, "x1": b, "h": 4.2} for a, b in doors]
    for (x0, y0, x1, y1) in [(0, 0, L, 0), (0, W, L, W), (0, 0, 0, W), (L, 0, L, W)]:
        length = np.hypot(x1 - x0, y1 - y0); n = int(length * H * 20)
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

    xyz = np.vstack(P) + rng.normal(0, 0.008, (sum(map(len, P)), 3))
    if y_up:  # (x, y, z) -> (x, z, -y): height becomes +Y
        xyz = np.c_[xyz[:, 0], xyz[:, 2], -xyz[:, 1]]
    return xyz.astype(np.float32), np.concatenate(S).astype(np.uint8), np.concatenate(I).astype(np.int32), gt


if __name__ == "__main__":
    import sys
    from .plyio import write_ply_xyz
    out = sys.argv[1] if len(sys.argv) > 1 else "warehouse.ply"
    xyz, _, _, gt = make_warehouse()
    write_ply_xyz(out, xyz)
    print(f"{len(xyz)} points -> {out}; ground truth: {gt}")
