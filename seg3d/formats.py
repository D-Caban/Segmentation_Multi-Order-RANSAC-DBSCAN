"""Read common reality-capture formats into one point cloud (numpy only).

    load_any(path) -> Cloud(points, colors, intensity, classification, info)

Point clouds   .e57  .las  .laz*  .ply  .pcd  .xyz  .pts  .txt  .csv
Meshes         .obj  .stl  .glb  .gltf  .ply (with faces)   -> area-weighted surface samples
Gaussian splat .ply (3DGS training output)  .splat  .spz     -> splat centres, colour from SH DC,
                                                                low-opacity floaters dropped
* .laz needs `pip install "laspy[lazrs]"` (LAZ is arithmetic-coded; no pure-numpy decoder here).
  When installed, pye57 / laspy are used in preference to the built-in readers.

Not readable, with the fix in the error message: Autodesk ReCap .rcp/.rcs (export E57 from
ReCap), .fbx (export GLB/OBJ), .ksplat/.sog (export PLY from SuperSplat).
"""

from __future__ import annotations

import gzip
import json
import mmap
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814

POINT_EXT = {".e57", ".las", ".laz", ".ply", ".pcd", ".xyz", ".pts", ".txt", ".csv"}
MESH_EXT = {".obj", ".stl", ".glb", ".gltf"}
SPLAT_EXT = {".splat", ".spz"}
SUPPORTED = sorted(POINT_EXT | MESH_EXT | SPLAT_EXT)
UNSUPPORTED = {
    ".rcp": "Autodesk ReCap projects are a closed format. In ReCap: Export > E57 (or PTS), then upload that.",
    ".rcs": "Autodesk ReCap scans are a closed format. In ReCap: Export > E57 (or PTS), then upload that.",
    ".fbx": "FBX is a closed format. Export GLB or OBJ from your 3D tool, then upload that.",
    ".ksplat": "Export the splat as .ply (SuperSplat: File > Export > PLY), then upload that.",
    ".sog": "Export the splat as .ply (SuperSplat: File > Export > PLY), then upload that.",
}


class FormatError(ValueError):
    pass


@dataclass
class Cloud:
    points: np.ndarray                      # (N, 3) float64, file units
    colors: np.ndarray | None = None        # (N, 3) float32 in [0, 1]
    intensity: np.ndarray | None = None     # (N,) float32 in [0, 1]
    classification: np.ndarray | None = None  # (N,) uint8 (LAS ASPRS codes)
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.points)

    def take(self, idx: np.ndarray) -> "Cloud":
        f = lambda a: None if a is None else a[idx]  # noqa: E731
        return Cloud(self.points[idx], f(self.colors), f(self.intensity), f(self.classification), dict(self.info))


# ---------------------------------------------------------------------------------------------- API
def load_any(path: str | Path, max_points: int | None = 3_000_000, mesh_points: int = 1_500_000) -> Cloud:
    """Load any supported file. Clouds above `max_points` are thinned on a uniform voxel grid."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in UNSUPPORTED:
        raise FormatError(f"{ext} is not supported. {UNSUPPORTED[ext]}")
    if not path.is_file():
        raise FileNotFoundError(path)
    readers = {".e57": read_e57, ".las": read_las, ".laz": read_las, ".ply": lambda p: read_ply(p, mesh_points),
               ".pcd": read_pcd, ".xyz": read_text, ".pts": read_text, ".txt": read_text, ".csv": read_text,
               ".obj": lambda p: read_obj(p, mesh_points), ".stl": lambda p: read_stl(p, mesh_points),
               ".glb": lambda p: read_gltf(p, mesh_points), ".gltf": lambda p: read_gltf(p, mesh_points),
               ".splat": read_splat, ".spz": read_spz}
    if ext not in readers:
        raise FormatError(f"Unknown format {ext}. Supported: {' '.join(SUPPORTED)}")
    c = readers[ext](path)
    ok = np.isfinite(c.points).all(1)
    if not ok.all():
        c = c.take(np.nonzero(ok)[0])
    if len(c) == 0:
        raise FormatError(f"{path.name}: no points found")
    c.info.setdefault("format", ext[1:])
    c.info["points_read"] = c.info.get("points_read", len(c))
    if max_points and len(c) > max_points:
        c = thin(c, max_points)
    c.info["points"] = len(c)
    return c


def thin(c: Cloud, max_points: int) -> Cloud:
    """Uniform-density thinning: one point per voxel, voxel size searched so the result fits."""
    P = c.points
    lo, span = P.min(0), np.ptp(P, 0).max() or 1.0
    vs, idx = span / 2000.0, None
    for _ in range(40):
        key = np.floor((P - lo) / vs).astype(np.int64)
        _, first = np.unique(key[:, 0] * 73856093 ^ key[:, 1] * 19349663 ^ key[:, 2] * 83492791, return_index=True)
        if len(first) <= max_points:
            idx = np.sort(first)
            break
        vs *= 1.25
    if idx is None:
        idx = np.sort(np.random.default_rng(0).choice(len(P), max_points, replace=False))
    out = c.take(idx)
    out.info["thinned_to_voxel"] = round(float(vs), 4)
    return out


def write_ply(path: str | Path, c: Cloud) -> None:
    """Binary PLY with xyz (double when coordinates are large, e.g. georeferenced), rgb, intensity."""
    P = np.asarray(c.points)
    big = np.abs(P).max() > 1e5 if len(P) else False
    cols = [("x", "<f8" if big else "<f4"), ("y", "<f8" if big else "<f4"), ("z", "<f8" if big else "<f4")]
    if c.colors is not None:
        cols += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    if c.intensity is not None:
        cols += [("intensity", "<f4")]
    if c.classification is not None:
        cols += [("classification", "u1")]
    a = np.empty(len(P), dtype=cols)
    a["x"], a["y"], a["z"] = P[:, 0], P[:, 1], P[:, 2]
    if c.colors is not None:
        rgb = np.clip(np.round(np.asarray(c.colors) * 255), 0, 255).astype(np.uint8)
        a["red"], a["green"], a["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    if c.intensity is not None:
        a["intensity"] = c.intensity
    if c.classification is not None:
        a["classification"] = c.classification
    tn = {"<f8": "double", "<f4": "float", "u1": "uchar"}
    head = ["ply", "format binary_little_endian 1.0", f"comment source {c.info.get('format', '?')}",
            f"element vertex {len(P)}"] + [f"property {tn[t]} {n}" for n, t in cols] + ["end_header"]
    with open(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n").encode("ascii"))
        fh.write(a.tobytes())


# ---------------------------------------------------------------------------------------------- E57
_E57NS = "{http://www.astm.org/COMMITTEE/E57/2010-e57-v1.0}"


class _Pages:
    """E57 files are 1024-byte pages whose last 4 bytes are a CRC; this reads the logical bytes."""

    def __init__(self, buf, page=1024):
        self.b, self.page, self.data = buf, page, page - 4

    def read(self, phys: int, n: int) -> bytes:
        p0, off = divmod(phys, self.page)
        if off >= self.data:
            raise FormatError("E57: offset points into a page checksum")
        need = off + n
        npages = -(-need // self.data)
        raw = self.b[p0 * self.page: (p0 + npages) * self.page]
        arr = np.frombuffer(raw, np.uint8)
        full = len(arr) // self.page * self.page
        body = arr[:full].reshape(-1, self.page)[:, : self.data].ravel()
        if full < len(arr):  # truncated last page
            body = np.concatenate([body, arr[full:][: self.data]])
        out = body[off: off + n]
        if len(out) < n:
            raise FormatError("E57: unexpected end of file")
        return out.tobytes()


def _unpack_bits(buf: bytes, bits: int, n: int) -> np.ndarray:
    """LSB-first bit-packed unsigned integers (E57 bitpack codec)."""
    if bits == 0:
        return np.zeros(n, np.int64)
    out = np.empty(n, np.int64)
    w = (1 << np.arange(bits, dtype=np.int64))
    arr = np.frombuffer(buf, np.uint8)
    step = 1 << 20
    for s in range(0, n, step):
        m = min(step, n - s)
        b0, b1 = s * bits, (s + m) * bits
        chunk = np.unpackbits(arr[b0 // 8: -(-b1 // 8)], bitorder="little")[b0 % 8: b0 % 8 + m * bits]
        out[s: s + m] = chunk.reshape(m, bits).astype(np.int64) @ w
    return out


def _e57_field(el) -> dict:
    t = el.get("type")
    f = {"name": el.tag.replace(_E57NS, ""), "type": t}
    if t == "Float":
        f["dtype"] = "<f4" if el.get("precision") == "single" else "<f8"
    elif t in ("Integer", "ScaledInteger"):
        lo, hi = int(el.get("minimum", -(2 ** 63))), int(el.get("maximum", 2 ** 63 - 1))
        f.update(min=lo, bits=int(hi - lo).bit_length(), scale=float(el.get("scale", 1.0)),
                 offset=float(el.get("offset", 0.0)))
    else:
        raise FormatError(f"E57: unsupported field type {t}")
    return f


def _quat(w, x, y, z) -> np.ndarray:
    n = np.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _num(el, tag, default=0.0) -> float:
    c = el.find(_E57NS + tag) if el is not None else None
    return float(c.text) if c is not None and c.text else default


def read_e57(path: Path) -> Cloud:
    fallback = None
    try:
        import pye57  # noqa: F401
    except ImportError:
        pass
    else:
        try:
            return _read_e57_pye57(path)
        except Exception as exc:  # noqa: BLE001 — libE57 is strict (page checksums); the built-in reader is not
            fallback = f"pye57 refused the file ({str(exc)[:120]}); read with the built-in reader"
    cloud = _read_e57_builtin(path)
    if fallback:
        cloud.info["reader_note"] = fallback
    return cloud


def _read_e57_builtin(path: Path) -> Cloud:
    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        if mm[:8] != b"ASTM-E57":
            raise FormatError("not an E57 file (bad signature)")
        _, _, _, xml_off, xml_len, page = struct.unpack_from("<IIQQQQ", mm, 8)
        pages = _Pages(mm, page or 1024)
        root = ET.fromstring(pages.read(xml_off, xml_len))
        data3d = root.find(_E57NS + "data3D")
        if data3d is None or not len(data3d):
            raise FormatError("E57 has no 3D scans")
        Ps, Cs, Is = [], [], []
        for scan in data3d:
            pts = scan.find(_E57NS + "points")
            n = int(pts.get("recordCount"))
            if n == 0:
                continue
            fields = [_e57_field(e) for e in pts.find(_E57NS + "prototype")]
            sec = int(pts.get("fileOffset"))
            sid, sec_len, data_off, _ = struct.unpack("<B7xQQQ", pages.read(sec, 32))
            if sid != 1:
                raise FormatError("E57: bad compressed-vector section")
            streams = [bytearray() for _ in fields]
            need = [n * (np.dtype(f["dtype"]).itemsize if f["type"] == "Float" else 0) for f in fields]
            need_bits = [n * f.get("bits", 0) for f in fields]
            # read packets until every stream holds n records
            lg = lambda x: (x // pages.page) * pages.data + x % pages.page  # noqa: E731
            remaining = sec_len - (lg(data_off) - lg(sec))
            logical = pages.read(data_off, remaining) if remaining > 0 else b""
            p = 0
            def done():
                return all(len(s) * 8 >= (nb if f["type"] != "Float" else nd * 8)
                           for s, f, nb, nd in zip(streams, fields, need_bits, need))
            while p + 4 <= len(logical) and not done():
                ptype = logical[p]
                plen = struct.unpack_from("<H", logical, p + 2)[0] + 1
                if ptype == 1:
                    cnt = struct.unpack_from("<H", logical, p + 4)[0]
                    lens = struct.unpack_from(f"<{cnt}H", logical, p + 6)
                    q = p + 6 + 2 * cnt
                    for k, L in enumerate(lens):
                        if k < len(streams):
                            streams[k] += logical[q: q + L]
                        q += L
                elif ptype not in (0, 2):
                    raise FormatError(f"E57: bad packet type {ptype}")
                p += plen
            vals = {}
            for f, s in zip(fields, streams):
                if f["type"] == "Float":
                    vals[f["name"]] = np.frombuffer(bytes(s), f["dtype"], count=n).astype(np.float64)
                else:
                    raw = _unpack_bits(bytes(s), f["bits"], n) + f["min"]
                    vals[f["name"]] = raw * f["scale"] + f["offset"] if f["type"] == "ScaledInteger" else raw.astype(np.float64)
            P, C, I = _e57_assemble(vals, scan, {f["name"]: f for f in fields})
            Ps.append(P), Cs.append(C), Is.append(I)
    return _e57_merge(Ps, Cs, Is, len(data3d))


def _e57_assemble(vals: dict, scan, fields: dict):
    ok = np.ones(len(next(iter(vals.values()))), bool)
    if "cartesianX" in vals:
        P = np.stack([vals["cartesianX"], vals["cartesianY"], vals["cartesianZ"]], 1)
        if "cartesianInvalidState" in vals:
            ok &= vals["cartesianInvalidState"] == 0
    elif "sphericalRange" in vals:
        r, az, el = vals["sphericalRange"], vals["sphericalAzimuth"], vals["sphericalElevation"]
        P = np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)], 1)
        if "sphericalInvalidState" in vals:
            ok &= vals["sphericalInvalidState"] == 0
    else:
        raise FormatError("E57 scan has neither cartesian nor spherical coordinates")
    pose = scan.find(_E57NS + "pose") if scan is not None else None
    if pose is not None:
        rot, tr = pose.find(_E57NS + "rotation"), pose.find(_E57NS + "translation")
        R = _quat(_num(rot, "w", 1), _num(rot, "x"), _num(rot, "y"), _num(rot, "z")) if rot is not None else np.eye(3)
        t = np.array([_num(tr, "x"), _num(tr, "y"), _num(tr, "z")]) if tr is not None else np.zeros(3)
        P = P @ R.T + t
    C = None
    if "colorRed" in vals:
        lim = scan.find(_E57NS + "colorLimits") if scan is not None else None
        chans = []
        for ch, key in (("Red", "colorRed"), ("Green", "colorGreen"), ("Blue", "colorBlue")):
            f = fields.get(key, {})
            lo = _num(lim, f"color{ch}Minimum", f.get("min", 0))
            hi = _num(lim, f"color{ch}Maximum", f.get("min", 0) + (1 << f.get("bits", 8)) - 1)
            chans.append((vals[key] - lo) / max(hi - lo, 1e-9))
        C = np.clip(np.stack(chans, 1), 0, 1).astype(np.float32)
    I = None
    if "intensity" in vals:
        lim = scan.find(_E57NS + "intensityLimits") if scan is not None else None
        v = vals["intensity"]
        lo, hi = _num(lim, "intensityMinimum", float(v.min())), _num(lim, "intensityMaximum", float(v.max()))
        I = np.clip((v - lo) / max(hi - lo, 1e-9), 0, 1).astype(np.float32)
    return P[ok], (C[ok] if C is not None else None), (I[ok] if I is not None else None)


def _e57_merge(Ps, Cs, Is, nscans) -> Cloud:
    if not Ps:
        raise FormatError("E57 contains no points")
    C = np.concatenate(Cs) if all(c is not None for c in Cs) else None
    I = np.concatenate(Is) if all(i is not None for i in Is) else None
    return Cloud(np.concatenate(Ps), C, I, info={"format": "e57", "kind": "points", "scans": nscans})


def _read_e57_pye57(path: Path) -> Cloud:
    import pye57

    e = pye57.E57(str(path))
    Ps, Cs, Is = [], [], []
    for k in range(e.scan_count):
        d = e.read_scan(k, colors=True, intensity=True, ignore_missing_fields=True, transform=True)
        P = np.stack([d["cartesianX"], d["cartesianY"], d["cartesianZ"]], 1)
        ok = np.isfinite(P).all(1)
        if "cartesianInvalidState" in d:
            ok &= d["cartesianInvalidState"] == 0
        C = np.stack([d["colorRed"], d["colorGreen"], d["colorBlue"]], 1)[ok] / 255.0 if "colorRed" in d else None
        I = d["intensity"][ok] if "intensity" in d else None
        if I is not None:
            I = (I - I.min()) / max(float(np.ptp(I)), 1e-9)
        Ps.append(P[ok]), Cs.append(None if C is None else C.astype(np.float32)), Is.append(None if I is None else I.astype(np.float32))
    return _e57_merge(Ps, Cs, Is, e.scan_count)


# ---------------------------------------------------------------------------------------------- LAS / LAZ
_LAS_RGB = {2: 20, 3: 28, 5: 28, 7: 30, 8: 30, 10: 30}


def read_las(path: Path) -> Cloud:
    with open(path, "rb") as fh:
        head = fh.read(375)
    if head[:4] != b"LASF":
        raise FormatError("not a LAS/LAZ file (bad signature)")
    fmt_byte = head[104]
    compressed = bool(fmt_byte & 0x80) or path.suffix.lower() == ".laz"
    try:
        import laspy  # noqa: F401
        return _read_las_laspy(path)
    except ImportError:
        if compressed:
            raise FormatError('LAZ is compressed and needs: pip install "laspy[lazrs]" '
                              "(or upload the uncompressed .las, or an E57/PLY)") from None
    vmaj, vmin = head[24], head[25]
    off_points = struct.unpack_from("<I", head, 96)[0]
    fmt = fmt_byte & 0x3F
    rec = struct.unpack_from("<H", head, 105)[0]
    n = struct.unpack_from("<I", head, 107)[0]
    if vmaj == 1 and vmin >= 4 and n == 0:
        n = struct.unpack_from("<Q", head, 247)[0]
    scale = np.array(struct.unpack_from("<3d", head, 131))
    offset = np.array(struct.unpack_from("<3d", head, 155))
    raw = np.fromfile(path, np.uint8, count=n * rec, offset=off_points)
    n = len(raw) // rec
    a = raw[: n * rec].reshape(n, rec)
    xyz = np.ascontiguousarray(a[:, :12]).view("<i4").reshape(n, 3).astype(np.float64) * scale + offset
    inten = np.ascontiguousarray(a[:, 12:14]).view("<u2").ravel().astype(np.float32)
    cls = (a[:, 15] & 0x1F) if fmt < 6 else a[:, 16]
    C = None
    if fmt in _LAS_RGB:
        o = _LAS_RGB[fmt]
        rgb = np.ascontiguousarray(a[:, o: o + 6]).view("<u2").reshape(n, 3).astype(np.float32)
        C = rgb / (65535.0 if rgb.max() > 255 else 255.0)
    I = inten / max(float(inten.max()), 1.0) if inten.max() > 0 else None
    return Cloud(xyz, C, I, np.ascontiguousarray(cls).astype(np.uint8),
                 info={"format": "las", "kind": "points", "las_version": f"{vmaj}.{vmin}", "point_format": int(fmt)})


def _read_las_laspy(path: Path) -> Cloud:
    import laspy

    las = laspy.read(str(path))
    xyz = np.stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)], 1).astype(np.float64)
    dims = set(las.point_format.dimension_names)
    C = None
    if {"red", "green", "blue"} <= dims:
        rgb = np.stack([las.red, las.green, las.blue], 1).astype(np.float32)
        C = rgb / (65535.0 if rgb.max() > 255 else 255.0)
    I = np.asarray(las.intensity, np.float32) if "intensity" in dims else None
    if I is not None:
        I = I / max(float(I.max()), 1.0)
    cls = np.asarray(las.classification, np.uint8) if "classification" in dims else None
    return Cloud(xyz, C, I, cls, info={"format": path.suffix[1:].lower(), "kind": "points",
                                       "point_format": int(las.point_format.id)})


# ---------------------------------------------------------------------------------------------- PLY
_PT = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
       "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
       "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def _ply_header(fh):
    if fh.readline().strip() != b"ply":
        raise FormatError("not a PLY file")
    fmt, elems = None, []
    while True:
        line = fh.readline()
        if not line:
            raise FormatError("unexpected end of PLY header")
        p = line.decode("ascii", "replace").split()
        if not p or p[0] in ("comment", "obj_info"):
            continue
        if p[0] == "format":
            fmt = p[1]
        elif p[0] == "element":
            elems.append({"name": p[1], "count": int(p[2]), "props": []})
        elif p[0] == "property":
            if p[1] == "list":
                elems[-1]["props"].append((p[4], "list", _PT[p[2]], _PT[p[3]]))
            else:
                elems[-1]["props"].append((p[2], _PT[p[1]]))
        elif p[0] == "end_header":
            return fmt, elems


def _ply_read_elem(fh, fmt, el):
    n = el["count"]
    if fmt == "ascii":
        rows = [fh.readline().split() for _ in range(n)]
        if not any(len(pr) == 4 for pr in el["props"]):
            arr = np.array(rows, dtype=np.float64).reshape(n, -1)
            return {pr[0]: arr[:, k] for k, pr in enumerate(el["props"])}
        out = {}
        for pr in el["props"]:  # faces: "3 a b c"
            if len(pr) == 4:
                out[pr[0]] = [list(map(int, r[1: 1 + int(r[0])])) for r in rows]
        return out
    e = "<" if fmt == "binary_little_endian" else ">"
    if not any(len(pr) == 4 for pr in el["props"]):
        dt = np.dtype([(pr[0], e + pr[1]) for pr in el["props"]])
        a = np.frombuffer(fh.read(dt.itemsize * n), dt, count=n)
        return {k: a[k] for k in dt.names}
    # list element (faces): fast path when every face has the same vertex count
    pos = fh.tell()
    first = fh.read(64)
    fh.seek(pos)
    if len(el["props"]) == 1:
        name, _, ct, it = el["props"][0]
        cdt = np.dtype(e + ct)
        k = int(np.frombuffer(first[: cdt.itemsize], cdt)[0])
        dt = np.dtype([("c", e + ct), ("v", e + it, (k,))])
        data = fh.read(dt.itemsize * n)
        a = np.frombuffer(data, dt, count=n)
        if (a["c"] == k).all():
            return {name: a["v"].astype(np.int64)}
        fh.seek(pos)
    out = {pr[0]: [] for pr in el["props"]}
    for _ in range(n):  # general (slow) path
        for pr in el["props"]:
            if len(pr) == 4:
                cdt, idt = np.dtype(e + pr[2]), np.dtype(e + pr[3])
                c = int(np.frombuffer(fh.read(cdt.itemsize), cdt)[0])
                out[pr[0]].append(np.frombuffer(fh.read(idt.itemsize * c), idt).tolist())
            else:
                fh.read(np.dtype(pr[1]).itemsize)
    return out


def read_ply(path: Path, mesh_points: int = 1_500_000) -> Cloud:
    with open(path, "rb") as fh:
        fmt, elems = _ply_header(fh)
        data = {}
        for el in elems:
            data[el["name"]] = _ply_read_elem(fh, fmt, el)
            if el["name"] == "face" or ("vertex" in data and el["name"] not in ("vertex", "face")):
                break
    v = data.get("vertex")
    if v is None:
        raise FormatError("PLY has no vertex element")
    P = np.stack([np.asarray(v["x"], np.float64), np.asarray(v["y"], np.float64), np.asarray(v["z"], np.float64)], 1)
    names = set(v)
    C = None
    for r, g, b in (("red", "green", "blue"), ("r", "g", "b"), ("diffuse_red", "diffuse_green", "diffuse_blue")):
        if {r, g, b} <= names:
            rgb = np.stack([np.asarray(v[r], np.float32), np.asarray(v[g], np.float32), np.asarray(v[b], np.float32)], 1)
            C = rgb / 255.0 if rgb.max() > 1.0 else rgb
            break
    I = np.asarray(v["intensity"], np.float32) if "intensity" in names else (
        np.asarray(v["scalar_intensity"], np.float32) if "scalar_intensity" in names else None)
    if I is not None and I.max() > 1:
        I = I / float(I.max())
    if {"f_dc_0", "f_dc_1", "f_dc_2", "opacity"} <= names:  # 3DGS training PLY
        dc = np.stack([np.asarray(v[f"f_dc_{k}"], np.float32) for k in range(3)], 1)
        alpha = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], np.float32)))
        return _splat_cloud(P, np.clip(0.5 + SH_C0 * dc, 0, 1), alpha, "ply (3D Gaussian splat)")
    face = data.get("face")
    if face is not None:
        F = face.get("vertex_indices", face.get("vertex_index"))
        if F is not None and len(F):
            return sample_mesh(P, _triangulate(F), C, mesh_points, "ply (mesh)")
    return Cloud(P, C, I, info={"format": "ply", "kind": "points"})


# ---------------------------------------------------------------------------------------------- PCD
def read_pcd(path: Path) -> Cloud:
    with open(path, "rb") as fh:
        hdr = {}
        while True:
            line = fh.readline()
            if not line:
                raise FormatError("unexpected end of PCD header")
            p = line.decode("ascii", "replace").split()
            if not p or p[0].startswith("#"):
                continue
            hdr[p[0].upper()] = p[1:]
            if p[0].upper() == "DATA":
                break
        fields, size = hdr["FIELDS"], list(map(int, hdr["SIZE"]))
        typ, cnt = hdr["TYPE"], list(map(int, hdr.get("COUNT", ["1"] * len(fields))))
        n, mode = int(hdr["POINTS"][0]), hdr["DATA"][0].lower()
        dts = [np.dtype({"F": "f", "I": "i", "U": "u"}[t] + str(s)) for t, s in zip(typ, size)]
        if mode == "ascii":
            a = np.loadtxt(fh, max_rows=n, ndmin=2)
            cols, k = {}, 0
            for f, c, d in zip(fields, cnt, dts):
                cols[f] = a[:, k].astype(d) if c == 1 else a[:, k: k + c]
                k += c
        elif mode == "binary":
            dt = np.dtype([(f, "<" + d.str[1:], (c,)) if c > 1 else (f, "<" + d.str[1:]) for f, c, d in zip(fields, cnt, dts)])
            a = np.frombuffer(fh.read(dt.itemsize * n), dt, count=n)
            cols = {f: a[f] for f in fields}
        elif mode == "binary_compressed":
            csize, usize = struct.unpack("<II", fh.read(8))
            raw = _lzf(fh.read(csize), usize)
            cols, o = {}, 0
            for f, c, d in zip(fields, cnt, dts):  # column-major
                L = n * c * d.itemsize
                cols[f] = np.frombuffer(raw[o: o + L], "<" + d.str[1:]).reshape(n, c).squeeze()
                o += L
        else:
            raise FormatError(f"PCD DATA {mode} not supported")
    P = np.stack([np.asarray(cols[k], np.float64) for k in ("x", "y", "z")], 1)
    C = None
    key = "rgb" if "rgb" in cols else ("rgba" if "rgba" in cols else None)
    if key:
        u = np.ascontiguousarray(cols[key]).view(np.uint32) if cols[key].dtype.kind == "f" else cols[key].astype(np.uint32)
        C = np.stack([(u >> 16) & 255, (u >> 8) & 255, u & 255], 1).astype(np.float32) / 255.0
    I = np.asarray(cols["intensity"], np.float32) if "intensity" in cols else None
    if I is not None and I.max() > 1:
        I = I / float(I.max())
    return Cloud(P, C, I, info={"format": "pcd", "kind": "points"})


def _lzf(src: bytes, n: int) -> bytes:
    out, i = bytearray(), 0
    while i < len(src):
        ctrl = src[i]
        i += 1
        if ctrl < 32:
            out += src[i: i + ctrl + 1]
            i += ctrl + 1
        else:
            ln = ctrl >> 5
            ref = len(out) - ((ctrl & 0x1F) << 8) - 1
            if ln == 7:
                ln += src[i]
                i += 1
            ref -= src[i]
            i += 1
            for _ in range(ln + 2):
                out.append(out[ref])
                ref += 1
    return bytes(out[:n])


# ---------------------------------------------------------------------------------------------- XYZ / PTS / TXT / CSV
def read_text(path: Path) -> Cloud:
    with open(path, "r", errors="replace") as fh:
        first = fh.readline()
        rest_start = fh.tell()
        second = fh.readline()
    skip = 0
    toks = first.replace(",", " ").split()
    if len(toks) == 1 and toks[0].isdigit():  # PTS point count line
        skip = 1
        sample = second
    else:
        try:
            [float(t) for t in toks]
            sample = first
        except ValueError:  # header row
            skip, sample = 1, second
    del rest_start
    delim = "," if "," in sample else (";" if ";" in sample else None)
    ncol = len(sample.replace(",", " ").replace(";", " ").split())
    try:
        import pandas as pd

        a = pd.read_csv(path, sep=delim or r"\s+", header=None, skiprows=skip, engine="c" if delim else "python",
                        comment="#").apply(pd.to_numeric, errors="coerce").dropna().to_numpy(np.float64)
    except ImportError:
        a = np.loadtxt(path, delimiter=delim, skiprows=skip, ndmin=2, comments="#")
    if a.shape[1] < 3:
        raise FormatError("text cloud needs at least x y z columns")
    P, C, I = a[:, :3], None, None

    def rgbish(cols):
        x = a[:, cols]
        return x.min() >= 0 and x.max() <= 255 and np.allclose(x, np.round(x))

    if ncol >= 7 and rgbish([4, 5, 6]):          # PTS: x y z intensity r g b
        I, C = a[:, 3], a[:, 4:7] / 255.0
    elif ncol >= 6 and rgbish([3, 4, 5]):        # x y z r g b
        C = a[:, 3:6] / 255.0
    elif ncol >= 4:
        I = a[:, 3]
    if I is not None:
        I = ((I - I.min()) / max(float(np.ptp(I)), 1e-9)).astype(np.float32)
    return Cloud(P, None if C is None else C.astype(np.float32), I, info={"format": path.suffix[1:].lower(), "kind": "points"})


# ---------------------------------------------------------------------------------------------- meshes
def _triangulate(F) -> np.ndarray:
    if isinstance(F, np.ndarray) and F.ndim == 2:
        if F.shape[1] == 3:
            return F.astype(np.int64)
        return np.concatenate([F[:, [0, k, k + 1]] for k in range(1, F.shape[1] - 1)]).astype(np.int64)
    tris = [(f[0], f[k], f[k + 1]) for f in F for k in range(1, len(f) - 1)]
    return np.array(tris, np.int64).reshape(-1, 3)


def sample_mesh(V: np.ndarray, T: np.ndarray, C: np.ndarray | None, n: int, fmt: str) -> Cloud:
    """Area-weighted surface sampling; vertex colours interpolated barycentrically. Vertices are kept too."""
    V = np.asarray(V, np.float64)
    T = T[(T >= 0).all(1) & (T < len(V)).all(1)]
    if not len(T):
        return Cloud(V, C, info={"format": fmt, "kind": "mesh", "triangles": 0})
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    total = float(area.sum())
    rng = np.random.default_rng(0)
    m = max(n - len(V), 0) if total > 0 else 0
    pts, cols = [V], [C] if C is not None else None
    if m:
        t = rng.choice(len(T), m, p=area / total)
        r1, r2 = np.sqrt(rng.random(m))[:, None], rng.random(m)[:, None]
        w0, w1, w2 = 1 - r1, r1 * (1 - r2), r1 * r2
        pts.append(w0 * a[t] + w1 * b[t] + w2 * c[t])
        if C is not None:
            cols.append((w0 * C[T[t, 0]] + w1 * C[T[t, 1]] + w2 * C[T[t, 2]]).astype(np.float32))
    return Cloud(np.concatenate(pts), None if C is None else np.concatenate(cols).astype(np.float32),
                 info={"format": fmt, "kind": "mesh", "vertices": len(V), "triangles": int(len(T)),
                       "surface_area": round(total, 3)})


def read_obj(path: Path, n: int) -> Cloud:
    V, C, F = [], [], []
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                p = line.split()
                V.append(p[1:4])
                if len(p) >= 7:
                    C.append(p[4:7])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                F.append(idx)
    if not V:
        raise FormatError("OBJ has no vertices")
    V = np.array(V, np.float64)
    Cn = np.array(C, np.float32) if len(C) == len(V) else None
    if Cn is not None and Cn.max() > 1:
        Cn /= 255.0
    nv = len(V)
    F = [[i - 1 if i > 0 else nv + i for i in f] for f in F]
    return sample_mesh(V, _triangulate(F), Cn, n, "obj")


def read_stl(path: Path, n: int) -> Cloud:
    raw = path.read_bytes()
    nt = struct.unpack_from("<I", raw, 80)[0] if len(raw) >= 84 else -1
    if len(raw) == 84 + 50 * nt:
        rec = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=nt, offset=84)
        V = rec["v"].reshape(-1, 3).astype(np.float64)
    else:
        txt = raw.decode("ascii", "replace").split()
        V = np.array([txt[k + 1: k + 4] for k, t in enumerate(txt) if t == "vertex"], np.float64)
    T = np.arange(len(V)).reshape(-1, 3)
    return sample_mesh(V, T, None, n, "stl")


_GL = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_GN = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_gltf(path: Path, n: int) -> Cloud:
    raw = path.read_bytes()
    bins: list[bytes] = []
    if raw[:4] == b"glTF":
        o, js = 12, None
        while o < len(raw):
            L, typ = struct.unpack_from("<I4s", raw, o)
            body = raw[o + 8: o + 8 + L]
            if typ == b"JSON":
                js = json.loads(body)
            elif typ == b"BIN\x00":
                bins.append(body)
            o += 8 + L
    else:
        js = json.loads(raw)
    used = set(js.get("extensionsRequired", []))
    if used & {"KHR_draco_mesh_compression", "EXT_meshopt_compression"}:
        raise FormatError("This glTF uses Draco/meshopt compression; re-export without compression")
    buffers = []
    for k, b in enumerate(js.get("buffers", [])):
        uri = b.get("uri")
        if uri is None:
            buffers.append(bins[0] if bins else b"")
        elif uri.startswith("data:"):
            import base64
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            buffers.append((path.parent / uri).read_bytes())

    def acc(i):
        a = js["accessors"][i]
        dt, comps = np.dtype(_GL[a["componentType"]]), _GN[a["type"]]
        if "bufferView" not in a:
            return np.zeros((a["count"], comps))
        bv = js["bufferViews"][a["bufferView"]]
        buf = buffers[bv["buffer"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride") or dt.itemsize * comps
        cnt = a["count"]
        if stride == dt.itemsize * comps:
            out = np.frombuffer(buf, dt, count=cnt * comps, offset=off).reshape(cnt, comps)
        else:
            u8 = np.frombuffer(buf, np.uint8, count=stride * (cnt - 1) + dt.itemsize * comps, offset=off)
            out = np.lib.stride_tricks.as_strided(u8, (cnt, dt.itemsize * comps), (stride, 1)).copy().view(dt).reshape(cnt, comps)
        out = out.astype(np.float64)
        if a.get("normalized") and dt.kind in "ui":
            out /= float(np.iinfo(dt).max)
        return out

    def local(node):
        if "matrix" in node:
            return np.array(node["matrix"], np.float64).reshape(4, 4).T
        M = np.eye(4)
        if "rotation" in node:
            x, y, z, w = node["rotation"]
            M[:3, :3] = _quat(w, x, y, z)
        if "scale" in node:
            M[:3, :3] = M[:3, :3] * np.array(node["scale"])
        if "translation" in node:
            M[:3, 3] = node["translation"]
        return M

    Vs, Ts, Cs, base = [], [], [], 0
    def visit(i, parent):
        nonlocal base
        node = js["nodes"][i]
        M = parent @ local(node)
        if "mesh" in node:
            for prim in js["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4 or "POSITION" not in prim["attributes"]:
                    continue
                V = acc(prim["attributes"]["POSITION"])
                V = V @ M[:3, :3].T + M[:3, 3]
                T = acc(prim["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in prim else np.arange(len(V)).reshape(-1, 3)
                col = prim["attributes"].get("COLOR_0")
                if col is not None:
                    C = acc(col)[:, :3]
                else:
                    mat = js.get("materials", [{}])[prim["material"]] if "material" in prim else {}
                    f = mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [0.7, 0.7, 0.7, 1])
                    C = np.tile(np.array(f[:3]) ** (1 / 2.2), (len(V), 1))  # linear -> sRGB
                Vs.append(V), Ts.append(T + base), Cs.append(C)
                base += len(V)
        for ch in node.get("children", []):
            visit(ch, M)

    scene = js.get("scenes", [{}])[js.get("scene", 0)] if js.get("scenes") else {"nodes": list(range(len(js.get("nodes", []))))}
    for r in scene.get("nodes", []):
        visit(r, np.eye(4))
    if not Vs:
        raise FormatError("glTF has no triangle meshes")
    return sample_mesh(np.concatenate(Vs), np.concatenate(Ts), np.concatenate(Cs).astype(np.float32), n, path.suffix[1:].lower())


# ---------------------------------------------------------------------------------------------- Gaussian splats
def _splat_cloud(P, rgb, alpha, fmt, min_alpha: float = 0.1) -> Cloud:
    keep = alpha >= min_alpha  # transparent "floaters" are not surfaces
    return Cloud(np.asarray(P, np.float64)[keep], np.asarray(rgb, np.float32)[keep],
                 info={"format": fmt, "kind": "splat", "splats": int(len(P)), "dropped_transparent": int((~keep).sum())})


def read_splat(path: Path) -> Cloud:
    """antimatter15 .splat: 32 bytes per splat (pos f32x3, scale f32x3, rgba u8x4, rot u8x4)."""
    raw = path.read_bytes()
    if len(raw) % 32:
        raise FormatError(".splat size is not a multiple of 32 bytes")
    a = np.frombuffer(raw, np.dtype([("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)]))
    return _splat_cloud(a["p"], a["c"][:, :3] / 255.0, a["c"][:, 3] / 255.0, "splat")


def read_spz(path: Path) -> Cloud:
    """Niantic .spz (gzip): versions 1-3; positions, opacity and colour are read."""
    raw = gzip.decompress(path.read_bytes())
    magic, ver, n, _sh, frac, _flags = struct.unpack_from("<IIIBBB", raw, 0)
    if magic != 0x5053474E:
        raise FormatError("not an SPZ file")
    if ver not in (1, 2, 3):
        raise FormatError(f"SPZ version {ver} not supported (export .ply instead)")
    o = 16
    if ver == 1:
        P = np.frombuffer(raw, "<f2", count=3 * n, offset=o).reshape(n, 3).astype(np.float64)
        o += 6 * n
    else:
        b = np.frombuffer(raw, np.uint8, count=9 * n, offset=o).reshape(n, 3, 3).astype(np.int32)
        v = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
        v = np.where(v & 0x800000, v - (1 << 24), v)
        P = v.astype(np.float64) / (1 << frac)
        o += 9 * n
    alpha = np.frombuffer(raw, np.uint8, count=n, offset=o) / 255.0
    o += n
    c = np.frombuffer(raw, np.uint8, count=3 * n, offset=o).reshape(n, 3) / 255.0
    rgb = np.clip(0.5 + SH_C0 * ((c - 0.5) / 0.15), 0, 1)
    return _splat_cloud(P, rgb, alpha, "spz")
