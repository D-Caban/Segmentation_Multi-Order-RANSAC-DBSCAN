"""Round-trip tests for seg3d.formats: each test writes a file in the format's own layout and reads it back."""

import gzip
import json
import struct

import numpy as np
import pytest

from seg3d.formats import FormatError, _unpack_bits, load_any, read_e57, thin, write_ply, Cloud

rng = np.random.default_rng(1)
P = rng.uniform(-5, 5, (5000, 3))
RGB = rng.integers(0, 256, (5000, 3))


# ----------------------------------------------------------------------------- E57 writer (test-only)
def _pack_bits(v: np.ndarray, bits: int) -> bytes:
    if bits == 0:
        return b""
    b = ((v[:, None] >> np.arange(bits)) & 1).astype(np.uint8).ravel()
    return np.packbits(b, bitorder="little").tobytes()


def write_e57(path, scans, page=1024, packet_records=700):
    """scans: list of dict(points, rgb, quat (w,x,y,z), trans). Cartesian as ScaledInteger (0.1 mm), Z float."""
    data = 1020
    logical = bytearray(48)  # header placeholder
    phys = lambda L: (L // data) * page + L % data  # noqa: E731
    xml_scans = []
    for s in scans:
        p = s["points"]
        q = np.round(p / 1e-4).astype(np.int64)
        lo, hi = q.min(0), q.max(0)
        bits = [int(h - l).bit_length() for l, h in zip(lo, hi)]
        # each field is one continuous bytestream, split across packets (as libE57 writes it)
        full = [_pack_bits(q[:, 0] - lo[0], bits[0]), _pack_bits(q[:, 1] - lo[1], bits[1]),
                p[:, 2].astype("<f8").tobytes(),
                _pack_bits(s["rgb"][:, 0], 8), _pack_bits(s["rgb"][:, 1], 8), _pack_bits(s["rgb"][:, 2], 8)]
        npk = -(-len(p) // packet_records)
        streams_per_packet = [[b[len(b) * k // npk: len(b) * (k + 1) // npk] for b in full] for k in range(npk)]
        # section header at a 4-byte aligned logical position
        while len(logical) % 4:
            logical.append(0)
        sec = len(logical)
        logical += b"\0" * 32
        data_start = len(logical)
        for bufs in streams_per_packet:
            body = struct.pack(f"<BBHH{len(bufs)}H", 1, 0, 0, len(bufs), *map(len, bufs)) + b"".join(bufs)
            body += b"\0" * (-len(body) % 4)
            body = body[:2] + struct.pack("<H", len(body) - 1) + body[4:]
            logical += body
        sec_len = len(logical) - sec
        logical[sec: sec + 32] = struct.pack("<B7xQQQ", 1, sec_len, phys(data_start), 0)
        w, x, y, z = s["quat"]
        tx, ty, tz = s["trans"]
        xml_scans.append(f"""<vectorChild type="Structure"><name type="String"><![CDATA[scan]]></name>
<pose type="Structure"><rotation type="Structure"><w type="Float">{w}</w><x type="Float">{x}</x><y type="Float">{y}</y><z type="Float">{z}</z></rotation>
<translation type="Structure"><x type="Float">{tx}</x><y type="Float">{ty}</y><z type="Float">{tz}</z></translation></pose>
<colorLimits type="Structure"><colorRedMinimum type="Integer">0</colorRedMinimum><colorRedMaximum type="Integer">255</colorRedMaximum>
<colorGreenMinimum type="Integer">0</colorGreenMinimum><colorGreenMaximum type="Integer">255</colorGreenMaximum>
<colorBlueMinimum type="Integer">0</colorBlueMinimum><colorBlueMaximum type="Integer">255</colorBlueMaximum></colorLimits>
<points type="CompressedVector" fileOffset="{phys(sec)}" recordCount="{len(p)}"><prototype type="Structure">
<cartesianX type="ScaledInteger" minimum="{lo[0]}" maximum="{hi[0]}" scale="0.0001" offset="0"/>
<cartesianY type="ScaledInteger" minimum="{lo[1]}" maximum="{hi[1]}" scale="0.0001" offset="0"/>
<cartesianZ type="Float" precision="double"/>
<colorRed type="Integer" minimum="0" maximum="255"/><colorGreen type="Integer" minimum="0" maximum="255"/><colorBlue type="Integer" minimum="0" maximum="255"/>
</prototype><codecs type="Vector" allowHeterogeneousChildren="1"></codecs></points></vectorChild>""")
    xml = ('<?xml version="1.0" encoding="UTF-8"?><e57Root type="Structure" xmlns="http://www.astm.org/COMMITTEE/E57/2010-e57-v1.0">'
           '<formatName type="String"><![CDATA[ASTM E57 3D Imaging Data File]]></formatName>'
           f'<data3D type="Vector" allowHeterogeneousChildren="1">{"".join(xml_scans)}</data3D>'
           '<images2D type="Vector" allowHeterogeneousChildren="1"/></e57Root>').encode()
    xml_at = len(logical)
    logical += xml
    logical += b"\0" * (-len(logical) % data)
    total_phys = len(logical) // data * page
    logical[:48] = b"ASTM-E57" + struct.pack("<IIQQQQ", 1, 0, total_phys, phys(xml_at), len(xml), page)
    out = bytearray()
    for k in range(0, len(logical), data):
        out += logical[k: k + data] + b"\xAB\xCD\xEF\x01"  # CRC bytes (not checked by the reader)
    path.write_bytes(bytes(out))


def test_unpack_bits_roundtrip():
    for bits in (1, 3, 7, 8, 13, 21, 33):
        v = rng.integers(0, 2 ** bits, 1001, dtype=np.int64)
        assert np.array_equal(_unpack_bits(_pack_bits(v, bits), bits, len(v)), v)


def test_e57_multiscan_pose_colour(tmp_path):
    f = tmp_path / "scan.e57"
    a, b = P[:3000], P[3000:]
    th = np.pi / 2  # 90 deg about z: (x, y) -> (-y, x)
    write_e57(f, [dict(points=a, rgb=RGB[:3000], quat=(1, 0, 0, 0), trans=(0, 0, 0)),
                  dict(points=b, rgb=RGB[3000:], quat=(np.cos(th / 2), 0, 0, np.sin(th / 2)), trans=(10, 0, 1))])
    c = read_e57(f)
    assert len(c) == 5000 and c.info["scans"] == 2
    assert np.allclose(c.points[:3000], a, atol=1e-4)
    exp = np.stack([-b[:, 1] + 10, b[:, 0], b[:, 2] + 1], 1)
    assert np.allclose(c.points[3000:], exp, atol=1e-4)
    assert np.allclose(c.colors * 255, RGB, atol=0.01)


# ----------------------------------------------------------------------------- LAS
def write_las(path, pts, rgb, fmt=2, minor=2):
    rec = {2: 26, 7: 36}[fmt]
    hsize = 375 if minor == 4 else 227
    scale, off = np.array([0.001] * 3), pts.min(0)
    q = np.round((pts - off) / scale).astype("<i4")
    h = bytearray(hsize)
    h[:4] = b"LASF"
    h[24], h[25] = 1, minor
    struct.pack_into("<H", h, 94, hsize)
    struct.pack_into("<I", h, 96, hsize)
    h[104] = fmt
    struct.pack_into("<H", h, 105, rec)
    struct.pack_into("<I", h, 107, 0 if minor == 4 else len(pts))
    struct.pack_into("<3d", h, 131, *scale)
    struct.pack_into("<3d", h, 155, *off)
    if minor == 4:
        struct.pack_into("<Q", h, 247, len(pts))
    a = np.zeros((len(pts), rec), np.uint8)
    a[:, :12] = q.view(np.uint8).reshape(-1, 12)
    a[:, 12:14] = np.full(len(pts), 1000, "<u2").view(np.uint8).reshape(-1, 2)
    ro = 20 if fmt == 2 else 30
    a[:, ro:ro + 6] = (rgb.astype("<u2") * 257).view(np.uint8).reshape(-1, 6)
    if fmt == 2:
        a[:, 15] = 6
    else:
        a[:, 16] = 6
    path.write_bytes(bytes(h) + a.tobytes())


@pytest.mark.parametrize("fmt,minor", [(2, 2), (7, 4)])
def test_las(tmp_path, fmt, minor):
    f = tmp_path / "a.las"
    write_las(f, P, RGB, fmt, minor)
    c = load_any(f)
    assert np.allclose(c.points, P, atol=1e-3)
    assert np.allclose(c.colors * 255, RGB, atol=0.6)
    assert (c.classification == 6).all()


def test_laz_without_laspy_says_how(tmp_path):
    f = tmp_path / "a.laz"
    write_las(f, P[:10], RGB[:10])
    try:
        import laspy  # noqa: F401
        pytest.skip("laspy installed")
    except ImportError:
        with pytest.raises(FormatError, match="laspy"):
            load_any(f)


# ----------------------------------------------------------------------------- PLY / PCD / text
def test_ply_points_roundtrip(tmp_path):
    f = tmp_path / "a.ply"
    write_ply(f, Cloud(P, RGB / 255.0, info={"format": "test"}))
    c = load_any(f)
    assert np.allclose(c.points, P, atol=1e-5) and np.allclose(c.colors * 255, RGB, atol=0.5)


def test_ply_mesh_binary_and_ascii(tmp_path):
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    head = "ply\nformat {}\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n"
    fb = tmp_path / "b.ply"
    fb.write_bytes(head.format("binary_little_endian 1.0").encode() + V.astype("<f4").tobytes()
                   + struct.pack("<B4i", 4, 0, 1, 2, 3))
    fa = tmp_path / "a.ply"
    fa.write_text(head.format("ascii 1.0") + "\n".join(" ".join(map(str, v)) for v in V) + "\n4 0 1 2 3\n")
    for f in (fa, fb):
        c = load_any(f, mesh_points=2000)
        assert c.info["kind"] == "mesh" and c.info["triangles"] == 2 and len(c) == 2000
        assert (c.points[:, :2] >= -1e-9).all() and (c.points[:, :2] <= 1 + 1e-9).all() and np.allclose(c.points[:, 2], 0)


def test_gaussian_ply_drops_floaters(tmp_path):
    n = 100
    props = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "rot_0"]
    a = np.zeros((n, len(props)), "<f4")
    a[:, :3] = P[:n]
    a[:, 6] = np.where(np.arange(n) < 80, 3.0, -5.0)  # 80 opaque, 20 transparent
    f = tmp_path / "g.ply"
    f.write_bytes(("ply\nformat binary_little_endian 1.0\nelement vertex 100\n" + "".join(f"property float {p}\n" for p in props)
                   + "end_header\n").encode() + a.tobytes())
    c = load_any(f)
    assert c.info["kind"] == "splat" and len(c) == 80 and c.info["dropped_transparent"] == 20
    assert np.allclose(c.colors, 0.5)


def test_pcd_ascii_binary_compressed(tmp_path):
    rgbf = ((RGB[:, 0].astype(np.uint32) << 16) | (RGB[:, 1].astype(np.uint32) << 8) | RGB[:, 2].astype(np.uint32)).view("<f4")
    hdr = "VERSION .7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {n}\nHEIGHT 1\nPOINTS {n}\nDATA {m}\n"
    n = len(P)
    fb = tmp_path / "b.pcd"
    a = np.empty(n, [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
    a["x"], a["y"], a["z"], a["rgb"] = P[:, 0], P[:, 1], P[:, 2], rgbf
    fb.write_bytes(hdr.format(n=n, m="binary").encode() + a.tobytes())
    # binary_compressed with an all-literal LZF stream (valid LZF)
    cols = b"".join(a[k].tobytes() for k in ("x", "y", "z", "rgb"))
    lz = bytearray()
    for k in range(0, len(cols), 32):
        chunk = cols[k: k + 32]
        lz += bytes([len(chunk) - 1]) + chunk
    fc = tmp_path / "c.pcd"
    fc.write_bytes(hdr.format(n=n, m="binary_compressed").encode() + struct.pack("<II", len(lz), len(cols)) + bytes(lz))
    for f in (fb, fc):
        c = load_any(f)
        assert np.allclose(c.points, P, atol=1e-5) and np.allclose(c.colors * 255, RGB, atol=0.5)


def test_pts_and_csv(tmp_path):
    f = tmp_path / "a.pts"
    f.write_text(f"{len(P)}\n" + "\n".join(f"{x:.4f} {y:.4f} {z:.4f} -1200 {r} {g} {b}" for (x, y, z), (r, g, b) in zip(P, RGB)))
    c = load_any(f)
    assert np.allclose(c.points, P, atol=1e-3) and np.allclose(c.colors * 255, RGB, atol=0.5)
    g = tmp_path / "a.csv"
    g.write_text("x,y,z\n" + "\n".join(f"{x},{y},{z}" for x, y, z in P[:50]))
    assert np.allclose(load_any(g).points, P[:50])


# ----------------------------------------------------------------------------- meshes
def test_obj_stl_glb(tmp_path):
    V = np.array([[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]], float)
    o = tmp_path / "a.obj"
    o.write_text("".join(f"v {x} {y} {z} 1 0 0\n" for x, y, z in V) + "f 1/1/1 2/2/2 3/3/3 4/4/4\n")
    c = load_any(o, mesh_points=1000)
    assert c.info["triangles"] == 2 and np.allclose(c.colors, [1, 0, 0]) and abs(c.info["surface_area"] - 2) < 1e-9
    s = tmp_path / "a.stl"
    tri = np.array([[V[0], V[1], V[2]], [V[0], V[2], V[3]]], "<f4")
    rec = b"".join(b"\0" * 12 + t.tobytes() + b"\0\0" for t in tri)
    s.write_bytes(b"\0" * 80 + struct.pack("<I", 2) + rec)
    assert load_any(s, mesh_points=500).info["triangles"] == 2
    # glb: one node translated by +5 in z
    vb, ib = V.astype("<f4").tobytes(), np.array([0, 1, 2, 0, 2, 3], "<u2").tobytes()
    blob = vb + ib + b"\0" * (-len(vb + ib) % 4)
    js = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "translation": [0, 0, 5]}],
          "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
          "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                        {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"}],
          "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(vb)}, {"buffer": 0, "byteOffset": len(vb), "byteLength": len(ib)}],
          "buffers": [{"byteLength": len(blob)}]}
    j = json.dumps(js).encode()
    j += b" " * (-len(j) % 4)
    g = tmp_path / "a.glb"
    g.write_bytes(b"glTF" + struct.pack("<II", 2, 12 + 8 + len(j) + 8 + len(blob)) + struct.pack("<I4s", len(j), b"JSON") + j
                  + struct.pack("<I4s", len(blob), b"BIN\0") + blob)
    c = load_any(g, mesh_points=800)
    assert c.info["triangles"] == 2 and np.allclose(c.points[:, 2], 5)


# ----------------------------------------------------------------------------- splats
def test_splat_and_spz(tmp_path):
    n = 200
    a = np.zeros(n, [("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    a["p"] = P[:n]
    a["c"][:, :3] = RGB[:n]
    a["c"][:, 3] = np.where(np.arange(n) < 150, 255, 5)
    f = tmp_path / "a.splat"
    f.write_bytes(a.tobytes())
    c = load_any(f)
    assert len(c) == 150 and np.allclose(c.colors * 255, RGB[:150], atol=0.5)
    frac = 12
    q = np.round(P[:n] * (1 << frac)).astype(np.int32) & 0xFFFFFF
    pos = np.stack([q & 255, (q >> 8) & 255, (q >> 16) & 255], -1).astype(np.uint8)
    body = struct.pack("<IIIBBBB", 0x5053474E, 2, n, 0, frac, 0, 0) + pos.tobytes() + np.full(n, 255, np.uint8).tobytes() \
        + np.full((n, 3), 128, np.uint8).tobytes() + np.zeros((n, 3), np.uint8).tobytes() + np.zeros((n, 3), np.uint8).tobytes()
    g = tmp_path / "a.spz"
    g.write_bytes(gzip.compress(body))
    c = load_any(g)
    assert len(c) == n and np.allclose(c.points, P[:n], atol=1 / (1 << frac))


def test_unsupported_and_thin(tmp_path):
    for ext in (".rcp", ".rcs", ".fbx", ".ksplat"):
        f = tmp_path / ("x" + ext)
        f.write_bytes(b"x")
        with pytest.raises(FormatError, match="Export|export"):
            load_any(f)
    c = thin(Cloud(rng.uniform(0, 10, (200_000, 3))), 20_000)
    assert 5_000 < len(c) <= 20_000
