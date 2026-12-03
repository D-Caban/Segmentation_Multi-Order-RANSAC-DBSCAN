"""Any-format pipeline: mesh room -> scene graph, units / colour handling, and the VoxelMind app server."""

import json
import threading
import time
import urllib.request

import numpy as np

from seg3d.formats import Cloud, load_any
from seg3d.scene import build_scene
from seg3d.scene.render import process_cloud


def _room_obj(path):
    def box(x0, y0, z0, x1, y1, z1):
        V = [[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
        return V, [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    parts = [box(0, 0, -0.1, 8, 6, 0), box(0, 0, 0, 8, 0.15, 2.8), box(0, 5.85, 0, 8, 6, 2.8), box(0, 0, 0, 0.15, 6, 2.8),
             box(7.85, 0, 0, 8, 2.5, 2.8), box(7.85, 3.5, 0, 8, 6, 2.8), box(7.85, 2.5, 2.1, 8, 3.5, 2.8),
             box(2, 2, 0.72, 4, 3, 0.76)] + [box(x, y, 0, x + 0.07, y + 0.07, 0.72) for x in (2.05, 3.88) for y in (2.05, 2.88)] \
        + [box(5.6, 4.3, 0, 6.4, 5.2, 1.6)]
    lines, base = [], 0
    for V, F in parts:
        lines += [f"v {x} {y} {z}" for x, y, z in V]
        lines += ["f " + " ".join(str(base + i + 1) for i in f) for f in F]
        base += len(V)
    path.write_text("\n".join(lines))


def test_mesh_room_has_table_cabinet_one_door(tmp_path):
    f = tmp_path / "room.obj"
    _room_obj(f)
    c = load_any(f, mesh_points=600_000)
    scene, _ = build_scene(c.points, include_voxels=False)
    classes = sorted(o["class"] for o in scene["objects"])
    assert "table" in classes and "furniture" in classes and "column" not in classes
    table = next(o for o in scene["objects"] if o["class"] == "table")
    assert abs(table["dims"]["length"] - 2.0) < 0.15 and abs(table["dims"]["height"] - 0.76) < 0.12
    assert len(scene["doors"]) == 1 and abs(scene["doors"][0]["width"] - 1.0) < 0.15


def test_units_and_colour(tmp_path):
    from seg3d.scene.synth import make_warehouse

    xyz, *_ = make_warehouse(7, 0.7, density=1.5)
    rgb = np.tile(np.array([[0.2, 0.4, 0.8]], np.float32), (len(xyz), 1))
    sc_m, vox_m = process_cloud(Cloud(xyz.astype(float), info={"format": "t"}))
    sc_mm, vox_mm = process_cloud(Cloud(xyz.astype(float) * 1000 + 5e6, rgb, info={"format": "t"}))  # mm, georeferenced
    assert sc_mm["source"]["units_in_file"] == "mm" and sc_mm["counts"] == sc_m["counts"]
    assert abs(sc_mm["envelope"]["footprint"][0] - sc_m["envelope"]["footprint"][0]) < 0.5  # feet
    assert vox_mm["colour_source"].startswith("scan")
    import base64
    cols = np.frombuffer(base64.b64decode(vox_mm["rgb"]), np.uint8).reshape(-1, 3).astype(int)
    assert np.abs(np.median(cols, 0) - [51, 102, 204]).max() <= 12


def test_app_upload_roundtrip(tmp_path):
    from http.server import ThreadingHTTPServer

    from seg3d import app

    f = tmp_path / "room.obj"
    _room_obj(f)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        health = json.load(urllib.request.urlopen(base + "/api/health"))
        assert health["app"] == "voxelmind" and ".e57" in health["formats"]
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "function makeTools" in page and "/*__TOOLS__*/" not in page
        req = urllib.request.Request(base + "/api/upload?name=room.obj&units=m", data=f.read_bytes(), method="POST")
        jid = json.load(urllib.request.urlopen(req))["job"]
        for _ in range(240):
            j = json.load(urllib.request.urlopen(f"{base}/api/jobs/{jid}"))
            if j["status"] in ("done", "failed"):
                break
            time.sleep(0.25)
        assert j["status"] == "done", j
        sc = json.load(urllib.request.urlopen(f"{base}/api/jobs/{jid}/scene.json"))
        assert sc["meta"]["units"] == "ft" and sc["source"]["kind"] == "mesh"
        bad = urllib.request.Request(base + "/api/upload?name=x.rcp", data=b"x", method="POST")
        try:
            urllib.request.urlopen(bad)
            raise AssertionError("expected 400")
        except urllib.error.HTTPError as e:
            assert e.code == 400 and "E57" in json.load(e)["error"]
    finally:
        srv.shutdown()
