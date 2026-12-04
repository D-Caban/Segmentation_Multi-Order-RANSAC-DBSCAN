"""VoxelMind app: upload a scan, get the voxel model, scene graph and Ask panel in the browser.

    seg3d serve                      # http://127.0.0.1:8765
    seg3d serve --host 0.0.0.0       # on a network (put it behind HTTPS + auth for real use)

Standard library HTTP server + numpy/scipy; no web framework. Endpoints:
    GET  /                          the VoxelMind page
    GET  /api/health                formats, limits, whether Claude is configured
    POST /api/upload?name=&units=   raw file body -> {"job": id}
    POST /api/sample                synthetic warehouse job (no upload needed)
    GET  /api/jobs/<id>             {"status": queued|running|done|failed, "stage", "error", "source"}
    GET  /api/jobs/<id>/scene.json  imperial scene graph      (gzip when accepted)
    GET  /api/jobs/<id>/voxels.json voxel model for the viewer (gzip when accepted)
    POST /api/claude                Messages API relay for the page's tool loop (needs ANTHROPIC_API_KEY)

Env: VOXELMIND_MAX_UPLOAD_MB (default 4096), VOXELMIND_MAX_POINTS (5000000), VOXELMIND_WORKERS (1),
     VOXELMIND_JOB_TTL_H (6), ANTHROPIC_API_KEY, VOXELMIND_MODEL (claude-sonnet-5-5).
"""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

WEB = Path(__file__).parent / "web"
MAX_UPLOAD = int(os.environ.get("VOXELMIND_MAX_UPLOAD_MB", "4096")) * 1024 * 1024
MAX_POINTS = int(os.environ.get("VOXELMIND_MAX_POINTS", "5000000"))
TTL = float(os.environ.get("VOXELMIND_JOB_TTL_H", "6")) * 3600
SLOTS = threading.BoundedSemaphore(int(os.environ.get("VOXELMIND_WORKERS", "1")))
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()
ROOT = Path(tempfile.mkdtemp(prefix="voxelmind-"))


def page_html() -> bytes:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    tools = (WEB / "tools.js").read_text(encoding="utf-8")
    return html.replace("/*__TOOLS__*/", tools).encode("utf-8")


def _cleanup() -> None:
    now = time.time()
    with LOCK:
        for jid in [j for j, v in JOBS.items() if now - v["created"] > TTL]:
            shutil.rmtree(ROOT / jid, ignore_errors=True)
            JOBS.pop(jid, None)


def _set(jid: str, **kw) -> None:
    with LOCK:
        JOBS[jid].update(kw)


def _worker(jid: str, path: Path | None, units: str, sample: bool) -> None:
    from .formats import load_any
    from .scene.render import process_cloud

    _set(jid, status="queued", stage="waiting for a free worker")
    with SLOTS:
        _set(jid, status="running", stage="reading file", started=time.time())
        try:
            if sample:
                sc, vox = _sample_scene(lambda s: _set(jid, stage=s))
            else:
                cloud = load_any(path, max_points=MAX_POINTS)
                _set(jid, source=dict(cloud.info))
                sc, vox = process_cloud(cloud, name=JOBS[jid]["name"], units=units, progress=lambda s: _set(jid, stage=s))
            _set(jid, stage="packing")
            out = ROOT / jid
            for name, obj in (("scene.json", sc), ("voxels.json", vox)):
                raw = json.dumps(obj, separators=(",", ":")).encode()
                (out / name).write_bytes(raw)
                (out / (name + ".gz")).write_bytes(gzip.compress(raw, 5))
            if path is not None:
                path.unlink(missing_ok=True)  # the upload is not kept once processed
            _set(jid, status="done", stage=None, finished=time.time(), source=sc.get("source", {}),
                 counts=sc.get("counts"), voxels=vox["n"])
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            _set(jid, status="failed", stage=None, error=str(exc) or exc.__class__.__name__)


def _sample_scene(progress):
    import numpy as np

    from .scene import build_scene
    from .scene.render import to_imperial, voxel_payload
    from .scene.synth import make_warehouse

    progress("generating sample scan")
    xyz, _, _, gt = make_warehouse(7, 0.7, density=4.0)
    progress("scene graph")
    scene, lab = build_scene(xyz, include_voxels=False, name="Sample warehouse (synthetic scan)")
    progress("voxel model")
    vox = voxel_payload(xyz @ np.array(scene["frame"]["rotation_to_zup"]).T, lab, scene, vs=0.1)
    sc = to_imperial(scene)
    racks = sorted([o for o in scene["objects"] if "rack" in o], key=lambda o: o["centroid"][1])
    sc["validation"] = {"note": "Ground truth exists only because this scan is synthetic.",
                        "racks": [{"id": o["id"], "pred": o["rack"]["slots_occupied"], "truth": g["occupied"],
                                   "slots": o["rack"]["slots_total"]} for o, g in zip(racks, gt["racks"])],
                        "counts": {"columns": [scene["counts"].get("column", 0), gt["columns"]],
                                   "forklifts": [scene["counts"].get("forklift", 0), gt["forklifts"]],
                                   "floor_pallets": [scene["counts"].get("pallet", 0), gt["pallets"]],
                                   "dock_doors": [len(scene["doors"]), len(gt["doors"])]}}
    if "mep" in gt:
        from .scene.mep import validate_mep
        sc["validation"]["mep"] = validate_mep(scene, gt["mep"])
    sc["source"] = {"format": "synthetic", "kind": "points", "points": int(len(xyz))}
    return sc, vox


def _new_job(name: str) -> str:
    jid = uuid.uuid4().hex[:12]
    (ROOT / jid).mkdir(parents=True)
    with LOCK:
        JOBS[jid] = {"id": jid, "name": name, "status": "uploading", "stage": "uploading", "created": time.time()}
    return jid


class Handler(BaseHTTPRequestHandler):
    server_version = "VoxelMind/0.4"

    def log_message(self, fmt, *args):  # quieter: one line per request
        print("%s %s" % (self.command, self.path.split("?")[0]), flush=True)

    # ------------------------------------------------------------------ helpers
    def _send(self, code: int, body: bytes, ctype: str = "application/json", extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode())

    def _job(self, jid: str):
        with LOCK:
            j = JOBS.get(jid)
            return dict(j) if j else None

    # ------------------------------------------------------------------ GET
    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        p = u.path
        if p in ("/", "/index.html"):
            return self._send(200, page_html(), "text/html; charset=utf-8",
                              {"Content-Security-Policy": "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdnjs.cloudflare.com https://cdn.jsdelivr.net; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; img-src 'self' data: blob:; connect-src 'self'"})
        if p == "/api/health":
            from .formats import SUPPORTED, UNSUPPORTED
            return self._json(200, {"app": "voxelmind", "formats": SUPPORTED, "unsupported": UNSUPPORTED,
                                    "max_upload_mb": MAX_UPLOAD // 1048576, "max_points": MAX_POINTS,
                                    "claude": bool(os.environ.get("ANTHROPIC_API_KEY"))})
        m = re.fullmatch(r"/api/jobs/([0-9a-f]{12})(?:/(scene|voxels)\.json)?", p)
        if m:
            j = self._job(m.group(1))
            if not j:
                return self._json(404, {"error": "unknown or expired job"})
            if not m.group(2):
                return self._json(200, j)
            if j["status"] != "done":
                return self._json(409, {"error": f"job is {j['status']}"})
            f = ROOT / m.group(1) / f"{m.group(2)}.json"
            raw_len = f.stat().st_size
            if "gzip" in self.headers.get("Accept-Encoding", ""):
                return self._send(200, (f.parent / (f.name + ".gz")).read_bytes(), "application/json",
                                  {"Content-Encoding": "gzip", "X-Raw-Length": str(raw_len)})
            return self._send(200, f.read_bytes(), "application/json", {"X-Raw-Length": str(raw_len)})
        self._json(404, {"error": "not found"})

    # ------------------------------------------------------------------ POST
    def do_POST(self):  # noqa: N802
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        _cleanup()
        if u.path == "/api/sample":
            jid = _new_job("Sample warehouse")
            threading.Thread(target=_worker, args=(jid, None, "m", True), daemon=True).start()
            return self._json(200, {"job": jid})
        if u.path == "/api/upload":
            return self._upload(q)
        if u.path == "/api/claude":
            return self._claude()
        self._json(404, {"error": "not found"})

    def _upload(self, q: dict) -> None:
        from .formats import SUPPORTED, UNSUPPORTED

        name = re.sub(r"[^\w.\- ()]", "_", q.get("name", "upload"))[:120] or "upload"
        ext = Path(name).suffix.lower()
        if ext in UNSUPPORTED:
            return self._json(400, {"error": f"{ext} is not supported. {UNSUPPORTED[ext]}"})
        if ext not in SUPPORTED:
            return self._json(400, {"error": f"Unsupported file type '{ext or name}'. Upload one of: {' '.join(SUPPORTED)}"})
        units = q.get("units", "auto")
        from .scene.render import UNITS
        if units != "auto" and units not in UNITS:
            return self._json(400, {"error": "bad units"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            return self._json(411, {"error": "Content-Length required"})
        if length > MAX_UPLOAD:
            return self._json(413, {"error": f"File is larger than {MAX_UPLOAD // 1048576} MB"})
        jid = _new_job(name)
        dest = ROOT / jid / f"source{ext}"
        left = length
        with open(dest, "wb") as fh:
            while left > 0:
                chunk = self.rfile.read(min(8 << 20, left))
                if not chunk:
                    break
                fh.write(chunk)
                left -= len(chunk)
        if left:
            shutil.rmtree(ROOT / jid, ignore_errors=True)
            with LOCK:
                JOBS.pop(jid, None)
            return self._json(400, {"error": "upload was cut off"})
        if ext == ".gltf":
            _set(jid, note="A .gltf that references separate .bin or texture files needs them embedded; .glb is safer.")
        threading.Thread(target=_worker, args=(jid, dest, units, False), daemon=True).start()
        self._json(200, {"job": jid})

    def _claude(self) -> None:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            return self._json(503, {"error": {"type": "offline", "message": "ANTHROPIC_API_KEY is not set on the server"}})
        length = int(self.headers.get("Content-Length", "0") or 0)
        if not 0 < length <= 400_000:
            return self._json(413, {"error": {"type": "too_large"}})
        req = json.loads(self.rfile.read(length))
        body = {"model": os.environ.get("VOXELMIND_MODEL", "claude-sonnet-5-5"), "max_tokens": 1024,
                "system": str(req.get("system", ""))[:20000], "messages": req.get("messages", [])[-24:],
                "tools": req.get("tools", [])[:32]}
        r = urllib.request.Request("https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(), method="POST",
                                   headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=120) as resp:
                return self._send(200, resp.read())
        except urllib.error.HTTPError as e:
            return self._send(e.code, e.read())
        except Exception as e:  # noqa: BLE001
            return self._json(502, {"error": {"type": "unreachable", "message": str(e)}})


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    httpd = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{port}/"
    print(f"VoxelMind running at {url}  (Ctrl+C to stop; uploads are processed in {ROOT})", flush=True)
    if open_browser:
        import webbrowser
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(ROOT, ignore_errors=True)
