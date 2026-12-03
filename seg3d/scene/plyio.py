"""Minimal PLY vertex reader/writer (xyz only) so the scene layer needs no Open3D / plyfile."""

from __future__ import annotations

from pathlib import Path

import numpy as np

_T = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
      "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
      "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def read_ply_xyz(path: str | Path) -> np.ndarray:
    """Read x, y, z of the vertex element (binary little/big endian or ascii)."""
    with open(path, "rb") as fh:
        if fh.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY file")
        fmt, props, count, in_vertex, before = None, [], 0, False, 0
        while True:
            line = fh.readline()
            if not line:
                raise ValueError("unexpected end of PLY header")
            parts = line.decode("ascii", "replace").split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    count = int(parts[2])
                elif count == 0:
                    before += 1
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError("list properties on vertex are not supported")
                props.append((parts[2], _T[parts[1]]))
            elif parts[0] == "end_header":
                break
        if before:
            raise ValueError("vertex must be the first PLY element")
        names = [p[0] for p in props]
        if fmt == "ascii":
            data = np.loadtxt(fh, max_rows=count, ndmin=2)
            return data[:, [names.index(c) for c in "xyz"]].astype(np.float64)
        end = "<" if fmt == "binary_little_endian" else ">"
        dt = np.dtype([(n, end + t) for n, t in props])
        arr = np.frombuffer(fh.read(dt.itemsize * count), dtype=dt, count=count)
        return np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)


def write_ply_xyz(path: str | Path, pts: np.ndarray) -> None:
    pts = np.asarray(pts, dtype="<f4")
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
    with open(path, "wb") as fh:
        fh.write(head.encode("ascii"))
        fh.write(pts.tobytes())
