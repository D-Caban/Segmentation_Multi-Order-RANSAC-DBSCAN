"""Gravity (up-axis) detection so floor / ceiling / height logic works for any scan.

Scans and splats arrive Z-up (survey, LAS), Y-up (COLMAP / Graphdeco / many
phone apps) or tilted. Semantics and the scene graph assume +Z is up, so we
detect the up vector and rotate a copy of the points into a Z-up frame.
Exported geometry keeps the original coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

AXES = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1],
        "-x": [-1, 0, 0], "-y": [0, -1, 0], "-z": [0, 0, -1]}


@dataclass
class UpAxis:
    up: np.ndarray          # unit up vector in the original frame
    rotation: np.ndarray    # 3x3, maps original -> Z-up:  p_zup = rotation @ p
    source: str             # "forced" | "floor-plane" | "extent"

    def to_zup(self, pts: np.ndarray) -> np.ndarray:
        return np.asarray(pts, dtype=np.float64) @ self.rotation.T

    def from_zup(self, pts: np.ndarray) -> np.ndarray:
        return np.asarray(pts, dtype=np.float64) @ self.rotation

    def to_dict(self) -> dict:
        return {"up": [round(float(v), 6) for v in self.up],
                "rotation_to_zup": [[round(float(v), 9) for v in r] for r in self.rotation],
                "source": self.source}


def rotation_to_z(up: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector `up` onto +Z (Rodrigues)."""
    u = np.asarray(up, dtype=np.float64)
    u = u / max(np.linalg.norm(u), 1e-12)
    z = np.array([0.0, 0.0, 1.0])
    c = float(u @ z)
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])  # 180° about X
    v = np.cross(u, z)
    s = np.linalg.norm(v)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)


def _orient_up(normal: np.ndarray, points: np.ndarray, offset: float | None) -> np.ndarray:
    """Point the normal to the side of the plane where most of the scene lies (above the floor)."""
    n = normal / max(np.linalg.norm(normal), 1e-12)
    if offset is None:
        offset = -float(n @ np.median(points, axis=0))
    side = points @ n + offset
    return n if np.median(side) >= 0 else -n


def detect_up_axis(
    points: np.ndarray,
    planes: list[tuple[np.ndarray, float, int]] | None = None,
    *,
    force: str | None = None,
) -> UpAxis:
    """Detect the up vector.

    planes: optional (normal, offset, inlier_count) for large RANSAC planes.
    The floor is taken as the biggest plane whose normal lies within 30° of a
    principal "thin" direction of the scene; failing that, the axis-aligned
    face with the largest area (same rule the web viewer uses).
    force: "auto" / None, or one of x, y, z, -x, -y, -z.
    """
    pts = np.asarray(points, dtype=np.float64)
    if force and force != "auto":
        if force not in AXES:
            raise ValueError(f"up axis must be one of {sorted(AXES)} or 'auto'")
        up = np.array(AXES[force], dtype=np.float64)
        return UpAxis(up, rotation_to_z(up), "forced")

    sample = pts[:: max(1, len(pts) // 200_000)]
    ext = np.ptp(sample, axis=0) if len(sample) else np.ones(3)
    # Candidate "up" directions from extents: the face with largest area.
    faces = [(ext[0] * ext[1], 2), (ext[0] * ext[2], 1), (ext[1] * ext[2], 0)]
    faces.sort(reverse=True)
    extent_axis = np.eye(3)[faces[0][1]]

    if planes:
        cands = []
        top_count = max(c for _, _, c in planes)
        for normal, offset, count in planes:
            n = np.asarray(normal, dtype=np.float64)
            n = n / max(np.linalg.norm(n), 1e-12)
            # Prefer planes roughly aligned with the extent-based guess, then planes at an EXTREME of the
            # scene (floor / roof: nearly every point on one side). A big plane mid-height (rack beam level,
            # duct bottoms and light rows) is not the floor, however many inliers RANSAC gave it.
            align = abs(float(n @ extent_axis)) > np.cos(np.radians(30))
            side = sample @ n + offset
            extreme = min(float(np.mean(side > 0.05)), float(np.mean(side < -0.05)))
            cands.append((align, count >= 0.25 * top_count, -round(extreme, 2), count, n, offset))
        cands.sort(key=lambda c: c[:4], reverse=True)
        n, off = cands[0][4], cands[0][5]
        up = _orient_up(n, sample, off)
        # floor or roof? Contents stand on floors: the lower half of the room holds more of them
        h = sample @ up + float(off if np.dot(up, n) > 0 else -off)
        span = float(np.percentile(h, 99.5))
        inner = (h > 0.05 * span) & (h < 0.95 * span)  # leave out the floor, roof and their noise
        if inner.sum() > 100 and np.mean(h[inner] < span / 2) < 0.4:
            up = -up  # the plane was the roof
        return UpAxis(up, rotation_to_z(up), "floor-plane")

    # Without planes, pick the sign whose "bottom" band is denser (ground is
    # usually the densest surface); ties keep the positive axis.
    h = sample @ extent_axis
    lo, hi = np.percentile(h, [0.5, 99.5]) if len(h) else (0.0, 1.0)
    band = 0.1 * max(hi - lo, 1e-9)
    bottom = int(np.sum(h < lo + band)); top = int(np.sum(h > hi - band))
    up = extent_axis if bottom >= top else -extent_axis
    return UpAxis(up, rotation_to_z(up), "extent")
