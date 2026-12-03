"""Neighborhood graph on Gaussian / point centers (SplatGraph-style affinity).

Vectorized with scipy: one batched kNN query (cKDTree, all cores), affinities
computed as arrays, connected components via scipy.sparse.csgraph. Same math
and the same public API as the original per-point Python loop, which took
minutes on multi-million-point splats.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass
class GraphConfig:
    knn: int = 12
    use_normals: bool = True
    use_colors: bool = True
    use_opacity: bool = True
    # Soft weights in [0, 1] multiplied into affinity; 0 disables that cue.
    normal_weight: float = 0.35
    color_weight: float = 0.25
    opacity_weight: float = 0.15
    # Keep edges with affinity >= this quantile of observed affinities,
    # or absolute min_affinity if set > 0.
    affinity_quantile: float = 0.55
    min_affinity: float = 0.0
    # Drop edges longer than max_dist_factor × median kNN distance (0 = disable).
    max_dist_factor: float = 2.0


@dataclass
class NeighborhoodGraph:
    """Undirected kNN graph stored as unique edges (i < j).

    `neighbors[i]` / `affinities[i]` / `distances[i]` (per-node arrays) are
    still available for compatibility; they are built lazily on first access.
    """

    edge_i: np.ndarray
    edge_j: np.ndarray
    edge_aff: np.ndarray
    edge_dist: np.ndarray
    median_nn_dist: float
    n: int

    def _per_node(self, values: np.ndarray) -> list[np.ndarray]:
        src = np.concatenate([self.edge_i, self.edge_j])
        val = np.concatenate([values, values])
        order = np.argsort(src, kind="stable")
        counts = np.bincount(src, minlength=self.n)
        return np.split(val[order], np.cumsum(counts)[:-1])

    @property
    def neighbors(self) -> list[np.ndarray]:
        src = np.concatenate([self.edge_i, self.edge_j])
        dst = np.concatenate([self.edge_j, self.edge_i])
        order = np.argsort(src, kind="stable")
        counts = np.bincount(src, minlength=self.n)
        return np.split(dst[order], np.cumsum(counts)[:-1])

    @property
    def affinities(self) -> list[np.ndarray]:
        return self._per_node(self.edge_aff)

    @property
    def distances(self) -> list[np.ndarray]:
        return self._per_node(self.edge_dist)


def _affinity(
    i: np.ndarray,
    j: np.ndarray,
    dist: np.ndarray,
    scale: float,
    normals: np.ndarray | None,
    colors: np.ndarray | None,
    opacity: np.ndarray | None,
    cfg: GraphConfig,
) -> np.ndarray:
    w = np.exp(-dist / max(scale, 1e-9))
    if cfg.use_normals and normals is not None and cfg.normal_weight > 0:
        ni, nj = normals[i], normals[j]
        nn = np.linalg.norm(ni, axis=1) * np.linalg.norm(nj, axis=1)
        cos = np.abs(np.einsum("ij,ij->i", ni, nj)) / np.maximum(nn, 1e-12)
        w = np.where(nn > 1e-12, w * ((1.0 - cfg.normal_weight) + cfg.normal_weight * cos), w)
    if cfg.use_colors and colors is not None and cfg.color_weight > 0:
        dcol = np.linalg.norm(colors[i] - colors[j], axis=1)
        csim = np.maximum(0.0, 1.0 - dcol / 1.7320508)
        w = w * ((1.0 - cfg.color_weight) + cfg.color_weight * csim)
    if cfg.use_opacity and opacity is not None and cfg.opacity_weight > 0:
        osim = np.maximum(0.0, 1.0 - np.abs(opacity[i] - opacity[j]))
        w = w * ((1.0 - cfg.opacity_weight) + cfg.opacity_weight * osim)
    return w


def build_knn_graph(
    points: np.ndarray,
    cfg: GraphConfig | None = None,
    *,
    normals: np.ndarray | None = None,
    colors: np.ndarray | None = None,
    opacity: np.ndarray | None = None,
) -> NeighborhoodGraph:
    """Build an undirected kNN affinity graph (max affinity kept per pair)."""
    cfg = cfg or GraphConfig()
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    empty = np.array([], dtype=np.int64)
    if n < 2:
        return NeighborhoodGraph(empty, empty, np.array([]), np.array([]), 1.0, n)

    k = int(max(1, min(cfg.knn, n - 1)))
    dist, idx = cKDTree(pts).query(pts, k + 1, workers=-1)
    src = np.repeat(np.arange(n), k)
    dst = idx[:, 1:].ravel()
    d = dist[:, 1:].ravel()
    ok = (dst != src) & (dst < n) & np.isfinite(d)
    src, dst, d = src[ok], dst[ok], d[ok]

    median_nn = float(np.median(d)) if len(d) else 1.0
    if not np.isfinite(median_nn) or median_nn <= 0:
        median_nn = 1.0
    if cfg.max_dist_factor > 0:
        keep = d <= median_nn * cfg.max_dist_factor
        src, dst, d = src[keep], dst[keep], d[keep]

    a = np.minimum(src, dst)
    b = np.maximum(src, dst)
    aff = _affinity(src, dst, d, median_nn, normals, colors, opacity, cfg)
    # Unique undirected pairs, keeping the highest affinity of the two directions.
    key = a.astype(np.int64) * n + b
    order = np.lexsort((-aff, key))
    key, a, b, aff, d = key[order], a[order], b[order], aff[order], d[order]
    first = np.ones(len(key), dtype=bool)
    first[1:] = key[1:] != key[:-1]
    return NeighborhoodGraph(a[first], b[first], aff[first], d[first], median_nn, n)


def connected_components_by_affinity(
    graph: NeighborhoodGraph,
    *,
    affinity_threshold: float | None = None,
    cfg: GraphConfig | None = None,
) -> np.ndarray:
    """Component label per node over edges with affinity >= threshold.

    Isolated nodes become their own component (merged or dropped later).
    """
    cfg = cfg or GraphConfig()
    n = graph.n
    if n == 0:
        return np.array([], dtype=np.int64)
    if affinity_threshold is None:
        if cfg.min_affinity > 0:
            affinity_threshold = cfg.min_affinity
        elif len(graph.edge_aff):
            affinity_threshold = float(np.quantile(graph.edge_aff, cfg.affinity_quantile))
        else:
            affinity_threshold = 0.0
    m = graph.edge_aff >= affinity_threshold
    adj = coo_matrix(
        (np.ones(int(m.sum()), dtype=np.int8), (graph.edge_i[m], graph.edge_j[m])), shape=(n, n)
    )
    _, raw = connected_components(adj, directed=False)
    # Label components in order of first appearance (matches the old union-find numbering).
    _, first_idx, inv = np.unique(raw, return_index=True, return_inverse=True)
    rank = np.empty(len(first_idx), dtype=np.int64)
    rank[np.argsort(first_idx)] = np.arange(len(first_idx))
    return rank[inv].astype(np.int64)


def adaptive_eps(points: np.ndarray, knn: int = 8, factor: float = 2.5) -> float:
    """Median nearest-neighbor distance × factor — used when falling back to DBSCAN.

    Matches the original: the distance to the single nearest neighbor of a
    subsample of points (knn only bounds the query).
    """
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 2:
        return 0.05
    step = max(1, n // 5000)  # subsample query points for speed on large clouds
    d, _ = cKDTree(pts).query(pts[::step], 2, workers=-1)
    nn = d[:, 1]
    nn = nn[np.isfinite(nn)]
    med = float(np.median(nn)) if len(nn) else 0.05
    return max(med * factor, 1e-4)
