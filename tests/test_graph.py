"""The vectorized graph must reproduce the original per-point loop exactly (numpy/scipy only)."""

from __future__ import annotations

import time

import numpy as np
from scipy.spatial import cKDTree

from seg3d.graph import GraphConfig, adaptive_eps, build_knn_graph, connected_components_by_affinity


def _reference(points, cfg, normals=None, colors=None, opacity=None):
    """The original seg3d 0.2 algorithm (Open3D KDTreeFlann swapped for an equivalent cKDTree query)."""
    n = len(points)
    k = int(max(1, min(cfg.knn, n - 1)))
    dist, idx = cKDTree(points).query(points, k + 1)
    nn_d = dist[:, 1:].ravel()
    med = float(np.median(nn_d))
    max_d = med * cfg.max_dist_factor
    und = {}
    for i in range(n):
        for j, d in zip(idx[i, 1:], dist[i, 1:]):
            j = int(j)
            if d > max_d:
                continue
            w = float(np.exp(-d / med))
            if normals is not None:
                ni, nj = normals[i], normals[j]
                cos = abs(float(ni @ nj) / (np.linalg.norm(ni) * np.linalg.norm(nj)))
                w *= (1 - cfg.normal_weight) + cfg.normal_weight * cos
            if colors is not None:
                cs = max(0.0, 1 - float(np.linalg.norm(colors[i] - colors[j])) / 1.7320508)
                w *= (1 - cfg.color_weight) + cfg.color_weight * cs
            if opacity is not None:
                w *= (1 - cfg.opacity_weight) + cfg.opacity_weight * max(0.0, 1 - abs(opacity[i] - opacity[j]))
            a, b = min(i, j), max(i, j)
            if (a, b) not in und or w > und[(a, b)]:
                und[(a, b)] = w
    affs = np.array(list(und.values()) * 2)
    thr = float(np.quantile(affs, cfg.affinity_quantile))
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b), w in und.items():
        if w >= thr:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    roots, labels = {}, np.empty(n, np.int64)
    for i in range(n):
        labels[i] = roots.setdefault(find(i), len(roots))
    return labels, len(und), thr


def _blobs(seed=0, n=1500):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(0, 10, (6, 3))
    pts = np.vstack([c + rng.normal(0, 0.25, (n // 6, 3)) for c in centers])
    return pts, rng


def test_matches_original_algorithm_with_all_cues():
    pts, rng = _blobs()
    normals = rng.normal(size=pts.shape)
    colors = rng.uniform(0, 1, pts.shape)
    opacity = rng.uniform(0, 1, len(pts))
    cfg = GraphConfig()
    ref_labels, ref_edges, ref_thr = _reference(pts, cfg, normals, colors, opacity)
    g = build_knn_graph(pts, cfg, normals=normals, colors=colors, opacity=opacity)
    labels = connected_components_by_affinity(g, cfg=cfg)
    assert len(g.edge_aff) == ref_edges
    assert np.isclose(np.quantile(g.edge_aff, cfg.affinity_quantile), ref_thr)
    assert np.array_equal(labels, ref_labels)


def test_compat_per_node_views():
    pts, _ = _blobs(1, 300)
    g = build_knn_graph(pts, GraphConfig(knn=6))
    nb, af = g.neighbors, g.affinities
    assert len(nb) == len(pts) == len(af)
    assert sum(len(x) for x in nb) == 2 * len(g.edge_i)
    i = int(g.edge_i[0]); j = int(g.edge_j[0])
    assert j in set(nb[i].tolist()) and i in set(nb[j].tolist())


def test_separated_blobs_split():
    pts, _ = _blobs(2, 1200)
    g = build_knn_graph(pts, GraphConfig(knn=8, use_normals=False, use_colors=False, use_opacity=False))
    labels = connected_components_by_affinity(g, affinity_threshold=0.01)
    sizes = np.sort(np.bincount(labels))[::-1]
    assert len(sizes) >= 6 and sizes[:6].sum() > 0.9 * len(pts)  # six blobs, a few stray points


def test_large_cloud_is_fast():
    pts = np.random.default_rng(3).uniform(0, 50, (300_000, 3))
    t = time.time()
    g = build_knn_graph(pts, GraphConfig())
    connected_components_by_affinity(g)
    assert time.time() - t < 20  # the old loop needed minutes at this size


def test_adaptive_eps_matches_nn_spacing():
    grid = np.stack(np.meshgrid(*[np.arange(20) * 0.1] * 3), -1).reshape(-1, 3)
    assert np.isclose(adaptive_eps(grid, factor=1.0), 0.1, atol=1e-6)
