from __future__ import annotations

import numpy as np
import pytest

from seg3d.orient import detect_up_axis, rotation_to_z
from seg3d.scene.synth import make_warehouse


@pytest.mark.parametrize("up", [[0, 0, 1], [0, 1, 0], [1, 0, 0], [0, -1, 0], [0.3, 0.9, 0.1]])
def test_rotation_maps_up_to_z(up):
    u = np.array(up, float) / np.linalg.norm(up)
    R = rotation_to_z(u)
    assert np.allclose(R @ u, [0, 0, 1])
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)


@pytest.mark.parametrize("y_up,expected", [(False, [0, 0, 1]), (True, [0, 1, 0])])
def test_detect_from_extent(y_up, expected):
    xyz, *_ = make_warehouse(seed=1, y_up=y_up)
    assert np.allclose(detect_up_axis(xyz).up, expected)


def test_detect_from_floor_plane_and_sign():
    xyz, sem, *_ = make_warehouse(seed=2, y_up=True)
    floor = xyz[sem == 1]
    n = np.array([0, -1.0, 0])  # RANSAC may return the normal pointing down
    up = detect_up_axis(xyz, [(n, -float(n @ floor.mean(0)), len(floor))])
    assert up.source == "floor-plane" and np.allclose(up.up, [0, 1, 0], atol=1e-6)
    zup = up.to_zup(xyz)
    assert np.median(zup[sem == 1, 2]) < np.median(zup[sem == 3, 2])  # floor below ceiling


def test_forced():
    up = detect_up_axis(np.zeros((10, 3)), force="-y")
    assert np.allclose(up.up, [0, -1, 0])
    with pytest.raises(ValueError):
        detect_up_axis(np.zeros((10, 3)), force="up")
