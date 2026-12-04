import numpy as np

from seg3d.scene.core import CLS
from seg3d.scene.render import _fill_planar_gaps


def test_planar_gaps_close_but_openings_stay():
    rng = np.random.default_rng(0)
    cls = np.zeros((80, 6, 40), np.uint8)
    wall = rng.random((80, 40)) < 0.5  # a sparsely sampled wall in the x-z plane at y = 2
    wall[30:42, 0:22] = False  # a door: 12 wide, 22 high
    cls[:, 2, :][wall] = CLS["wall"] + 1
    obj = np.full(cls.shape, -1, np.int16)
    _fill_planar_gaps(cls, obj, None)
    layer = cls[:, 2, :] == CLS["wall"] + 1
    solid = np.ones((80, 40), bool)
    solid[30:42, 0:22] = False
    assert layer[solid].mean() > 0.97  # the sieve is closed
    assert layer[31:41, 0:21].mean() < 0.05  # the door stays open
    assert (cls[:, [0, 1, 3, 4, 5], :] == 0).all()  # no thickening off the wall's plane
