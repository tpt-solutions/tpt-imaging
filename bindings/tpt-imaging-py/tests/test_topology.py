"""Mask topology: Euler characteristics, cavity filling and one-voxel handle removal."""

import numpy as np
import pytest

tpt = pytest.importorskip("tpt_imaging")


def shell(n=5):
    """Outer faces of an n-cube: a hollow shell with one cavity, chi = 2."""
    a = np.zeros((n, n, n), dtype=np.uint8, order="F")
    a[0, :, :] = a[-1, :, :] = 1
    a[:, 0, :] = a[:, -1, :] = 1
    a[:, :, 0] = a[:, :, -1] = 1
    return a


def thin_ring():
    """A 9 x 9 x 1 square ring of width 1: one handle, chi = 0. 24 voxels."""
    a = np.zeros((9, 9, 1), dtype=np.uint8, order="F")
    for x in range(9):
        for y in range(9):
            if max(abs(x - 4), abs(y - 4)) == 3:
                a[x, y, 0] = 1
    return a


def test_ball_has_euler_characteristic_one():
    a = np.zeros((5, 5, 5), dtype=np.uint8, order="F")
    a[1:4, 1:4, 1:4] = 1
    assert tpt.mask_euler_characteristics(a) == [1]


def test_shell_has_euler_characteristic_two():
    assert tpt.mask_euler_characteristics(shell()) == [2]


def test_shell_cavity_is_filled():
    out = tpt.correct_mask_topology(shell(), 27)
    assert out["voxels_filled"] == 27
    assert out["voxels_removed"] == 0
    assert out["euler"] == [1]
    assert out["mask"].dtype == np.uint8
    assert out["mask"].shape == (5, 5, 5)
    assert np.all(out["mask"] == 1)


def test_thin_ring_is_cut_by_one_voxel():
    out = tpt.correct_mask_topology(thin_ring(), 1)
    assert out["voxels_removed"] == 1
    assert out["euler"] == [1]
    assert int(out["mask"].sum()) == 23


def test_budget_exceeded_raises():
    with pytest.raises(tpt.TptImagingError, match="budget"):
        tpt.correct_mask_topology(shell(), 26)


def test_thin_ring_budget_of_zero_raises():
    with pytest.raises(tpt.TptImagingError, match="budget"):
        tpt.correct_mask_topology(thin_ring(), 0)


def test_thick_handle_is_reported():
    a = np.zeros((9, 9, 3), dtype=np.uint8, order="F")
    a[:, :, :] = 1
    a[3:6, 3:6, :] = 0
    with pytest.raises(tpt.TptImagingError, match="handle"):
        tpt.correct_mask_topology(a, 10**9)


def test_empty_mask_raises():
    with pytest.raises(tpt.TptImagingError):
        tpt.mask_euler_characteristics(np.zeros((3, 3, 3), dtype=np.uint8, order="F"))


def test_two_dimensional_input_raises():
    with pytest.raises(Exception):
        tpt.mask_euler_characteristics(np.ones((3, 3), dtype=np.uint8, order="F"))
