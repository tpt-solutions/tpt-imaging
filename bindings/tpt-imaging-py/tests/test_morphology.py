"""Morphology, labelling, hole filling and distance transforms on small known inputs."""

import numpy as np
import pytest

tpt = pytest.importorskip("tpt_imaging")


def test_binary_erode_and_dilate_1d():
    mask = np.array([1, 1, 1, 0, 1], dtype=np.uint8)
    np.testing.assert_array_equal(tpt.erode(mask, 1), [1, 1, 0, 0, 0])
    np.testing.assert_array_equal(tpt.dilate(mask, 1), [1, 1, 1, 1, 1])
    assert tpt.erode(mask, 1).dtype == np.uint8


def test_grey_erode_and_dilate_1d():
    arr = np.array([3.0, 1.0, 4.0, 1.0, 5.0])
    np.testing.assert_array_equal(tpt.erode(arr, 1), [1.0, 1.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(tpt.dilate(arr, 1), [3.0, 4.0, 4.0, 5.0, 5.0])
    assert tpt.dilate(arr, 1).dtype == np.float64


def test_open_removes_isolated_voxel_and_keeps_run():
    mask = np.array([1, 1, 0, 0, 0, 1, 0, 0], dtype=np.uint8)
    np.testing.assert_array_equal(tpt.open(mask, 1), [1, 1, 0, 0, 0, 0, 0, 0])


def test_close_fills_single_voxel_gap():
    mask = np.array([1, 0, 1, 0, 1], dtype=np.uint8)
    np.testing.assert_array_equal(tpt.close(mask, 1), [1, 1, 1, 1, 1])


def test_ball_and_box_elements_differ_in_2d():
    arr = np.zeros((5, 5), dtype=np.uint8)
    arr[2, 2] = 1
    box = tpt.dilate(arr, 1, ball=False)
    ball = tpt.dilate(arr, 1, ball=True)
    assert box.sum() == 9  # a 3x3 block
    assert ball.sum() == 5  # a plus sign: |d|^2 <= 1
    assert box[1, 1] == 1 and ball[1, 1] == 0


def test_label_components_numbers_runs_in_raster_order():
    mask = np.array([1, 1, 0, 1, 0], dtype=np.uint8)
    labels, count = tpt.label_components(mask)
    assert count == 2
    assert labels.dtype == np.uint32
    np.testing.assert_array_equal(labels, [1, 1, 0, 2, 0])


def test_label_components_is_face_connected_only():
    diagonal = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    _, count = tpt.label_components(diagonal)
    assert count == 2


def test_label_components_with_bounds():
    arr = np.array([1.0, 3.0, 2.0, 0.0, 3.0])
    labels, count = tpt.label_components(arr, lower=2.0)
    assert count == 2
    np.testing.assert_array_equal(labels, [0, 1, 1, 0, 2])


def test_fill_holes_fills_enclosed_hole():
    ring = np.zeros((5, 5), dtype=np.uint8)
    ring[1:4, 1:4] = 1
    ring[2, 2] = 0
    filled = tpt.fill_holes(ring)
    assert filled.dtype == np.uint8
    assert filled[2, 2] == 1
    assert filled.sum() == 9


def test_fill_holes_leaves_open_background():
    # The hole at (2, 2) opens to the border through (2, 3) and (2, 4).
    c_shape = np.zeros((5, 5), dtype=np.uint8)
    c_shape[1:4, 1:4] = 1
    c_shape[2, 2] = 0
    c_shape[2, 3] = 0
    filled = tpt.fill_holes(c_shape)
    assert filled[2, 2] == 0


def test_distance_transform_1d_is_exact():
    mask = np.array([1, 1, 1, 0, 1], dtype=np.uint8)
    np.testing.assert_allclose(tpt.distance_transform(mask), [3, 2, 1, 0, 1])


def test_distance_transform_uses_spacing():
    mask = np.array([1, 1, 1, 0, 1], dtype=np.uint8)
    d = tpt.distance_transform(mask, geometry={"spacing": (2.0,)})
    np.testing.assert_allclose(d, [6, 4, 2, 0, 2])
    assert d.dtype == np.float64


def test_morphology_rejects_bad_dtype():
    with pytest.raises(TypeError):
        tpt.erode(np.array(["a", "b"]))
