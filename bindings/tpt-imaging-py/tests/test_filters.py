"""Filters and thresholds checked against values computed by hand or from the formula."""

import math

import numpy as np
import pytest

tpt = pytest.importorskip("tpt_imaging")


def test_gaussian_smooth_impulse_matches_kernel():
    # A unit impulse in the middle of a 1-D line is replaced by the sampled Gaussian
    # kernel (radius ceil(3 sigma) = 3, normalised), scaled by the impulse height.
    sigma = 1.0
    x = np.arange(-3, 4)
    kernel = np.exp(-(x**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    arr = np.zeros(7, dtype=np.float64)
    arr[3] = 10.0
    out = tpt.gaussian_smooth(arr, sigma, border="zero")
    assert out.dtype == np.float64
    assert out.shape == (7,)
    np.testing.assert_allclose(out, 10.0 * kernel, rtol=1e-9, atol=1e-12)


def test_gaussian_smooth_preserves_dtype_and_constant_field():
    arr = np.full((5, 5, 5), 3, dtype=np.uint16)
    out = tpt.gaussian_smooth(arr, (1.0, 1.0, 0.0), border="clamp")
    assert out.dtype == np.uint16
    np.testing.assert_array_equal(out, arr)


def test_gaussian_smooth_zero_sigma_is_identity():
    arr = np.arange(12, dtype=np.float32).reshape((3, 4), order="F")
    out = tpt.gaussian_smooth(arr, 0.0)
    np.testing.assert_array_equal(out, arr)


def test_median_removes_spike():
    arr = np.array([1.0, 1.0, 9.0, 1.0, 1.0])
    out = tpt.median(arr, 1, border="clamp")
    np.testing.assert_array_equal(out, [1.0, 1.0, 1.0, 1.0, 1.0])
    assert out.dtype == np.float64


def test_threshold_gives_uint8_mask():
    arr = np.array([0, 5, 10, 15, 20], dtype=np.int32)
    mask = tpt.threshold(arr, 5, 15)
    assert mask.dtype == np.uint8
    np.testing.assert_array_equal(mask, [0, 1, 1, 1, 0])


def test_otsu_separates_two_clusters():
    rng = np.random.default_rng(1)
    low = rng.normal(10.0, 1.0, 500)
    high = rng.normal(100.0, 1.0, 500)
    arr = np.concatenate([low, high])
    t = tpt.otsu_threshold(arr)
    # Any cut in the empty gap is optimal, and the implementation returns the
    # first such bin edge. So check the separation, not the exact position.
    assert (low < t).mean() > 0.98
    assert (high >= t).all()


def test_connected_threshold_from_seed():
    arr = np.array([1, 1, 0, 1, 1], dtype=np.uint8)
    mask = tpt.connected_threshold(arr, (0,), 1.0, 1.0)
    np.testing.assert_array_equal(mask, [1, 1, 0, 0, 0])
    assert mask.dtype == np.uint8


def test_confidence_connected_grows_to_similar_intensities():
    arr = np.array([0, 9, 10, 11, 10, 0], dtype=np.uint8)
    mask = tpt.confidence_connected(arr, (2,), 2.5, 3, 1)
    np.testing.assert_array_equal(mask, [0, 1, 1, 1, 1, 0])


def test_rescale_maps_range_to_float():
    arr = np.array([0, 5, 10], dtype=np.int16)
    out = tpt.rescale(arr, 0.0, 1.0)
    assert out.dtype == np.float64
    np.testing.assert_allclose(out, [0.0, 0.5, 1.0])


def test_filter_rejects_bad_border():
    with pytest.raises(ValueError):
        tpt.gaussian_smooth(np.zeros(4), 1.0, border="wrap")


def test_filter_rank_mismatch_is_value_error():
    with pytest.raises(tpt.TptImagingError):
        tpt.gaussian_smooth(np.zeros((4, 4)), (1.0, 1.0, 1.0))


def test_gaussian_centre_is_normalised_weight():
    # Sanity check on the 3-D path: the centre of a unit impulse keeps the kernel weight.
    sigma = 1.0
    w = [math.exp(-(i**2) / 2) for i in range(-3, 4)]
    centre_weight = w[3] / sum(w)
    arr = np.zeros((7, 7, 7))
    arr[3, 3, 3] = 1.0
    out = tpt.gaussian_smooth(arr, sigma, border="zero")
    assert out[3, 3, 3] == pytest.approx(centre_weight**3, rel=1e-6)
