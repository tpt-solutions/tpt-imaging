"""Edge, linear, intensity and shape filters on small known inputs."""

import numpy as np
import pytest

tpt = pytest.importorskip("tpt_imaging")


def test_mean_filter_box_average_with_zero_border():
    arr = np.array([0.0, 0.0, 3.0, 0.0, 0.0])
    out = tpt.mean_filter(arr, 1, border="zero")
    np.testing.assert_allclose(out, [0.0, 1.0, 1.0, 1.0, 0.0])
    assert out.dtype == np.float64


def test_mean_filter_keeps_integer_dtype():
    arr = np.full((4, 4), 7, dtype=np.uint16)
    out = tpt.mean_filter(arr, 1, border="clamp")
    assert out.dtype == np.uint16
    np.testing.assert_array_equal(out, arr)


def test_bilateral_keeps_step_edge():
    arr = np.array([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
    out = tpt.bilateral_filter(arr, 1, 1.0, 1.0, border="clamp")
    assert out[2] < 0.5 and out[3] > 9.5
    assert out.dtype == np.float64


def test_bilateral_constant_field_is_unchanged():
    arr = np.full((4, 4), 2.5, dtype=np.float32)
    out = tpt.bilateral_filter(arr, 1, 1.0, 1.0, border="clamp")
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, arr, rtol=1e-6)


def test_anisotropic_diffusion_reduces_isolated_spike():
    arr = np.array([5.0, 5.0, 40.0, 5.0, 5.0])
    out = tpt.anisotropic_diffusion(arr, 5, 10.0, 0.25, border="clamp")
    assert out[2] < 40.0
    assert out[2] > 5.0
    assert out.dtype == np.float64


def test_anisotropic_diffusion_keeps_uint8_dtype_and_constants():
    arr = np.full((5,), 9, dtype=np.uint8)
    out = tpt.anisotropic_diffusion(arr, 3, 10.0, 0.25, border="clamp")
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, arr)


def test_curvature_flow_keeps_constant_and_dtype():
    arr = np.full((6,), 4, dtype=np.int16)
    out = tpt.curvature_flow(arr, 3, 0.25, border="clamp")
    assert out.dtype == np.int16
    np.testing.assert_array_equal(out, arr)


def test_curvature_flow_keeps_straight_ramp_in_interior():
    # A straight edge has zero curvature, so the interior does not move.
    # (A symmetric 1-D peak has zero gradient and is also left alone.)
    ramp = np.arange(12, dtype=np.float64)
    out = tpt.curvature_flow(ramp, 3, 0.25, border="clamp")
    np.testing.assert_allclose(out[3:-3], ramp[3:-3], rtol=0, atol=1e-9)
    assert out.dtype == np.float64


def test_gradient_magnitude_of_linear_ramp():
    ramp = 2.0 * np.arange(10, dtype=np.float64)
    out = tpt.gradient_magnitude(ramp, border="clamp")
    assert out.dtype == np.float64
    assert out[5] == pytest.approx(2.0)
    assert out[3] == pytest.approx(2.0)


def test_laplacian_of_quadratic_is_two():
    x = np.arange(10, dtype=np.float64)
    out = tpt.laplacian(x**2, border="clamp")
    assert out[4] == pytest.approx(2.0)
    assert out[7] == pytest.approx(2.0)


def test_gaussian_derivative_of_linear_ramp():
    ramp = 2.0 * np.arange(11, dtype=np.float64)
    out = tpt.gaussian_derivative(ramp, 0, 1.0, border="clamp")
    assert out[5] == pytest.approx(2.0, abs=1e-9)


def test_gaussian_derivative_rejects_bad_axis_and_sigma():
    arr = np.zeros((4, 4))
    with pytest.raises(ValueError):
        tpt.gaussian_derivative(arr, 2, 1.0)
    with pytest.raises(ValueError):
        tpt.gaussian_derivative(arr, 0, 0.0)


def test_histogram_equalize_maps_extremes_to_range():
    arr = np.array([0.0, 1.0, 1.0, 1.0])
    out = tpt.histogram_equalize(arr, 0.0, 1.0)
    np.testing.assert_allclose(out, [0.0, 1.0, 1.0, 1.0])
    assert out.dtype == np.float64


def test_histogram_equalize_constant_maps_to_min():
    arr = np.full((3,), 5.0)
    out = tpt.histogram_equalize(arr, -1.0, 1.0)
    np.testing.assert_allclose(out, [-1.0, -1.0, -1.0])


def test_pad_clamp_replicates_edges_and_moves_origin():
    arr = np.array([1, 2], dtype=np.uint8)
    out, meta = tpt.pad(arr, [1], [1], border="clamp")
    np.testing.assert_array_equal(out, [1, 1, 2, 2])
    assert out.dtype == np.uint8
    assert meta["origin"][0] == pytest.approx(-1.0)
    assert meta["spacing"] == (1.0,)


def test_pad_zero_border_one_sided():
    arr = np.array([1, 2], dtype=np.uint8)
    out, _ = tpt.pad(arr, [1], [0])
    np.testing.assert_array_equal(out, [0, 1, 2])


def test_pad_rejects_wrong_rank():
    with pytest.raises(ValueError):
        tpt.pad(np.zeros((2, 2)), [1], [1])
