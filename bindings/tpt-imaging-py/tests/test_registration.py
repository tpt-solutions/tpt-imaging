"""Registration recovers known transforms, and apply_registration resamples onto the reference."""

import numpy as np
import pytest

tpt = pytest.importorskip("tpt_imaging")


def gaussian_blob(shape, centre, width2=18.0):
    """A smooth 2-D blob, indexed [x, y]."""
    xs = np.arange(shape[0], dtype=np.float64)
    ys = np.arange(shape[1], dtype=np.float64)
    dx = (xs[:, None] - centre[0]) ** 2
    dy = (ys[None, :] - centre[1]) ** 2
    return np.exp(-(dx + dy) / width2)


def test_translation_recovers_known_shift():
    fixed = gaussian_blob((32, 32), (15.0, 15.0))
    moving = gaussian_blob((32, 32), (17.0, 14.0))  # shifted by (+2, -1) voxels
    reg = tpt.register(fixed, moving, transform="translation", metric="mean_squares")
    assert reg.params[0] == pytest.approx(2.0, abs=0.1)
    assert reg.params[1] == pytest.approx(-1.0, abs=0.1)
    affine = reg.affine
    assert affine.shape == (3, 3)  # 2-D: (rank + 1) square
    np.testing.assert_allclose(affine[:2, :2], np.eye(2), atol=1e-6)
    np.testing.assert_allclose(affine[:2, 2], reg.params[:2], atol=1e-9)
    np.testing.assert_allclose(affine[2], [0.0, 0.0, 1.0])
    assert reg.evaluations > 0


def test_registration_respects_spacing():
    # The same voxel shift, with 2 mm spacing, is 4 mm and -2 mm in physical units.
    fixed = gaussian_blob((32, 32), (15.0, 15.0))
    moving = gaussian_blob((32, 32), (17.0, 14.0))
    geom = {"spacing": (2.0, 2.0)}
    reg = tpt.register(
        fixed,
        moving,
        transform="translation",
        fixed_geometry=geom,
        moving_geometry=geom,
    )
    assert reg.params[0] == pytest.approx(4.0, abs=0.2)
    assert reg.params[1] == pytest.approx(-2.0, abs=0.2)


def test_apply_registration_resamples_moving_onto_reference():
    fixed = gaussian_blob((32, 32), (15.0, 15.0))
    moving = gaussian_blob((32, 32), (17.0, 14.0))
    reg = tpt.register(fixed, moving, transform="translation")
    out = tpt.apply_registration(moving, reg, fixed, interpolator="linear")
    assert out.shape == fixed.shape
    assert out.dtype == moving.dtype
    # Compare away from the border, where the moving image has data.
    inner = (slice(6, -6), slice(6, -6))
    assert np.max(np.abs(out[inner] - fixed[inner])) < 2e-2


def test_rigid_3d_returns_4x4_affine():
    fixed = np.zeros((12, 12, 12), dtype=np.float32)
    fixed[4:8, 4:8, 4:8] = 1.0
    moving = np.zeros_like(fixed)
    moving[5:9, 4:8, 4:8] = 1.0  # shifted by +1 along x
    reg = tpt.register(fixed, moving, transform="translation")
    assert reg.affine.shape == (4, 4)
    assert reg.affine[3, 3] == pytest.approx(1.0)
    assert reg.params[0] == pytest.approx(1.0, abs=0.25)


def test_unknown_transform_is_rejected():
    with pytest.raises(ValueError):
        tpt.register(np.zeros((4, 4)), np.zeros((4, 4)), transform="shear")


@pytest.mark.parametrize("sampling", ["dense", "regular:2", "random:0.5:3"])
def test_sampling_modes_recover_the_shift(sampling):
    fixed = gaussian_blob((32, 32), (15.0, 15.0))
    moving = gaussian_blob((32, 32), (17.0, 14.0))
    reg = tpt.register(fixed, moving, transform="translation", sampling=sampling)
    assert reg.params[0] == pytest.approx(2.0, abs=0.3)
    assert reg.params[1] == pytest.approx(-1.0, abs=0.3)


def test_random_sampling_is_repeatable_for_a_seed():
    fixed = gaussian_blob((32, 32), (15.0, 15.0))
    moving = gaussian_blob((32, 32), (17.0, 14.0))
    a = tpt.register(fixed, moving, transform="translation", sampling="random:0.4:9")
    b = tpt.register(fixed, moving, transform="translation", sampling="random:0.4:9")
    assert list(a.params) == list(b.params)


@pytest.mark.parametrize("bad", ["regular:0", "random:0", "random:1.5", "random:0.5:x", "sparse"])
def test_bad_sampling_raises_value_error(bad):
    img = gaussian_blob((16, 16), (8.0, 8.0))
    with pytest.raises(ValueError):
        tpt.register(img, img, sampling=bad)
