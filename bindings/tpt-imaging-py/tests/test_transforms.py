"""Registration kinds and metrics, and saved transforms, on a shifted Gaussian blob."""

import numpy as np
import pytest

tpt = pytest.importorskip("tpt_imaging")


def gaussian_blob(shape, centre, width2=18.0):
    xs = np.arange(shape[0], dtype=np.float64)
    ys = np.arange(shape[1], dtype=np.float64)
    dx = (xs[:, None] - centre[0]) ** 2
    dy = (ys[None, :] - centre[1]) ** 2
    return np.exp(-(dx + dy) / width2)


@pytest.fixture(scope="module")
def pair():
    fixed = gaussian_blob((32, 32), (15.0, 15.0))
    moving = gaussian_blob((32, 32), (17.0, 14.0))  # shifted by (+2, -1) voxels
    return fixed, moving


def test_affine_recovers_shift_and_reports_kind(pair):
    fixed, moving = pair
    reg = tpt.register(fixed, moving, transform="affine")
    assert reg.kind == "affine"
    assert len(reg.params) == 2 + 4  # translation, then the 2x2 linear map
    assert reg.params[0] == pytest.approx(2.0, abs=0.2)
    assert reg.params[1] == pytest.approx(-1.0, abs=0.2)
    assert reg.affine.shape == (3, 3)


def test_similarity_recovers_shift_and_reports_kind(pair):
    fixed, moving = pair
    reg = tpt.register(fixed, moving, transform="similarity")
    assert reg.kind == "similarity"
    assert len(reg.params) == 2 + 1 + 1  # translation, rotation, ln(scale)
    assert reg.params[0] == pytest.approx(2.0, abs=0.2)
    assert reg.params[1] == pytest.approx(-1.0, abs=0.2)


def test_rigid_and_translation_report_kind(pair):
    fixed, moving = pair
    assert tpt.register(fixed, moving).kind == "rigid"
    assert tpt.register(fixed, moving, transform="translation").kind == "translation"


@pytest.mark.parametrize(
    "metric",
    [
        "normalized_mutual_information",
        "normalized_cross_correlation",
        "mattes_mutual_information",
    ],
)
def test_metrics_recover_translation(pair, metric):
    fixed, moving = pair
    reg = tpt.register(fixed, moving, transform="translation", metric=metric)
    assert reg.params[0] == pytest.approx(2.0, abs=0.3)
    assert reg.params[1] == pytest.approx(-1.0, abs=0.3)


def test_mattes_bins_must_be_at_least_eight(pair):
    fixed, moving = pair
    with pytest.raises(ValueError):
        tpt.register(fixed, moving, metric="mattes_mutual_information", bins=4)


def test_save_and_load_round_trip(tmp_path, pair):
    fixed, moving = pair
    reg = tpt.register(fixed, moving, transform="affine")
    path = tmp_path / "moving_to_fixed.tfm.txt"
    tpt.save_transform(path, reg)
    loaded = tpt.load_transform(path)
    assert loaded.kind == reg.kind == "affine"
    np.testing.assert_allclose(loaded.params, reg.params, rtol=0, atol=1e-12)
    np.testing.assert_allclose(loaded.affine, reg.affine, rtol=0, atol=1e-12)
    # A loaded transform has no metric value.
    assert np.isnan(loaded.cost)
    assert loaded.evaluations == 0


def test_loaded_transform_resamples_like_the_original(tmp_path, pair):
    fixed, moving = pair
    reg = tpt.register(fixed, moving, transform="translation")
    path = tmp_path / "t.txt"
    tpt.save_transform(path, reg)
    loaded = tpt.load_transform(path)
    a = tpt.apply_registration(moving, reg, fixed)
    b = tpt.apply_registration(moving, loaded, fixed)
    np.testing.assert_array_equal(a, b)


def test_load_rejects_malformed_file(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("not a transform\n")
    with pytest.raises(ValueError):
        tpt.load_transform(path)


def test_load_missing_file_raises_os_error(tmp_path):
    with pytest.raises(OSError):
        tpt.load_transform(tmp_path / "missing.txt")
