"""Synthetic phantoms and registration pairs: shapes, determinism, labels and ground truth."""

import numpy as np
import pytest

tpt = pytest.importorskip("tpt_imaging")

SHAPE = (96, 96, 96)


@pytest.fixture(scope="module")
def head():
    return tpt.head(SHAPE, seed=7)


def runs(seq):
    """Collapse consecutive repeats: [3, 3, 2, 0, 0] -> [3, 2, 0]."""
    out = []
    for v in seq:
        if not out or out[-1] != v:
            out.append(int(v))
    return out


def test_head_returns_arrays_of_the_requested_shape(head):
    assert head["intensity"].shape == SHAPE
    assert head["intensity"].dtype == np.float32
    assert head["labels"].shape == SHAPE
    assert head["labels"].dtype == np.uint8
    assert head["bias"].shape == SHAPE
    assert head["bias"].dtype == np.float64


def test_head_labels_cover_every_tissue(head):
    present = set(np.unique(head["labels"]).tolist())
    assert present == {0, 1, 2, 3, 4, 5}


def test_head_is_deterministic_for_a_seed():
    a = tpt.head((48, 48, 48), seed=3, noise_sigma=20.0)
    b = tpt.head((48, 48, 48), seed=3, noise_sigma=20.0)
    np.testing.assert_array_equal(a["intensity"], b["intensity"])
    np.testing.assert_array_equal(a["labels"], b["labels"])


def test_head_noise_depends_on_seed():
    a = tpt.head((48, 48, 48), seed=1, noise_sigma=20.0)
    b = tpt.head((48, 48, 48), seed=2, noise_sigma=20.0)
    assert not np.array_equal(a["intensity"], b["intensity"])
    np.testing.assert_array_equal(a["labels"], b["labels"])


def test_head_shells_nest_from_centre_outwards(head):
    # Walk outwards from the centre along +x through the middle of the grid.
    cx, cy, cz = (n // 2 for n in SHAPE)
    outward = head["labels"][cx:, cy, cz]
    assert runs(outward) == [3, 2, 1, 4, 5, 0]


def test_head_skull_is_darker_than_grey_matter_without_noise():
    h = tpt.head((64, 64, 64), skull_mean=80.0, noise_sigma=0.0, bias_strength=0.0)
    skull = h["intensity"][h["labels"] == 4]
    grey = h["intensity"][h["labels"] == 2]
    assert skull.size > 0 and grey.size > 0
    assert skull.mean() < grey.mean()


def test_head_rician_noise_is_never_negative():
    h = tpt.head((48, 48, 48), noise_sigma=200.0, rician=True, seed=5)
    assert h["intensity"].min() >= 0.0


def test_head_rejects_wrong_rank():
    with pytest.raises(ValueError):
        tpt.head((32, 32))


def test_sphere_fills_the_expected_volume():
    radius = 10.0
    img = tpt.sphere((41, 41, 41), [20.0, 20.0, 20.0], radius, value=3.0)
    assert img.dtype == np.float32
    assert img[20, 20, 20] == pytest.approx(3.0)
    assert img[0, 0, 0] == 0.0
    volume = np.count_nonzero(img)
    assert volume == pytest.approx(4.0 / 3.0 * np.pi * radius**3, rel=0.05)


def test_torus_hollow_centre_and_ring():
    img = tpt.torus((64, 64, 32), [32.0, 32.0, 16.0], 15.0, 5.0)
    assert img.dtype == np.float32
    assert img[32, 32, 16] == 0.0  # the hole through the middle
    assert img[47, 32, 16] == 1.0  # on the ring, at major radius


def test_shepp_logan_is_square_float32():
    img = tpt.shepp_logan(64)
    assert img.shape == (64, 64)
    assert img.dtype == np.float32
    assert img.max() > 0.9


def test_deformed_pair_shapes_and_determinism():
    fixed = np.zeros((32, 32, 32))
    a = tpt.deformed_pair(fixed, 2.0, 4.0, seed=9)
    b = tpt.deformed_pair(fixed, 2.0, 4.0, seed=9)
    assert a["moving"].shape == (32, 32, 32)
    assert a["moving"].dtype == np.float64
    assert len(a["truth"]) == 3
    for comp in a["truth"]:
        assert comp.shape == (32, 32, 32)
    np.testing.assert_array_equal(a["truth"][0], b["truth"][0])
    np.testing.assert_array_equal(a["truth"][2], b["truth"][2])


def test_deformed_pair_magnitude_follows_the_request():
    # Each velocity component peaks at the request, and the exponential changes that
    # only moderately, so the peak displacement stays within a band around it.
    fixed = np.zeros((32, 32, 32))
    pair = tpt.deformed_pair(fixed, 2.5, 4.0, seed=4)
    mag = np.sqrt(sum(c**2 for c in pair["truth"]))
    assert 0.5 * 2.5 < mag.max() < 1.5 * 2.5 * np.sqrt(3.0)


def test_deformed_pair_follows_the_moving_convention():
    # On a ramp along x, moving(x) = fixed(x + truth(x)) = x + truth_x(x),
    # exactly where the sample stays inside the grid.
    n = 40
    x = np.arange(n, dtype=np.float64)
    fixed = np.broadcast_to(x[:, None, None], (n, n, n)).copy()
    pair = tpt.deformed_pair(fixed, 1.5, 5.0, seed=11)
    ux = pair["truth"][0]
    interior = np.zeros((n, n, n), dtype=bool)
    interior[5:-5, 5:-5, 5:-5] = True
    moved = pair["moving"] - np.broadcast_to(x[:, None, None], (n, n, n))
    np.testing.assert_allclose(moved[interior], ux[interior], atol=1e-6)


def test_rigid_pair_translation_on_a_ramp_is_exact():
    n = 24
    x = np.arange(n, dtype=np.float64)
    fixed = np.broadcast_to(x[:, None, None], (n, n, n)).copy()
    pair = tpt.rigid_pair(fixed, translation=[2.0, 0.0, 0.0])
    np.testing.assert_allclose(pair["truth"][0], 2.0, atol=1e-9)
    np.testing.assert_allclose(pair["truth"][1], 0.0, atol=1e-9)
    np.testing.assert_allclose(pair["moving"][:-2], fixed[2:], atol=1e-9)


def test_rigid_pair_identity_has_zero_truth():
    fixed = np.random.default_rng(0).random((12, 12, 12))
    pair = tpt.rigid_pair(fixed)
    for comp in pair["truth"]:
        np.testing.assert_allclose(comp, 0.0, atol=1e-12)
    np.testing.assert_allclose(pair["moving"], fixed, atol=1e-9)


def test_rigid_pair_rejects_a_bad_translation_length():
    with pytest.raises(ValueError):
        tpt.rigid_pair(np.zeros((8, 8, 8)), translation=[1.0, 2.0])


def test_rigid_pair_requires_three_dimensions():
    with pytest.raises(ValueError):
        tpt.rigid_pair(np.zeros((8, 8)))
