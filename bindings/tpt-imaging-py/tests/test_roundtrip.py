"""Write/read round trips, header metadata, and error mapping."""

import numpy as np
import pytest

tpt = pytest.importorskip("tpt_imaging")


@pytest.mark.parametrize(
    "name", ["vol.nii", "vol.nii.gz", "vol.nrrd", "vol.nhdr", "vol.hdr"]
)
def test_round_trip_each_format(tmp_path, name):
    arr = np.arange(4 * 3 * 2, dtype=np.float32).reshape((4, 3, 2), order="F")
    path = tmp_path / name
    tpt.write(path, arr, spacing=(0.5, 1.5, 2.0), origin=(10.0, -3.0, 4.0))
    out, meta = tpt.read(path)
    np.testing.assert_array_equal(out, arr)
    assert out.shape == (4, 3, 2)
    assert out.dtype == np.float32
    assert meta["spacing"] == pytest.approx((0.5, 1.5, 2.0))
    if name.endswith(".hdr"):
        # Known gap: the Analyze reader and writer do not store an origin, so it
        # comes back as zero. Update this when the io crate supports it.
        assert meta["origin"] == pytest.approx((0.0, 0.0, 0.0))
    else:
        assert meta["origin"] == pytest.approx((10.0, -3.0, 4.0))
    np.testing.assert_allclose(
        meta["direction"], np.eye(3), atol=1e-12
    )


def test_axis_convention_is_x_first(tmp_path):
    # array[x, y, z] must come back at the same index: x is the first axis.
    arr = np.zeros((5, 4, 3), dtype=np.float64)
    arr[4, 0, 0] = 1.0
    arr[0, 3, 2] = 2.0
    path = tmp_path / "axes.nii"
    tpt.write(path, arr)
    out, _ = tpt.read(path)
    assert out[4, 0, 0] == 1.0
    assert out[0, 3, 2] == 2.0
    assert np.count_nonzero(out) == 2


def test_fortran_and_c_inputs_agree(tmp_path):
    c_arr = np.random.default_rng(0).standard_normal((6, 5, 4)).astype(np.float32)
    f_arr = np.asfortranarray(c_arr)
    tpt.write(tmp_path / "c.nii", c_arr)
    tpt.write(tmp_path / "f.nii", f_arr)
    out_c, _ = tpt.read(tmp_path / "c.nii")
    out_f, _ = tpt.read(tmp_path / "f.nii")
    np.testing.assert_array_equal(out_c, c_arr)
    np.testing.assert_array_equal(out_f, f_arr)


def test_read_returns_fortran_ordered_array(tmp_path):
    arr = np.ones((3, 3, 3), dtype=np.uint8)
    tpt.write(tmp_path / "f.nrrd", arr)
    out, _ = tpt.read(tmp_path / "f.nrrd")
    assert out.flags["F_CONTIGUOUS"]


@pytest.mark.parametrize("dtype", ["uint8", "int16", "int32", "float32", "float64"])
def test_integer_and_float_dtypes_round_trip(tmp_path, dtype):
    arr = (np.arange(24) % 7).astype(dtype).reshape((2, 3, 4), order="F")
    tpt.write(tmp_path / "t.nii", arr)
    out, _ = tpt.read(tmp_path / "t.nii")
    assert out.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(out, arr)


def test_write_dtype_override_and_read_dtype(tmp_path):
    arr = np.array([[[1.4, 2.6]]], dtype=np.float64)
    tpt.write(tmp_path / "o.nii", arr, dtype="uint8")
    stored = tpt.info(tmp_path / "o.nii")
    assert stored["dtype"] == "uint8"
    out, _ = tpt.read(tmp_path / "o.nii", dtype="float64")
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out.ravel(), [1.0, 3.0])


def test_info_reports_header(tmp_path):
    arr = np.zeros((7, 6, 5), dtype=np.int16)
    tpt.write(tmp_path / "h.nii.gz", arr, spacing=(1.0, 2.0, 3.0))
    info = tpt.info(tmp_path / "h.nii.gz")
    assert info["shape"] == (7, 6, 5)
    assert info["dtype"] == "int16"
    assert info["gzip"] is True
    assert info["spacing"] == pytest.approx((1.0, 2.0, 3.0))
    assert "NIfTI" in info["format"]


def test_missing_file_raises_os_error(tmp_path):
    with pytest.raises(tpt.TptImagingIoError) as excinfo:
        tpt.read(tmp_path / "does_not_exist.nii")
    assert isinstance(excinfo.value, OSError)


def test_unsupported_extension_raises_value_error(tmp_path):
    arr = np.zeros((2, 2, 2), dtype=np.uint8)
    with pytest.raises(tpt.TptImagingError) as excinfo:
        tpt.write(tmp_path / "bad.xyz", arr)
    assert isinstance(excinfo.value, ValueError)


def test_unsupported_numpy_dtype_raises_type_error(tmp_path):
    arr = np.zeros((2, 2, 2), dtype=np.float16)
    with pytest.raises(TypeError):
        tpt.write(tmp_path / "f16.nii", arr)


def test_exception_hierarchy():
    assert issubclass(tpt.TptImagingError, ValueError)
    assert issubclass(tpt.TptImagingIoError, OSError)
