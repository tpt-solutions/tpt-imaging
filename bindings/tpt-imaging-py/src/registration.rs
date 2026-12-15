//! Registration of two images, resampling with the result, and saved transforms.

use std::path::PathBuf;

use numpy::PyArrayDyn;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use tpt_imaging_process::{
    self as process, Metric, Registration, RegistrationOptions, Sampling, SavedTransform,
    TransformKind,
};

use crate::array::{
    array2_to_py, geometry_from_dict, image_from_array, map_any, shape_of, AnyImage,
};
use crate::errors::{core_err, transform_err};
use crate::filters::{border_or_zero, parse_interpolator};

/// The result of `register`.
///
/// `params` holds the translation in physical units (x, y, z order), followed
/// by the rotation angles in radians for rigid registration. Rigid registration
/// in 3-D uses angles about x, y, z, applied as `Rz * Ry * Rx`. In 2-D there is
/// one angle.
///
/// `affine` is the homogeneous `(rank+1) x (rank+1)` matrix, row-major, that
/// maps fixed physical points to moving physical points: `moving = affine @ [fixed, 1]`.
///
/// `kind` is the transform family: `"translation"`, `"rigid"`, `"similarity"` or
/// `"affine"`. The parameter layout depends on it (see `register`).
#[pyclass(name = "Registration", module = "tpt_imaging._native", frozen)]
#[derive(Debug)]
pub struct PyRegistration {
    inner: Registration,
    kind: TransformKind,
}

/// Name of a transform family, as accepted by `register`.
fn transform_name(kind: TransformKind) -> &'static str {
    match kind {
        TransformKind::Translation => "translation",
        TransformKind::Rigid => "rigid",
        TransformKind::Similarity => "similarity",
        TransformKind::Affine => "affine",
    }
}

#[pymethods]
impl PyRegistration {
    /// Transform parameters, laid out by family: translation, then rotation
    /// angles (rigid), scale (similarity), or the linear map (affine).
    #[getter]
    fn params(&self) -> Vec<f64> {
        self.inner.params.clone()
    }

    /// Transform family: `"translation"`, `"rigid"`, `"similarity"` or `"affine"`.
    #[getter]
    fn kind(&self) -> &'static str {
        transform_name(self.kind)
    }

    /// The homogeneous 4x4 affine for 3-D images (3x3 for 2-D). Maps fixed physical to moving physical points.
    #[getter]
    fn affine<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let r = self.inner.transform.rank();
        let n = r + 1;
        let m = self.inner.transform.matrix();
        let t = self.inner.transform.translation();
        let mut data = vec![0.0; n * n];
        for i in 0..r {
            for j in 0..r {
                data[i * n + j] = m[i * r + j];
            }
            data[i * n + r] = t[i];
        }
        data[n * n - 1] = 1.0;
        array2_to_py(py, n, n, data)
    }

    /// Metric value at the solution. Lower is better.
    #[getter]
    fn cost(&self) -> f64 {
        self.inner.cost
    }

    /// Number of metric evaluations over all pyramid levels.
    #[getter]
    fn evaluations(&self) -> usize {
        self.inner.evaluations
    }

    fn __repr__(&self) -> String {
        format!(
            "Registration(kind={:?}, params={:?}, cost={}, evaluations={})",
            transform_name(self.kind),
            self.inner.params,
            self.inner.cost,
            self.inner.evaluations
        )
    }
}

fn parse_transform(name: &str) -> PyResult<TransformKind> {
    match name {
        "translation" => Ok(TransformKind::Translation),
        "rigid" => Ok(TransformKind::Rigid),
        "similarity" => Ok(TransformKind::Similarity),
        "affine" => Ok(TransformKind::Affine),
        other => Err(PyValueError::new_err(format!(
            "unknown transform '{other}': expected 'translation', 'rigid', 'similarity' or 'affine'"
        ))),
    }
}

/// Parses a metric name. `bins` sets the histogram size of the Mattes metric
/// and is ignored by the others. It must be at least 8.
/// Parses `sampling`: `"dense"`, `"regular:STEP"` or `"random:FRACTION[:SEED]"`.
fn parse_sampling(text: &str) -> PyResult<Sampling> {
    let bad = || {
        PyValueError::new_err(format!(
            "unknown sampling '{text}': expected 'dense', 'regular:STEP' (STEP >= 1) or \
             'random:FRACTION[:SEED]' (0 < FRACTION <= 1)"
        ))
    };
    let mut parts = text.split(':');
    match parts.next() {
        Some("dense") if parts.next().is_none() => Ok(Sampling::Dense),
        Some("regular") => {
            let step: usize = parts.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
            if step == 0 || parts.next().is_some() {
                return Err(bad());
            }
            Ok(Sampling::Regular { step })
        }
        Some("random") => {
            let fraction: f64 = parts.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
            let seed: u64 = match parts.next() {
                Some(s) => s.parse().map_err(|_| bad())?,
                None => 0,
            };
            if parts.next().is_some() || !(fraction > 0.0 && fraction <= 1.0) {
                return Err(bad());
            }
            Ok(Sampling::Random { fraction, seed })
        }
        _ => Err(bad()),
    }
}

fn parse_metric(name: &str, bins: usize) -> PyResult<Metric> {
    match name {
        "mean_squares" => Ok(Metric::MeanSquares),
        "mutual_information" => Ok(Metric::MutualInformation),
        "normalized_mutual_information" => Ok(Metric::NormalizedMutualInformation),
        "normalized_cross_correlation" => Ok(Metric::NormalizedCrossCorrelation),
        "mattes_mutual_information" => {
            if bins < 8 {
                return Err(PyValueError::new_err(
                    "bins must be at least 8 for the mattes_mutual_information metric",
                ));
            }
            Ok(Metric::MattesMutualInformation { bins })
        }
        other => Err(PyValueError::new_err(format!(
            "unknown metric '{other}': expected 'mean_squares', 'mutual_information', \
             'normalized_mutual_information', 'normalized_cross_correlation' or \
             'mattes_mutual_information'"
        ))),
    }
}

/// Writes a registration to a `tpt-transform 1` text file. The transform family is stored with it.
#[pyfunction]
fn save_transform(path: PathBuf, registration: &PyRegistration) -> PyResult<()> {
    let saved = SavedTransform::from_registration(&registration.inner, registration.kind);
    process::save_transform(&path, &saved).map_err(transform_err)
}

/// Reads a transform written by `save_transform`.
///
/// Returns a `Registration` that can be passed to `apply_registration`. A loaded
/// transform has no metric value, so `cost` is NaN and `evaluations` is 0.
#[pyfunction]
fn load_transform(path: PathBuf) -> PyResult<PyRegistration> {
    let saved = process::load_transform(&path).map_err(transform_err)?;
    Ok(PyRegistration {
        inner: Registration {
            params: saved.params,
            transform: saved.transform,
            cost: f64::NAN,
            evaluations: 0,
        },
        kind: saved.kind,
    })
}

/// Registers `moving` onto `fixed` and returns the transform.
///
/// `fixed` and `moving` are arrays of any supported dtype. Their physical
/// layout comes from the optional `fixed_geometry` / `moving_geometry` dicts
/// (the `spacing`, `origin` and `direction` keys, as returned by `read`).
/// Missing keys take defaults. The search is coarse to fine over a pyramid
/// with downsampling factors `shrink`, which defaults to `[2, 1]`.
///
/// `transform` is `"rigid"` (default), `"translation"`, `"similarity"` (rigid
/// plus isotropic scale) or `"affine"` (general linear map plus translation).
///
/// `metric` is `"mean_squares"` (default), `"mutual_information"`,
/// `"normalized_mutual_information"`, `"normalized_cross_correlation"` or
/// `"mattes_mutual_information"`. The Mattes metric uses a `bins` x `bins`
/// joint histogram (default 32, at least 8) and ignores `bins` otherwise.
#[pyfunction(name = "register")]
#[pyo3(signature = (
    fixed,
    moving,
    *,
    transform="rigid",
    metric="mean_squares",
    bins=32,
    shrink=None,
    max_iterations=300,
    tolerance=1e-9,
    centre_init=true,
    fixed_geometry=None,
    moving_geometry=None,
    sampling="dense"
))]
#[allow(clippy::too_many_arguments)]
fn register_fn(
    fixed: &Bound<'_, PyAny>,
    moving: &Bound<'_, PyAny>,
    transform: &str,
    metric: &str,
    bins: usize,
    shrink: Option<Vec<usize>>,
    max_iterations: usize,
    tolerance: f64,
    centre_init: bool,
    fixed_geometry: Option<&Bound<'_, PyDict>>,
    moving_geometry: Option<&Bound<'_, PyDict>>,
    sampling: &str,
) -> PyResult<PyRegistration> {
    let mut f = image_from_array(fixed)?;
    let mut m = image_from_array(moving)?;
    let geom_f = geometry_from_dict(fixed_geometry, f.shape().len())?;
    let geom_m = geometry_from_dict(moving_geometry, m.shape().len())?;
    f.set_geometry(geom_f)?;
    m.set_geometry(geom_m)?;
    let kind = parse_transform(transform)?;
    let mut options = RegistrationOptions {
        transform: kind,
        metric: parse_metric(metric, bins)?,
        max_iterations,
        tolerance,
        centre_init,
        sampling: parse_sampling(sampling)?,
        ..RegistrationOptions::default()
    };
    if let Some(s) = shrink {
        options.shrink = s;
    }
    let reg = process::register(&f.to_f64(), &m.to_f64(), &options).map_err(core_err)?;
    Ok(PyRegistration { inner: reg, kind })
}

/// Resamples `moving` onto the grid of `reference` using `registration`.
///
/// Only the shape of `reference` is used, along with its geometry from
/// `reference_geometry`. The output has the same dtype as `moving` and the
/// reference's shape (Fortran-ordered, x first). `interpolator` is `"nearest"`,
/// `"linear"` (default) or `"cubic"`. `border` fills samples outside the moving
/// image, and accepts the same values as `gaussian_smooth`.
#[pyfunction]
#[pyo3(signature = (
    moving,
    registration,
    reference,
    *,
    reference_geometry=None,
    moving_geometry=None,
    interpolator="linear",
    border=None
))]
#[allow(clippy::too_many_arguments)]
fn apply_registration<'py>(
    py: Python<'py>,
    moving: &Bound<'py, PyAny>,
    registration: &PyRegistration,
    reference: &Bound<'py, PyAny>,
    reference_geometry: Option<&Bound<'py, PyDict>>,
    moving_geometry: Option<&Bound<'py, PyDict>>,
    interpolator: &str,
    border: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut img: AnyImage = image_from_array(moving)?;
    let rank = img.shape().len();
    img.set_geometry(geometry_from_dict(moving_geometry, rank)?)?;
    let shape = shape_of(reference)?;
    if shape.len() != rank {
        return Err(core_err(tpt_imaging_core::Error::RankMismatch {
            expected: rank,
            actual: shape.len(),
        }));
    }
    let fixed_geom = geometry_from_dict(reference_geometry, rank)?;
    let method = parse_interpolator(interpolator)?;
    let border = border_or_zero(border)?;
    let out = map_any!(&img, |m| process::apply_registration(
        m,
        &shape,
        &fixed_geom,
        &registration.inner,
        method,
        border
    ))
    .map_err(core_err)?;
    out.into_py(py)
}

/// Registers the registration functions and the `Registration` class.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRegistration>()?;
    m.add_function(wrap_pyfunction!(register_fn, m)?)?;
    m.add_function(wrap_pyfunction!(apply_registration, m)?)?;
    m.add_function(wrap_pyfunction!(save_transform, m)?)?;
    m.add_function(wrap_pyfunction!(load_transform, m)?)?;
    Ok(())
}
