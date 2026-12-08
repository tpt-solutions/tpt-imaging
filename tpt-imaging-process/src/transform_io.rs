//! Plain-text save and load of registration transforms.
//!
//! The format is the crate's own. It is not ITK's `.tfm`. A file has exactly
//! these lines, in this order, each ending in a newline:
//!
//! ```text
//! tpt-transform 1
//! rank <N>
//! kind <translation|rigid|similarity|affine>
//! params <P> <p_0> ... <p_{P-1}>
//! matrix
//! <m_00> <m_01> ... <m_0,N-1>
//! ...
//! <m_N-1,0> ... <m_N-1,N-1>
//! offset <t_0> ... <t_{N-1}>
//! ```
//!
//! - `N` is 2 or 3. `P` must equal the number of parameters of `kind` for
//!   that rank (see [`Registration::params`](crate::Registration)).
//! - `matrix` and `offset` give the transform itself: a map from fixed
//!   physical coordinates `x` to moving physical coordinates `M x + t`, with
//!   `M` row-major. Loading uses these values; `params` is kept so that the
//!   parametrisation can be inspected or resumed.
//! - Numbers are written in Rust's shortest round-trip `f64` form, so a save
//!   followed by a load gives back identical values. Non-finite numbers are
//!   rejected on load.

use std::fs;
use std::io::{self, ErrorKind};
use std::path::Path;

use tpt_imaging_core::Affine;

use crate::register::{param_count, Registration, TransformKind};

const MAGIC: &str = "tpt-transform 1";

/// A transform together with the family it was estimated in.
///
/// ```
/// use tpt_imaging_core::Affine;
/// use tpt_imaging_process::{SavedTransform, TransformKind};
/// let saved = SavedTransform {
///     kind: TransformKind::Translation,
///     params: vec![0.5, 0.0],
///     transform: Affine::new(2, vec![1.0, 0.0, 0.0, 1.0], vec![0.5, 0.0]).unwrap(),
/// };
/// assert_eq!(saved.transform.apply(&[1.0, 1.0]), vec![1.5, 1.0]);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct SavedTransform {
    /// Transform family the parameters belong to.
    pub kind: TransformKind,
    /// Parameters, in the layout documented on [`Registration`].
    pub params: Vec<f64>,
    /// Map from fixed physical coordinates to moving physical coordinates.
    pub transform: Affine,
}

impl SavedTransform {
    /// Captures the result of [`register`](crate::register), which was run with `kind`.
    ///
    /// ```
    /// use tpt_imaging_core::Affine;
    /// use tpt_imaging_process::{Registration, SavedTransform, TransformKind};
    /// let reg = Registration {
    ///     params: vec![2.0, -1.0],
    ///     transform: Affine::new(2, vec![1.0, 0.0, 0.0, 1.0], vec![2.0, -1.0]).unwrap(),
    ///     cost: 0.1,
    ///     evaluations: 40,
    /// };
    /// let saved = SavedTransform::from_registration(&reg, TransformKind::Translation);
    /// assert_eq!(saved.kind, TransformKind::Translation);
    /// assert_eq!(saved.params, reg.params);
    /// ```
    pub fn from_registration(reg: &Registration, kind: TransformKind) -> Self {
        SavedTransform {
            kind,
            params: reg.params.clone(),
            transform: reg.transform.clone(),
        }
    }
}

/// Writes `saved` to `path` in the `tpt-transform 1` format.
///
/// ```no_run
/// use tpt_imaging_process::{save_transform, SavedTransform, TransformKind};
/// use tpt_imaging_core::Affine;
/// let saved = SavedTransform {
///     kind: TransformKind::Translation,
///     params: vec![1.0, -2.0],
///     transform: Affine::new(2, vec![1.0, 0.0, 0.0, 1.0], vec![1.0, -2.0]).unwrap(),
/// };
/// save_transform("moving_to_fixed.tfm.txt", &saved).unwrap();
/// ```
pub fn save_transform(path: impl AsRef<Path>, saved: &SavedTransform) -> io::Result<()> {
    fs::write(path, encode(saved))
}

/// Reads a transform written by [`save_transform`].
///
/// Returns an [`ErrorKind::InvalidData`] error for a wrong header, an unknown
/// kind, a count that does not match the rank, or a non-finite number.
///
/// ```
/// use tpt_imaging_core::Affine;
/// use tpt_imaging_process::{load_transform, save_transform, SavedTransform, TransformKind};
/// let saved = SavedTransform {
///     kind: TransformKind::Translation,
///     params: vec![1.0, -2.0],
///     transform: Affine::new(2, vec![1.0, 0.0, 0.0, 1.0], vec![1.0, -2.0]).unwrap(),
/// };
/// let path = std::env::temp_dir().join("tpt_imaging_doc_load_transform.txt");
/// save_transform(&path, &saved).unwrap();
/// let back = load_transform(&path).unwrap();
/// std::fs::remove_file(&path).unwrap();
/// assert_eq!(back, saved);
/// ```
pub fn load_transform(path: impl AsRef<Path>) -> io::Result<SavedTransform> {
    decode(&fs::read_to_string(path)?)
}

fn kind_name(kind: TransformKind) -> &'static str {
    match kind {
        TransformKind::Translation => "translation",
        TransformKind::Rigid => "rigid",
        TransformKind::Similarity => "similarity",
        TransformKind::Affine => "affine",
    }
}

fn kind_from_name(name: &str) -> Option<TransformKind> {
    Some(match name {
        "translation" => TransformKind::Translation,
        "rigid" => TransformKind::Rigid,
        "similarity" => TransformKind::Similarity,
        "affine" => TransformKind::Affine,
        _ => return None,
    })
}

fn encode(saved: &SavedTransform) -> String {
    use core::fmt::Write as _;
    let rank = saved.transform.rank();
    let mut out = String::new();
    // Writing to a `String` cannot fail.
    let _ = writeln!(out, "{MAGIC}");
    let _ = writeln!(out, "rank {rank}");
    let _ = writeln!(out, "kind {}", kind_name(saved.kind));
    let _ = write!(out, "params {}", saved.params.len());
    for p in &saved.params {
        let _ = write!(out, " {p}");
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "matrix");
    for row in saved.transform.matrix().chunks(rank) {
        let cells: Vec<String> = row.iter().map(|v| format!("{v}")).collect();
        let _ = writeln!(out, "{}", cells.join(" "));
    }
    let _ = write!(out, "offset");
    for t in saved.transform.translation() {
        let _ = write!(out, " {t}");
    }
    let _ = writeln!(out);
    out
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, msg.into())
}

/// Parses a finite number, reporting `what` on failure.
fn number(token: &str, what: &str) -> io::Result<f64> {
    let v: f64 = token
        .parse()
        .map_err(|_| invalid(format!("{what}: '{token}' is not a number")))?;
    if v.is_finite() {
        Ok(v)
    } else {
        Err(invalid(format!("{what}: value {token} is not finite")))
    }
}

/// Splits `line` into a keyword and its values, checking the keyword.
fn keyed<'a>(line: Option<&'a str>, key: &str) -> io::Result<Vec<&'a str>> {
    let line = line.ok_or_else(|| invalid(format!("missing '{key}' line")))?;
    let mut tokens = line.split_whitespace();
    if tokens.next() != Some(key) {
        return Err(invalid(format!("expected '{key}' line, found '{line}'")));
    }
    Ok(tokens.collect())
}

fn decode(text: &str) -> io::Result<SavedTransform> {
    let mut lines = text.lines();
    if lines.next() != Some(MAGIC) {
        return Err(invalid(format!("first line must be '{MAGIC}'")));
    }

    let rank_tokens = keyed(lines.next(), "rank")?;
    let rank: usize = match rank_tokens.as_slice() {
        [t] => t.parse().map_err(|_| invalid("rank is not an integer"))?,
        _ => return Err(invalid("rank line needs one value")),
    };
    if rank != 2 && rank != 3 {
        return Err(invalid(format!("rank must be 2 or 3, found {rank}")));
    }

    let kind_tokens = keyed(lines.next(), "kind")?;
    let kind = match kind_tokens.as_slice() {
        [name] => kind_from_name(name)
            .ok_or_else(|| invalid(format!("unknown transform kind '{name}'")))?,
        _ => return Err(invalid("kind line needs one value")),
    };

    let param_tokens = keyed(lines.next(), "params")?;
    let (count, values) = param_tokens
        .split_first()
        .ok_or_else(|| invalid("params line needs a count"))?;
    let count: usize = count
        .parse()
        .map_err(|_| invalid("params count is not an integer"))?;
    let expected = param_count(kind, rank);
    if count != expected || values.len() != count {
        return Err(invalid(format!(
            "{} needs {expected} parameters, file has {count} (with {} values)",
            kind_name(kind),
            values.len()
        )));
    }
    let params = values
        .iter()
        .map(|t| number(t, "params"))
        .collect::<io::Result<Vec<f64>>>()?;

    match lines.next() {
        Some("matrix") => {}
        _ => return Err(invalid("missing 'matrix' line")),
    }
    let mut matrix = Vec::with_capacity(rank * rank);
    for _ in 0..rank {
        let row = lines
            .next()
            .ok_or_else(|| invalid("matrix has too few rows"))?;
        let cells: Vec<&str> = row.split_whitespace().collect();
        if cells.len() != rank {
            return Err(invalid(format!(
                "matrix row '{row}' should have {rank} values"
            )));
        }
        for c in cells {
            matrix.push(number(c, "matrix")?);
        }
    }

    let offset_tokens = keyed(lines.next(), "offset")?;
    if offset_tokens.len() != rank {
        return Err(invalid(format!("offset needs {rank} values")));
    }
    let offset = offset_tokens
        .iter()
        .map(|t| number(t, "offset"))
        .collect::<io::Result<Vec<f64>>>()?;

    let transform = Affine::new(rank, matrix, offset).map_err(|e| invalid(e.to_string()))?;
    Ok(SavedTransform {
        kind,
        params,
        transform,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(kind: TransformKind, rank: usize) -> SavedTransform {
        let params: Vec<f64> = (0..param_count(kind, rank))
            .map(|i| 0.1 * (i as f64) - 0.3 + 1.0 / 3.0)
            .collect();
        let matrix: Vec<f64> = (0..rank * rank).map(|i| 1.0 / (i as f64 + 2.0)).collect();
        let offset: Vec<f64> = (0..rank).map(|i| -2.5e-7 * i as f64 + 1e3).collect();
        SavedTransform {
            kind,
            params,
            transform: Affine::new(rank, matrix, offset).unwrap(),
        }
    }

    #[test]
    fn every_kind_round_trips_exactly() {
        for kind in [
            TransformKind::Translation,
            TransformKind::Rigid,
            TransformKind::Similarity,
            TransformKind::Affine,
        ] {
            for rank in [2, 3] {
                let saved = sample(kind, rank);
                let text = encode(&saved);
                let back = decode(&text).unwrap();
                assert_eq!(back, saved, "{kind:?} rank {rank}\n{text}");
            }
        }
    }

    #[test]
    fn file_has_the_documented_layout() {
        let saved = sample(TransformKind::Translation, 2);
        let text = encode(&saved);
        let first: Vec<&str> = text.lines().take(3).collect();
        assert_eq!(first, ["tpt-transform 1", "rank 2", "kind translation"]);
        assert!(text.lines().any(|l| l == "matrix"));
        assert!(text.lines().last().unwrap().starts_with("offset "));
    }

    #[test]
    fn bad_input_is_rejected() {
        let good = encode(&sample(TransformKind::Rigid, 2));
        assert!(decode(&good.replace("tpt-transform 1", "tpt-transform 2")).is_err());
        assert!(decode(&good.replace("kind rigid", "kind spline")).is_err());
        assert!(decode(&good.replace("kind rigid", "kind affine")).is_err());
        assert!(decode(&good.replace("rank 2", "rank 4")).is_err());
        assert!(decode(&good.replace("params 3", "params 2")).is_err());
        assert!(decode(&good.replace("offset", "shift")).is_err());
        let nan = good.replace("offset", "offset NaN");
        assert!(decode(&nan).is_err());
        let truncated: String = good.lines().take(4).collect::<Vec<_>>().join("\n");
        assert!(decode(&truncated).is_err());
    }

    #[test]
    fn file_round_trip_uses_save_and_load() {
        let saved = sample(TransformKind::Similarity, 3);
        let path =
            std::env::temp_dir().join(format!("tpt-transform-test-{}.txt", std::process::id()));
        save_transform(&path, &saved).unwrap();
        let loaded = load_transform(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(loaded, saved);
    }
}
