//! NRRD (Nearly Raw Raster Data) reader and writer.
//!
//! Supports `raw` and `gzip` encodings, attached and detached data files,
//! and `space directions` / `space origin` in either RAS or LPS space. Writes
//! use raw, little-endian, RAS, attached or detached.
//!
//! Not supported: `text`/`ascii` encoding, `LIST` data files, and `kinds`
//! beyond ignoring them. Axes marked `none` get unit-length identity columns.

use std::fmt::Write as _;

use tpt_imaging_core::{Geometry, Image, Pixel};

const WRITE_OK: &str = "writing to a String cannot fail";

use crate::datatype::{self, DataType, Endian};
use crate::error::{invalid, unsupported, Result};
use crate::{Format, Parsed};

/// Whether `bytes` starts with an NRRD magic line.
pub(crate) fn is_nrrd(bytes: &[u8]) -> bool {
    bytes.starts_with(b"NRRD000")
}

/// Splits `bytes` into (header end, data start) at the first blank line.
fn split_header(bytes: &[u8]) -> Option<(usize, usize)> {
    if let Some(i) = find(bytes, b"\n\n") {
        return Some((i, i + 2));
    }
    find(bytes, b"\r\n\r\n").map(|i| (i, i + 4))
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Parses a `(a,b,c) (d,e,f) none` list into optional vectors.
fn parse_vector_list(s: &str) -> Result<Vec<Option<Vec<f64>>>> {
    let mut out = Vec::new();
    let mut rest = s.trim();
    while !rest.is_empty() {
        if let Some(stripped) = rest.strip_prefix('(') {
            let Some(end) = stripped.find(')') else {
                return invalid("unterminated vector in NRRD field");
            };
            let v: Result<Vec<f64>> = stripped[..end]
                .split(',')
                .map(|t| {
                    t.trim()
                        .parse::<f64>()
                        .map_err(|_| crate::error::Error::Invalid(format!("bad number '{t}'")))
                })
                .collect();
            out.push(Some(v?));
            rest = stripped[end + 1..].trim_start();
        } else {
            let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
            let token = &rest[..end];
            if token != "none" {
                return invalid(format!("unexpected token '{token}' in NRRD vector list"));
            }
            out.push(None);
            rest = rest[end..].trim_start();
        }
    }
    Ok(out)
}

/// Parses an NRRD header and returns the layout. Payload bytes are not decoded.
#[allow(clippy::too_many_lines)]
pub(crate) fn parse(bytes: &[u8]) -> Result<Parsed> {
    let Some((header_end, data_start)) = split_header(bytes) else {
        return invalid("NRRD header has no terminating blank line");
    };
    let Ok(header) = std::str::from_utf8(&bytes[..header_end]) else {
        return invalid("NRRD header is not valid UTF-8");
    };

    let mut fields: Vec<(String, String)> = Vec::new();
    for line in header.lines().skip(1) {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() || line.starts_with('#') || line.contains(":=") {
            continue;
        }
        if let Some(i) = line.find(':') {
            fields.push((
                line[..i].trim().to_lowercase(),
                line[i + 1..].trim().to_string(),
            ));
        }
    }
    let get = |key: &str| {
        fields
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    };

    let n: usize = match get("dimension").and_then(|v| v.parse().ok()) {
        Some(d) if d >= 1 => d,
        _ => return invalid("NRRD 'dimension' is missing or invalid"),
    };
    let datatype = match get("type") {
        Some(t) => DataType::from_nrrd_name(t)?,
        None => return invalid("NRRD 'type' is missing"),
    };
    let gzip = match get("encoding").map(str::to_lowercase).as_deref() {
        Some("raw") => false,
        Some("gzip" | "gz") => true,
        Some(other) => return unsupported(format!("NRRD encoding '{other}'")),
        None => return invalid("NRRD 'encoding' is missing"),
    };
    let endian = match get("endian").map(str::to_lowercase).as_deref() {
        Some("big") => Endian::Big,
        _ => Endian::Little,
    };
    let shape: Vec<usize> = match get("sizes") {
        Some(s) => {
            let v: std::result::Result<Vec<usize>, _> =
                s.split_whitespace().map(str::parse).collect();
            match v {
                Ok(v) if v.len() == n && v.iter().all(|&d| d > 0) => v,
                _ => return invalid("NRRD 'sizes' does not match 'dimension'"),
            }
        }
        None => return invalid("NRRD 'sizes' is missing"),
    };

    let lps = get("space").is_some_and(|s| {
        let s = s.to_lowercase();
        s.starts_with("left-posterior-superior") || s == "lps"
    });

    let dirs = match get("space directions") {
        Some(s) => parse_vector_list(s)?,
        None => Vec::new(),
    };
    let spacings: Vec<f64> = get("spacings")
        .map(|s| {
            s.split_whitespace()
                .map(|t| t.parse::<f64>().unwrap_or(f64::NAN))
                .collect()
        })
        .unwrap_or_default();
    let origin_vec = match get("space origin") {
        Some(s) => parse_vector_list(s)?
            .into_iter()
            .next()
            .flatten()
            .unwrap_or_default(),
        None => Vec::new(),
    };

    let mut spacing = vec![1.0; n];
    let mut origin = vec![0.0; n];
    let mut dir = vec![0.0; n * n];
    let sign_xy = if lps { -1.0 } else { 1.0 };
    for k in 0..n {
        let col = dirs.get(k).cloned().flatten();
        if let Some(v) = col {
            let norm = libm::sqrt(v.iter().map(|x| x * x).sum::<f64>());
            if norm <= 0.0 {
                return invalid("NRRD space direction vector has zero length");
            }
            spacing[k] = norm;
            for r in 0..n {
                let comp = v.get(r).copied().unwrap_or(0.0) / norm;
                dir[r * n + k] = if r < 2 { sign_xy * comp } else { comp };
            }
        } else {
            if let Some(&s) = spacings.get(k) {
                if s.is_finite() && s > 0.0 {
                    spacing[k] = s;
                }
            }
            dir[k * n + k] = 1.0;
        }
    }
    for r in 0..n {
        let o = origin_vec.get(r).copied().unwrap_or(0.0);
        origin[r] = if r < 2 { sign_xy * o } else { o };
    }
    let geometry = Geometry::new(spacing, origin, dir)?;

    let detached = get("data file")
        .or_else(|| get("datafile"))
        .map(str::to_string);
    let data_offset = match &detached {
        Some(_) => match get("byte skip").map(str::parse::<i64>) {
            Some(Ok(s)) if s >= 0 => s as usize,
            Some(Ok(_)) => return unsupported("NRRD 'byte skip' = -1"),
            _ => 0,
        },
        None => data_start,
    };

    Ok(Parsed {
        format: Format::Nrrd,
        shape,
        datatype,
        geometry,
        description: get("content").unwrap_or("").to_string(),
        endian,
        data_offset,
        scale: None,
        data_file: detached,
        gzip_data: gzip,
    })
}

/// Builds the NRRD header text for an image. Raw, little-endian, RAS space.
pub(crate) fn header<T: Pixel>(image: &Image<T>, dt: DataType, data_file: Option<&str>) -> Vec<u8> {
    let n = image.rank();
    let g = image.geometry();
    let spacing = g.spacing();
    let dir = g.direction();
    let origin = g.origin();

    let mut s = String::new();
    s.push_str("NRRD0004\n# Created by tpt-imaging\n");
    writeln!(s, "type: {}", dt.nrrd_name()).expect(WRITE_OK);
    writeln!(s, "dimension: {n}").expect(WRITE_OK);
    s.push_str("space: right-anterior-superior\n");
    let sizes: Vec<String> = image.shape().iter().map(ToString::to_string).collect();
    writeln!(s, "sizes: {}", sizes.join(" ")).expect(WRITE_OK);

    let mut vectors = Vec::new();
    for k in 0..n {
        if k < 3 {
            let comps: Vec<String> = (0..3)
                .map(|r| {
                    let v = if r < n {
                        dir[r * n + k] * spacing[k]
                    } else {
                        0.0
                    };
                    format!("{v}")
                })
                .collect();
            vectors.push(format!("({})", comps.join(",")));
        } else {
            vectors.push("none".to_string());
        }
    }
    writeln!(s, "space directions: {}", vectors.join(" ")).expect(WRITE_OK);
    let o: Vec<String> = (0..3)
        .map(|r| format!("{}", if r < n { origin[r] } else { 0.0 }))
        .collect();
    writeln!(s, "space origin: ({})", o.join(",")).expect(WRITE_OK);
    s.push_str("encoding: raw\nendian: little\n");
    if let Some(name) = data_file {
        writeln!(s, "data file: {name}").expect(WRITE_OK);
    }
    s.push('\n');
    s.into_bytes()
}

/// Encodes the raw voxel payload (little-endian).
pub(crate) fn payload<T: Pixel>(image: &Image<T>, dt: DataType) -> Vec<u8> {
    datatype::encode(dt, Endian::Little, image.data())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build_image;

    fn sample() -> Image<u16> {
        let mut img = Image::from_vec(&[3, 2, 2], (0..12).map(|v| v as u16 * 7).collect()).unwrap();
        img.set_geometry(
            Geometry::new(
                vec![1.5, 2.0, 3.0],
                vec![4.0, -5.0, 6.0],
                vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            )
            .unwrap(),
        )
        .unwrap();
        img
    }

    #[test]
    fn attached_round_trip() {
        let img = sample();
        let mut bytes = header(&img, DataType::U16, None);
        bytes.extend(payload(&img, DataType::U16));
        let info = parse(&bytes).unwrap();
        assert_eq!(info.shape, vec![3, 2, 2]);
        assert_eq!(info.datatype, DataType::U16);
        let back: Image<u16> = build_image(&info, &bytes[info.data_offset..]).unwrap();
        assert_eq!(back.data(), img.data());
        assert_eq!(back.geometry().spacing(), &[1.5, 2.0, 3.0]);
        assert_eq!(back.geometry().origin(), &[4.0, -5.0, 6.0]);
    }

    #[test]
    fn detached_header_points_at_data_file() {
        let img = sample();
        let header_bytes = header(&img, DataType::U16, Some("vol.raw"));
        let info = parse(&header_bytes).unwrap();
        assert_eq!(info.data_file.as_deref(), Some("vol.raw"));
        assert_eq!(info.data_offset, 0);
    }

    #[test]
    fn lps_space_is_converted_to_ras() {
        let text = b"NRRD0004\ntype: uint8\ndimension: 3\nspace: left-posterior-superior\n\
sizes: 2 2 2\nspace directions: (1,0,0) (0,1,0) (0,0,1)\nspace origin: (10,20,30)\n\
encoding: raw\n\n\x01\x02\x03\x04\x05\x06\x07\x08";
        let info = parse(text).unwrap();
        assert_eq!(info.geometry.origin(), &[-10.0, -20.0, 30.0]);
        assert_eq!(info.geometry.direction()[0], -1.0);
    }

    #[test]
    fn rejects_bad_headers() {
        assert!(parse(b"NRRD0004\ntype: uint8\n").is_err());
        assert!(
            parse(b"NRRD0004\ntype: uint8\ndimension: 2\nsizes: 2\nencoding: raw\n\n").is_err()
        );
    }
}
