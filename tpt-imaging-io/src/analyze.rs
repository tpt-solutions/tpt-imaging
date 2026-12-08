//! Analyze 7.5 header (`.hdr`) and image (`.img`) pairs.
//!
//! Limitation: the Analyze orientation byte is ignored. Images are read with
//! identity direction and zero origin, and written with the same. Verify
//! orientation against reference data before relying on Analyze geometry.

use byteorder::{ByteOrder, LittleEndian};
use tpt_imaging_core::{Geometry, Pixel};

use crate::datatype::{DataType, Endian};
use crate::error::{invalid, Result};
use crate::{Format, Parsed};

const HEADER_LEN: usize = 348;

/// Parses a 348-byte Analyze header. The payload lives in the `.img` file.
pub(crate) fn parse(hdr: &[u8]) -> Result<Parsed> {
    if hdr.len() < HEADER_LEN {
        return invalid("Analyze header is shorter than 348 bytes");
    }
    let endian = if LittleEndian::read_i32(&hdr[0..4]) == HEADER_LEN as i32 {
        Endian::Little
    } else if byteorder::BigEndian::read_i32(&hdr[0..4]) == HEADER_LEN as i32 {
        Endian::Big
    } else {
        return invalid("Analyze sizeof_hdr is not 348");
    };
    let i16_at = |o: usize| match endian {
        Endian::Little => LittleEndian::read_i16(&hdr[o..o + 2]),
        Endian::Big => byteorder::BigEndian::read_i16(&hdr[o..o + 2]),
    };
    let f32_at = |o: usize| {
        f64::from(match endian {
            Endian::Little => LittleEndian::read_f32(&hdr[o..o + 4]),
            Endian::Big => byteorder::BigEndian::read_f32(&hdr[o..o + 4]),
        })
    };

    let ndim = i16_at(40);
    if !(1..=7).contains(&ndim) {
        return invalid(format!("Analyze dim[0] = {ndim} is outside 1..=7"));
    }
    let n = ndim as usize;
    let mut shape = Vec::with_capacity(n);
    for i in 0..n {
        let d = i16_at(42 + 2 * i);
        if d < 1 {
            return invalid(format!("Analyze dimension {d} must be positive"));
        }
        shape.push(d as usize);
    }
    let datatype = DataType::from_analyze_code(i16_at(70))?;
    let spacing: Vec<f64> = (0..n)
        .map(|i| {
            let v = f32_at(76 + 4 * (i + 1));
            if v.is_finite() && v > 0.0 {
                v
            } else {
                1.0
            }
        })
        .collect();
    let mut dir = vec![0.0; n * n];
    for k in 0..n {
        dir[k * n + k] = 1.0;
    }
    let description = String::from_utf8_lossy(&hdr[148..228])
        .trim_end_matches('\0')
        .trim()
        .to_string();

    Ok(Parsed {
        format: Format::Analyze,
        shape,
        datatype,
        geometry: Geometry::new(spacing, vec![0.0; n], dir)?,
        description,
        endian,
        data_offset: 0,
        scale: None,
        data_file: None,
        gzip_data: false,
    })
}

/// Builds a 348-byte little-endian Analyze header for an image.
pub(crate) fn header<T: Pixel>(
    image: &tpt_imaging_core::Image<T>,
    dt: DataType,
) -> Result<Vec<u8>> {
    let n = image.rank();
    if !(1..=7).contains(&n) {
        return crate::error::unsupported("Analyze supports 1 to 7 dimensions");
    }
    if image.shape().iter().any(|&d| d > i16::MAX as usize) {
        return crate::error::unsupported("dimension too large for Analyze");
    }
    let mut h = vec![0u8; HEADER_LEN];
    LittleEndian::write_i32(&mut h[0..4], HEADER_LEN as i32);
    LittleEndian::write_i16(&mut h[40..42], n as i16);
    for i in 0..7 {
        let d = if i < n { image.shape()[i] as i16 } else { 1 };
        LittleEndian::write_i16(&mut h[42 + 2 * i..44 + 2 * i], d);
    }
    LittleEndian::write_i16(&mut h[70..72], dt.analyze_code()?);
    LittleEndian::write_i16(&mut h[72..74], (dt.size() * 8) as i16);
    let spacing = image.geometry().spacing();
    for i in 0..7 {
        let v = if i < n { spacing[i] } else { 1.0 };
        LittleEndian::write_f32(&mut h[80 + 4 * i..84 + 4 * i], v as f32);
    }
    let desc = b"tpt-imaging";
    h[148..148 + desc.len()].copy_from_slice(desc);
    Ok(h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build_image;
    use tpt_imaging_core::Image;

    #[test]
    fn round_trip_header_and_payload() {
        let mut img = Image::from_vec(&[4, 3], (0..12).map(|v| v as i16 - 6).collect()).unwrap();
        img.set_geometry(
            Geometry::new(vec![0.5, 2.0], vec![0.0, 0.0], vec![1.0, 0.0, 0.0, 1.0]).unwrap(),
        )
        .unwrap();
        let mut bytes = header(&img, DataType::I16).unwrap();
        bytes.extend(crate::datatype::encode(
            DataType::I16,
            Endian::Little,
            img.data(),
        ));
        let info = parse(&bytes).unwrap();
        assert_eq!(info.format, Format::Analyze);
        assert_eq!(info.shape, vec![4, 3]);
        assert_eq!(info.geometry.spacing(), &[0.5, 2.0]);
        let back: Image<i16> = build_image(&info, &bytes[HEADER_LEN..]).unwrap();
        assert_eq!(back.data(), img.data());
    }

    #[test]
    fn unrepresentable_types_are_rejected() {
        let img = Image::from_vec(&[2], vec![1u16, 2]).unwrap();
        assert!(header(&img, DataType::U16).is_err());
    }
}
