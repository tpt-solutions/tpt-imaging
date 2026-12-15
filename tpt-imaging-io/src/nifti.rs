//! NIfTI-1 and NIfTI-2 headers and payloads.
//!
//! Header offsets follow the NIfTI-1 and NIfTI-2 specifications. Reading
//! supports both byte orders. Writing always produces little-endian files.
//!
//! Known limitation: these offsets are checked by round-trip tests in this
//! crate, but not yet against reference files written by other tools.

use byteorder::{BigEndian, ByteOrder, LittleEndian};
use tpt_imaging_core::{Geometry, Image, Pixel};

use crate::datatype::{self, DataType, Endian};
use crate::error::{invalid, unsupported, Result};
use crate::{Format, Parsed};

const V1_HEADER: usize = 348;
const V2_HEADER: usize = 540;

/// Whether `bytes` carries a NIfTI-1 or NIfTI-2 magic string.
pub(crate) fn is_nifti(bytes: &[u8]) -> bool {
    (bytes.len() >= 8 && &bytes[4..8] == b"n+2\0")
        || (bytes.len() >= 348 && matches!(&bytes[344..348], b"n+1\0" | b"ni1\0"))
}

/// Endian-aware reader over a header buffer. Callers check the length first.
struct Rd<'a> {
    b: &'a [u8],
    e: Endian,
}

impl Rd<'_> {
    fn i16(&self, o: usize) -> i16 {
        let s = &self.b[o..o + 2];
        match self.e {
            Endian::Little => LittleEndian::read_i16(s),
            Endian::Big => BigEndian::read_i16(s),
        }
    }
    fn i32(&self, o: usize) -> i32 {
        let s = &self.b[o..o + 4];
        match self.e {
            Endian::Little => LittleEndian::read_i32(s),
            Endian::Big => BigEndian::read_i32(s),
        }
    }
    fn i64(&self, o: usize) -> i64 {
        let s = &self.b[o..o + 8];
        match self.e {
            Endian::Little => LittleEndian::read_i64(s),
            Endian::Big => BigEndian::read_i64(s),
        }
    }
    fn f32(&self, o: usize) -> f64 {
        let s = &self.b[o..o + 4];
        f64::from(match self.e {
            Endian::Little => LittleEndian::read_f32(s),
            Endian::Big => BigEndian::read_f32(s),
        })
    }
    fn f64(&self, o: usize) -> f64 {
        let s = &self.b[o..o + 8];
        match self.e {
            Endian::Little => LittleEndian::read_f64(s),
            Endian::Big => BigEndian::read_f64(s),
        }
    }
    fn text(&self, o: usize, len: usize) -> String {
        let raw = &self.b[o..o + len];
        let end = raw.iter().position(|&c| c == 0).unwrap_or(len);
        String::from_utf8_lossy(&raw[..end]).trim().to_string()
    }
}

/// Parses a NIfTI-1 or NIfTI-2 header. Data is not read.
#[allow(clippy::too_many_lines)]
pub(crate) fn parse(bytes: &[u8]) -> Result<Parsed> {
    let (version, endian, hlen) = detect(bytes)?;
    if bytes.len() < hlen {
        return invalid("file is shorter than its NIfTI header");
    }
    let r = Rd {
        b: bytes,
        e: endian,
    };

    let (
        ndim,
        dims,
        dt_code,
        pixdim,
        vox,
        slope,
        inter,
        description,
        qform,
        sform,
        quat,
        qoff,
        srow,
    ) = if version == 1 {
        let ndim = i64::from(r.i16(40));
        let dims: Vec<i64> = (0..7).map(|i| i64::from(r.i16(42 + 2 * i))).collect();
        let pixdim: Vec<f64> = (0..8).map(|i| r.f32(76 + 4 * i)).collect();
        let srow = [
            [r.f32(280), r.f32(284), r.f32(288), r.f32(292)],
            [r.f32(296), r.f32(300), r.f32(304), r.f32(308)],
            [r.f32(312), r.f32(316), r.f32(320), r.f32(324)],
        ];
        (
            ndim,
            dims,
            i64::from(r.i16(70)),
            pixdim,
            r.f32(108),
            r.f32(112),
            r.f32(116),
            r.text(148, 80),
            i64::from(r.i16(252)),
            i64::from(r.i16(254)),
            [r.f32(256), r.f32(260), r.f32(264)],
            [r.f32(268), r.f32(272), r.f32(276)],
            srow,
        )
    } else {
        let ndim = r.i64(16);
        let dims: Vec<i64> = (0..7).map(|i| r.i64(24 + 8 * i)).collect();
        let pixdim: Vec<f64> = (0..8).map(|i| r.f64(104 + 8 * i)).collect();
        let srow = [
            [r.f64(400), r.f64(408), r.f64(416), r.f64(424)],
            [r.f64(432), r.f64(440), r.f64(448), r.f64(456)],
            [r.f64(464), r.f64(472), r.f64(480), r.f64(488)],
        ];
        (
            ndim,
            dims,
            i64::from(r.i16(12)),
            pixdim,
            r.i64(168) as f64,
            r.f64(176),
            r.f64(184),
            r.text(240, 80),
            i64::from(r.i32(344)),
            i64::from(r.i32(348)),
            [r.f64(352), r.f64(360), r.f64(368)],
            [r.f64(376), r.f64(384), r.f64(392)],
            srow,
        )
    };

    if !(1..=7).contains(&ndim) {
        return invalid(format!("NIfTI dim[0] = {ndim} is outside 1..=7"));
    }
    let n = ndim as usize;
    let mut shape = Vec::with_capacity(n);
    for &d in &dims[..n] {
        if d < 1 {
            return invalid(format!("NIfTI dimension {d} must be positive"));
        }
        shape.push(d as usize);
    }
    let datatype = DataType::from_nifti_code(dt_code as i16)?;
    let geometry = build_geometry(n, &pixdim, qform, sform, &quat, &qoff, &srow)?;

    let vox_offset = if vox.is_finite() && vox > 0.0 {
        vox as usize
    } else {
        0
    };
    let data_offset = vox_offset.max(hlen);
    let scale = if slope.is_finite() && slope != 0.0 {
        Some((slope, if inter.is_finite() { inter } else { 0.0 }))
    } else {
        None
    };

    Ok(Parsed {
        format: if version == 1 {
            Format::Nifti1
        } else {
            Format::Nifti2
        },
        shape,
        datatype,
        geometry,
        description,
        endian,
        data_offset,
        scale,
        data_file: None,
        gzip_data: false,
    })
}

/// Returns (version, byte order, header length) from the magic and `sizeof_hdr`.
fn detect(bytes: &[u8]) -> Result<(u8, Endian, usize)> {
    if bytes.len() >= 8 && &bytes[4..8] == b"n+2\0" {
        let le = LittleEndian::read_i32(&bytes[0..4]);
        let endian = if le == V2_HEADER as i32 {
            Endian::Little
        } else {
            Endian::Big
        };
        return Ok((2, endian, V2_HEADER));
    }
    if bytes.len() >= 348 && matches!(&bytes[344..348], b"n+1\0" | b"ni1\0") {
        let le = LittleEndian::read_i32(&bytes[0..4]);
        let endian = if le == V1_HEADER as i32 {
            Endian::Little
        } else {
            Endian::Big
        };
        return Ok((1, endian, V1_HEADER));
    }
    invalid("missing NIfTI magic string")
}

/// Derives the physical geometry, preferring sform, then qform, then pixdim.
fn build_geometry(
    n: usize,
    pixdim: &[f64],
    qform: i64,
    sform: i64,
    quat: &[f64; 3],
    qoff: &[f64; 3],
    srow: &[[f64; 4]; 3],
) -> Result<Geometry> {
    let sp = n.min(3);
    let positive_or_one = |v: f64| if v.is_finite() && v > 0.0 { v } else { 1.0 };
    let mut spacing: Vec<f64> = (0..n).map(|k| positive_or_one(pixdim[k + 1])).collect();
    let mut origin = vec![0.0; n];
    let mut dir = vec![0.0; n * n];
    for k in 0..n {
        dir[k * n + k] = 1.0;
    }

    if sform > 0 {
        for k in 0..sp {
            let col: Vec<f64> = (0..sp).map(|r| srow[r][k]).collect();
            let norm = libm::sqrt(col.iter().map(|v| v * v).sum::<f64>());
            if norm > 0.0 {
                spacing[k] = norm;
                for (r, v) in col.iter().enumerate() {
                    dir[r * n + k] = v / norm;
                }
            }
        }
        for r in 0..sp {
            origin[r] = srow[r][3];
        }
    } else if qform > 0 {
        let (b, c, d) = (quat[0], quat[1], quat[2]);
        let a2 = 1.0 - (b * b + c * c + d * d);
        let a = if a2 > 0.0 { libm::sqrt(a2) } else { 0.0 };
        let rot = [
            [
                a * a + b * b - c * c - d * d,
                2.0 * (b * c - a * d),
                2.0 * (b * d + a * c),
            ],
            [
                2.0 * (b * c + a * d),
                a * a + c * c - b * b - d * d,
                2.0 * (c * d - a * b),
            ],
            [
                2.0 * (b * d - a * c),
                2.0 * (c * d + a * b),
                a * a + d * d - b * b - c * c,
            ],
        ];
        let qfac = if pixdim[0] < 0.0 { -1.0 } else { 1.0 };
        for k in 0..sp {
            for r in 0..sp {
                let mut v = rot[r][k];
                if k == 2 {
                    v *= qfac;
                }
                dir[r * n + k] = v;
            }
        }
        origin[..sp].copy_from_slice(&qoff[..sp]);
    }
    Ok(Geometry::new(spacing, origin, dir)?)
}

/// A NIfTI header extension: an application-defined code and its payload.
///
/// Extensions sit between the header and the voxel data. The standard requires
/// each block to be a multiple of 16 bytes, so the payload is zero-padded when
/// written. A read therefore returns the padded length, because the file does
/// not record the true length.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NiftiExtension {
    /// Extension code (`ecode`). Codes are assigned by the NIfTI project.
    pub code: i32,
    /// Payload bytes.
    pub data: Vec<u8>,
}

/// Serialises extension blocks, little-endian, each padded to a 16-byte multiple.
fn extension_bytes(exts: &[NiftiExtension]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for e in exts {
        let total = (8 + e.data.len()).div_ceil(16) * 16;
        if total > i32::MAX as usize {
            return unsupported("NIfTI header extension is too large");
        }
        let mut block = vec![0u8; total];
        LittleEndian::write_i32(&mut block[0..4], total as i32);
        LittleEndian::write_i32(&mut block[4..8], e.code);
        block[8..8 + e.data.len()].copy_from_slice(&e.data);
        out.extend_from_slice(&block);
    }
    Ok(out)
}

/// Reads the extension blocks from the bytes of a NIfTI-1 or NIfTI-2 file.
/// Returns an empty list when the extension flag is clear.
pub(crate) fn extensions(bytes: &[u8]) -> Result<Vec<NiftiExtension>> {
    let (_, endian, hlen) = detect(bytes)?;
    if bytes.len() < hlen + 4 || bytes[hlen] == 0 {
        return Ok(Vec::new());
    }
    let end = parse(bytes)?.data_offset.min(bytes.len());
    let r = Rd {
        b: bytes,
        e: endian,
    };
    let mut out = Vec::new();
    let mut pos = hlen + 4;
    while pos + 8 <= end {
        let esize = r.i32(pos);
        if esize < 8 || esize % 16 != 0 || pos + esize as usize > end {
            return invalid("NIfTI header extension block is malformed");
        }
        let size = esize as usize;
        out.push(NiftiExtension {
            code: r.i32(pos + 4),
            data: bytes[pos + 8..pos + size].to_vec(),
        });
        pos += size;
    }
    Ok(out)
}

/// Serialises an image as NIfTI-1 (`version == 1`) or NIfTI-2 (`version == 2`).
pub(crate) fn encode<T: Pixel>(image: &Image<T>, dt: DataType, version: u8) -> Result<Vec<u8>> {
    encode_scaled(image, dt, version, None)
}

/// Like [`encode`], with an optional `(slope, intercept)` scale. Each value `v` is
/// stored as `(v - intercept) / slope`, rounded and saturated into `dt`, and the
/// scale is written to the header so that readers recover `raw * slope + intercept`.
pub(crate) fn encode_scaled<T: Pixel>(
    image: &Image<T>,
    dt: DataType,
    version: u8,
    scale: Option<(f64, f64)>,
) -> Result<Vec<u8>> {
    encode_full(image, dt, version, scale, &[])
}

/// [`encode_scaled`] with header extensions written between the header and the voxels.
pub(crate) fn encode_full<T: Pixel>(
    image: &Image<T>,
    dt: DataType,
    version: u8,
    scale: Option<(f64, f64)>,
    exts: &[NiftiExtension],
) -> Result<Vec<u8>> {
    let mut h = header_full(image.shape(), image.geometry(), dt, version, scale, exts)?;
    match scale {
        None => h.extend_from_slice(&datatype::encode(dt, Endian::Little, image.data())),
        Some((slope, inter)) => {
            let raw: Vec<f64> = image
                .data()
                .iter()
                .map(|v| (v.to_f64() - inter) / slope)
                .collect();
            h.extend_from_slice(&datatype::encode(dt, Endian::Little, &raw));
        }
    }
    Ok(h)
}

/// Builds a little-endian NIfTI header for a volume of `shape` with `geometry`.
/// The result ends with the 4-byte extension slot, so voxel data starts at the
/// returned length. Used by the in-memory and the streaming writers.
pub(crate) fn header(shape: &[usize], g: &Geometry, dt: DataType, version: u8) -> Result<Vec<u8>> {
    header_scaled(shape, g, dt, version, None)
}

/// [`header`] with an optional `(slope, intercept)` scale stored in the header.
pub(crate) fn header_scaled(
    shape: &[usize],
    g: &Geometry,
    dt: DataType,
    version: u8,
    scale: Option<(f64, f64)>,
) -> Result<Vec<u8>> {
    header_full(shape, g, dt, version, scale, &[])
}

/// [`header_scaled`] with header extensions. The extension flag is set and the
/// blocks follow the 4-byte slot, so `vox_offset` moves past them.
pub(crate) fn header_full(
    shape: &[usize],
    g: &Geometry,
    dt: DataType,
    version: u8,
    scale: Option<(f64, f64)>,
    exts: &[NiftiExtension],
) -> Result<Vec<u8>> {
    let n = shape.len();
    if !(1..=7).contains(&n) {
        return unsupported("NIfTI supports 1 to 7 dimensions");
    }
    if version == 1 && shape.iter().any(|&d| d > i16::MAX as usize) {
        return unsupported("dimension too large for NIfTI-1 (use NIfTI-2)");
    }
    let hlen = if version == 1 { V1_HEADER } else { V2_HEADER };
    let ext = extension_bytes(exts)?;
    let vox_offset = hlen + 4 + ext.len();
    let mut h = vec![0u8; vox_offset];
    let spacing = g.spacing();
    let origin = g.origin();
    let dir = g.direction();
    let sp = n.min(3);

    // 3x4 affine in RAS+ mm. Unused axes are padded as identity with unit spacing.
    let mut srow = [[0.0f64; 4]; 3];
    for r in 0..3 {
        for c in 0..3 {
            srow[r][c] = if r < sp && c < sp {
                dir[r * n + c] * spacing[c]
            } else if r == c {
                1.0
            } else {
                0.0
            };
        }
        srow[r][3] = if r < sp { origin[r] } else { 0.0 };
    }
    let mut pixdim = [1.0f64; 8];
    pixdim[1..=n].copy_from_slice(&spacing[..n]);
    let bits = (dt.size() * 8) as i16;

    if version == 1 {
        LittleEndian::write_i32(&mut h[0..4], V1_HEADER as i32);
        LittleEndian::write_i16(&mut h[40..42], n as i16);
        for i in 0..7 {
            let d = if i < n { shape[i] as i16 } else { 1 };
            LittleEndian::write_i16(&mut h[42 + 2 * i..44 + 2 * i], d);
        }
        LittleEndian::write_i16(&mut h[70..72], dt.nifti_code());
        LittleEndian::write_i16(&mut h[72..74], bits);
        for (i, v) in pixdim.iter().enumerate() {
            LittleEndian::write_f32(&mut h[76 + 4 * i..80 + 4 * i], *v as f32);
        }
        LittleEndian::write_f32(&mut h[108..112], vox_offset as f32);
        if let Some((slope, inter)) = scale {
            LittleEndian::write_f32(&mut h[112..116], slope as f32); // scl_slope
            LittleEndian::write_f32(&mut h[116..120], inter as f32); // scl_inter
        }
        h[123] = 2; // xyzt_units: millimetres
        write_text(&mut h[148..228], "tpt-imaging");
        LittleEndian::write_i16(&mut h[254..256], 1); // sform_code: scanner
        for r in 0..3 {
            for c in 0..4 {
                let o = 280 + 16 * r + 4 * c;
                LittleEndian::write_f32(&mut h[o..o + 4], srow[r][c] as f32);
            }
        }
        h[344..348].copy_from_slice(b"n+1\0");
    } else {
        LittleEndian::write_i32(&mut h[0..4], V2_HEADER as i32);
        h[4..12].copy_from_slice(b"n+2\0\r\n\x1a\n");
        LittleEndian::write_i16(&mut h[12..14], dt.nifti_code());
        LittleEndian::write_i16(&mut h[14..16], bits);
        for i in 0..7 {
            let d = if i < n { shape[i] as i64 } else { 1 };
            LittleEndian::write_i64(&mut h[16 + 8 * (i + 1)..24 + 8 * (i + 1)], d);
        }
        LittleEndian::write_i64(&mut h[16..24], n as i64);
        for (i, v) in pixdim.iter().enumerate() {
            LittleEndian::write_f64(&mut h[104 + 8 * i..112 + 8 * i], *v);
        }
        LittleEndian::write_i64(&mut h[168..176], vox_offset as i64);
        if let Some((slope, inter)) = scale {
            LittleEndian::write_f64(&mut h[176..184], slope); // scl_slope
            LittleEndian::write_f64(&mut h[184..192], inter); // scl_inter
        }
        write_text(&mut h[240..320], "tpt-imaging");
        LittleEndian::write_i32(&mut h[348..352], 1); // sform_code: scanner
        LittleEndian::write_i32(&mut h[500..504], 2); // xyzt_units: millimetres
        for r in 0..3 {
            for c in 0..4 {
                let o = 400 + 32 * r + 8 * c;
                LittleEndian::write_f64(&mut h[o..o + 8], srow[r][c]);
            }
        }
        h[4..12].copy_from_slice(b"n+2\0\r\n\x1a\n");
    }
    if !ext.is_empty() {
        h[hlen] = 1;
        h[hlen + 4..].copy_from_slice(&ext);
    }

    Ok(h)
}

fn write_text(dst: &mut [u8], s: &str) {
    let n = s.len().min(dst.len() - 1);
    dst[..n].copy_from_slice(&s.as_bytes()[..n]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build_image;

    fn sample() -> Image<f32> {
        let mut img =
            Image::from_vec(&[4, 3, 2], (0..24).map(|v| v as f32 * 0.5).collect()).unwrap();
        img.set_geometry(
            Geometry::new(
                vec![0.9, 1.1, 2.5],
                vec![-30.0, 12.0, 5.0],
                // A 90-degree rotation about z keeps the test non-trivial.
                vec![0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            )
            .unwrap(),
        )
        .unwrap();
        img
    }

    fn round_trip(version: u8) {
        let img = sample();
        let bytes = encode(&img, DataType::F32, version).unwrap();
        let info = parse(&bytes).unwrap();
        assert_eq!(info.shape, vec![4, 3, 2]);
        assert_eq!(info.datatype, DataType::F32);
        let back: Image<f32> = build_image(&info, &bytes[info.data_offset..]).unwrap();
        assert_eq!(back.data(), img.data());
        let (a, b) = (img.geometry(), back.geometry());
        for k in 0..3 {
            assert!(
                (a.spacing()[k] - b.spacing()[k]).abs() < 1e-6,
                "spacing {k}"
            );
            assert!((a.origin()[k] - b.origin()[k]).abs() < 1e-6, "origin {k}");
        }
        for (x, y) in a.direction().iter().zip(b.direction()) {
            assert!((x - y).abs() < 1e-6, "direction");
        }
    }

    #[test]
    fn nifti1_round_trip_preserves_data_and_geometry() {
        round_trip(1);
    }

    #[test]
    fn nifti2_round_trip_preserves_data_and_geometry() {
        round_trip(2);
    }

    #[test]
    fn integer_datatype_is_rounded_and_scaled_back() {
        let img = Image::from_vec(&[3], vec![0u8, 128, 255]).unwrap();
        let bytes = encode(&img, DataType::U8, 1).unwrap();
        let info = parse(&bytes).unwrap();
        let back: Image<f64> = build_image(&info, &bytes[info.data_offset..]).unwrap();
        assert_eq!(back.data(), &[0.0, 128.0, 255.0]);
    }

    #[test]
    fn rejects_non_nifti_bytes() {
        assert!(parse(&[0u8; 400]).is_err());
    }
}
