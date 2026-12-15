//! Image file I/O for tpt-imaging.
//!
//! Image file I/O for tpt-imaging.
//!
//! Reads and writes NIfTI-1 and NIfTI-2 (`.nii`, `.nii.gz`), NRRD (`.nrrd`,
//! `.nhdr` with a detached `.raw`), and Analyze 7.5 (`.hdr` with `.img`).
//! Reads DICOM files and series directories through [`dicom`]. Every parser is
//! pure Rust and no C or C++ library is linked.
//!
//! Format is detected from file contents, not only the extension. Gzip
//! compression is detected from its magic bytes.
//!
//! ```no_run
//! use tpt_imaging_io::{read_image, write_image, DataType};
//!
//! let img = read_image::<f32>("brain.nii.gz").unwrap();
//! write_image("brain.nrrd", &img, DataType::F32).unwrap();
//! ```
//!
//! Known gaps: Analyze orientation is not applied, and [`read_image`] loads
//! whole files. For bounded memory use [`SlabReader`] and [`NiftiWriter`].
//! DICOM JPEG-LS, JPEG 2000 and progressive JPEG transfer syntaxes are not decoded.

#![cfg_attr(not(feature = "mmap"), forbid(unsafe_code))]
#![cfg_attr(feature = "mmap", deny(unsafe_code))]
#![deny(missing_docs)]

use std::fmt;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use tpt_imaging_core::{Geometry, Image, Pixel};

mod analyze;
mod datatype;
pub mod dicom;
mod displacement;
mod error;
mod jpeg;
#[cfg(feature = "mmap")]
#[allow(unsafe_code)]
mod mmap;
mod nifti;
mod nrrd;
mod slab;

pub use datatype::DataType;
pub use dicom::{
    is_dicom, is_dicom_file, list_dicom_series, read_dicom_bytes, read_dicom_file,
    read_dicom_series, DicomMetadata, DicomOptions, DicomSeries, PatientTags, SeriesSummary,
    TransferSyntax,
};
pub use displacement::{read_displacement, write_displacement};
pub use error::{Error, Result};
#[cfg(feature = "mmap")]
pub use mmap::MappedVolume;
pub use nifti::NiftiExtension;
pub use slab::{NiftiWriter, SlabReader};

use datatype::Endian;

/// A supported on-disk image format.
///
/// ```
/// use tpt_imaging_io::Format;
/// assert_eq!(Format::Nifti1.to_string(), "NIfTI-1");
/// assert_ne!(Format::Nrrd, Format::Analyze);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// NIfTI-1 single file (`.nii`, optionally gzipped).
    Nifti1,
    /// NIfTI-2 single file (`.nii`, optionally gzipped).
    Nifti2,
    /// NRRD (`.nrrd` attached, or `.nhdr` detached).
    Nrrd,
    /// Analyze 7.5 header and image pair (`.hdr` and `.img`).
    Analyze,
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Format::Nifti1 => "NIfTI-1",
            Format::Nifti2 => "NIfTI-2",
            Format::Nrrd => "NRRD",
            Format::Analyze => "Analyze 7.5",
        })
    }
}

/// Header-level description of an image file. No voxel data is decoded.
///
/// ```no_run
/// let info = tpt_imaging_io::inspect("scan.nii.gz")?;
/// println!("{} {:?} gzip={}", info.format, info.shape, info.gzip);
/// # Ok::<(), tpt_imaging_io::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ImageInfo {
    /// Format the file was detected as.
    pub format: Format,
    /// Size of each axis.
    pub shape: Vec<usize>,
    /// Stored voxel type.
    pub datatype: DataType,
    /// Physical geometry (RAS+ millimetres).
    pub geometry: Geometry,
    /// Free-text description from the header, possibly empty.
    pub description: String,
    /// Whether the file or its payload is gzip-compressed.
    pub gzip: bool,
}

/// Parsed header state shared by all format readers.
#[derive(Debug, Clone)]
pub(crate) struct Parsed {
    pub(crate) format: Format,
    pub(crate) shape: Vec<usize>,
    pub(crate) datatype: DataType,
    pub(crate) geometry: Geometry,
    pub(crate) description: String,
    pub(crate) endian: Endian,
    /// Where voxel data starts: an offset into the header file, or a byte
    /// skip for detached data.
    pub(crate) data_offset: usize,
    /// NIfTI scaling `(slope, intercept)`, applied as `raw * slope + intercept`.
    pub(crate) scale: Option<(f64, f64)>,
    /// Detached NRRD data file, relative to the header's directory.
    pub(crate) data_file: Option<String>,
    /// Whether the payload is gzip-compressed.
    pub(crate) gzip_data: bool,
}

/// Decodes a payload that starts at voxel 0 into an image of type `T`.
pub(crate) fn build_image<T: Pixel>(parsed: &Parsed, payload: &[u8]) -> Result<Image<T>> {
    let count: usize = parsed.shape.iter().product();
    let mut values = datatype::decode(parsed.datatype, parsed.endian, payload, count)?;
    if let Some((slope, inter)) = parsed.scale {
        for v in &mut values {
            *v = *v * slope + inter;
        }
    }
    let data: Vec<T> = values.into_iter().map(T::from_f64).collect();
    let mut img = Image::from_vec(&parsed.shape, data)?;
    img.set_geometry(parsed.geometry.clone())?;
    Ok(img)
}

fn gunzip(raw: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(raw).read_to_end(&mut out)?;
    Ok(out)
}

fn gzip(raw: &[u8]) -> Result<Vec<u8>> {
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(raw)?;
    Ok(enc.finish()?)
}

fn is_gzip(raw: &[u8]) -> bool {
    raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b
}

/// Parses the header of an in-memory file. `analyze_hdr` is true for Analyze `.hdr`.
fn parse_header_bytes(bytes: &[u8], is_analyze_hdr: bool) -> Result<Parsed> {
    if nifti::is_nifti(bytes) {
        nifti::parse(bytes)
    } else if nrrd::is_nrrd(bytes) {
        nrrd::parse(bytes)
    } else if is_analyze_hdr {
        analyze::parse(bytes)
    } else {
        Err(Error::Invalid("unrecognised image format".into()))
    }
}

/// Header and, if needed, the raw payload source for a file on disk.
fn load_header(path: &Path) -> Result<(Parsed, bool, Vec<u8>)> {
    let raw = fs::read(path)?;
    let was_gz = is_gzip(&raw);
    let bytes = if was_gz { gunzip(&raw)? } else { raw };
    let is_hdr = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("hdr"));
    let parsed = parse_header_bytes(&bytes, is_hdr)?;
    Ok((parsed, was_gz, bytes))
}

/// Reads an image from disk and converts voxels to `T`.
///
/// Format detection uses file contents. For Analyze, the `.img` file next to
/// the `.hdr` is read. For detached NRRD, the data file named in the header
/// is read from the same directory.
///
/// ```no_run
/// # fn main() -> tpt_imaging_io::Result<()> {
/// let img = tpt_imaging_io::read_image::<f64>("scan.nii")?;
/// println!("{:?}", img.shape());
/// # Ok(()) }
/// ```
pub fn read_image<T: Pixel>(path: impl AsRef<Path>) -> Result<Image<T>> {
    let path = path.as_ref();
    let (parsed, _, bytes) = load_header(path)?;
    let payload: Vec<u8> = match parsed.format {
        Format::Analyze => fs::read(path.with_extension("img"))?,
        Format::Nrrd if parsed.data_file.is_some() => {
            let dir: PathBuf = path.parent().unwrap_or(Path::new(".")).to_path_buf();
            let name = parsed.data_file.clone().unwrap_or_default();
            let raw = fs::read(dir.join(name))?;
            let data = if parsed.gzip_data { gunzip(&raw)? } else { raw };
            data.get(parsed.data_offset..).unwrap_or_default().to_vec()
        }
        _ => {
            let body = bytes.get(parsed.data_offset..).unwrap_or_default();
            if parsed.gzip_data {
                gunzip(body)?
            } else {
                body.to_vec()
            }
        }
    };
    build_image(&parsed, &payload)
}

/// Reads an image from an in-memory NIfTI or attached-NRRD byte buffer.
///
/// Gzip-compressed input is detected and decompressed. Analyze and detached
/// NRRD need a file path, so use [`read_image`] for those.
pub fn read_image_bytes<T: Pixel>(raw: &[u8]) -> Result<Image<T>> {
    let bytes = if is_gzip(raw) {
        gunzip(raw)?
    } else {
        raw.to_vec()
    };
    let parsed = parse_header_bytes(&bytes, false)?;
    if parsed.data_file.is_some() {
        return Err(Error::Unsupported("detached NRRD needs a file path".into()));
    }
    let body = bytes.get(parsed.data_offset..).unwrap_or_default();
    let payload = if parsed.gzip_data {
        gunzip(body)?
    } else {
        body.to_vec()
    };
    build_image(&parsed, &payload)
}

/// Reads only the header of an image file. No voxel data is decoded.
///
/// ```no_run
/// # fn main() -> tpt_imaging_io::Result<()> {
/// let info = tpt_imaging_io::inspect("scan.nii.gz")?;
/// println!("{} {:?} {:?}", info.format, info.shape, info.datatype);
/// # Ok(()) }
/// ```
pub fn inspect(path: impl AsRef<Path>) -> Result<ImageInfo> {
    let (parsed, was_gz, _) = load_header(path.as_ref())?;
    Ok(ImageInfo {
        format: parsed.format,
        shape: parsed.shape,
        datatype: parsed.datatype,
        geometry: parsed.geometry,
        description: parsed.description,
        gzip: was_gz || parsed.gzip_data,
    })
}

/// Writes an image to disk. The format follows the file name.
///
/// | Extension | Format |
/// | --- | --- |
/// | `.nii` | NIfTI-1 |
/// | `.nii.gz` | NIfTI-1, gzipped |
/// | `.nrrd` | NRRD, raw, attached |
/// | `.nhdr` | NRRD, raw, with a detached `.raw` file beside it |
/// | `.hdr` | Analyze 7.5 header, with an `.img` file beside it |
///
/// `dt` is the on-disk voxel type. Values are rounded and saturated into it.
#[allow(clippy::case_sensitive_file_extension_comparisons)]
pub fn write_image<T: Pixel>(path: impl AsRef<Path>, image: &Image<T>, dt: DataType) -> Result<()> {
    let path = path.as_ref();
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if name.ends_with(".nii.gz") {
        fs::write(path, gzip(&nifti::encode(image, dt, 1)?)?)?;
    } else if name.ends_with(".nii") {
        fs::write(path, nifti::encode(image, dt, 1)?)?;
    } else if name.ends_with(".nrrd") {
        let mut bytes = nrrd::header(image, dt, None);
        bytes.extend(nrrd::payload(image, dt));
        fs::write(path, bytes)?;
    } else if name.ends_with(".nhdr") {
        let raw_path = path.with_extension("raw");
        let raw_name = raw_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        fs::write(path, nrrd::header(image, dt, Some(&raw_name)))?;
        fs::write(&raw_path, nrrd::payload(image, dt))?;
    } else if name.ends_with(".hdr") {
        fs::write(path, analyze::header(image, dt)?)?;
        fs::write(
            path.with_extension("img"),
            datatype::encode(dt, Endian::Little, image.data()),
        )?;
    } else {
        return Err(Error::Unsupported(format!(
            "unknown output extension for '{name}'"
        )));
    }
    Ok(())
}

/// A NIfTI scale: a stored value `raw` reads back as `raw * slope + intercept`.
///
/// # Example
/// ```
/// use tpt_imaging_io::{DataType, NiftiScale};
/// let values = [0.0, 100.0];
/// let scale = NiftiScale::fit(&values, DataType::U8);
/// // The maximum is stored as the largest unsigned byte, 255.
/// let stored = (100.0 - scale.intercept) / scale.slope;
/// assert!((stored - 255.0).abs() < 1e-3);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NiftiScale {
    /// Multiplier applied to the stored values.
    pub slope: f64,
    /// Offset added after the multiplication.
    pub intercept: f64,
}

impl NiftiScale {
    /// The identity scale (no scaling).
    pub const IDENTITY: NiftiScale = NiftiScale {
        slope: 1.0,
        intercept: 0.0,
    };

    /// The scale that maps the finite values onto the full integer range of `dt`,
    /// so that the stored values use the whole range. The minimum maps to the lowest
    /// stored value and the maximum to the highest; the quantisation error is at most
    /// half the slope. Floating-point types, and inputs with no finite values, give
    /// [`NiftiScale::IDENTITY`]. The slope and intercept are rounded to `f32`, which
    /// is how NIfTI-1 stores them.
    pub fn fit(values: &[f64], dt: DataType) -> NiftiScale {
        let Some((lo, hi)) = int_range(dt) else {
            return NiftiScale::IDENTITY;
        };
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for &v in values.iter().filter(|v| v.is_finite()) {
            min = min.min(v);
            max = max.max(v);
        }
        if min > max {
            return NiftiScale::IDENTITY;
        }
        let slope = if max > min {
            (max - min) / (hi - lo)
        } else {
            1.0
        };
        let mut slope = f64::from(slope as f32);
        if !(slope.is_finite() && slope != 0.0) {
            // A range too small for f32 cannot be scaled; keep the values at the minimum.
            slope = 1.0;
        }
        let intercept = f64::from((min - lo * slope) as f32);
        NiftiScale { slope, intercept }
    }
}

/// The smallest and largest value an integer type stores, or `None` for floats.
fn int_range(dt: DataType) -> Option<(f64, f64)> {
    Some(match dt {
        DataType::U8 => (0.0, f64::from(u8::MAX)),
        DataType::I8 => (f64::from(i8::MIN), f64::from(i8::MAX)),
        DataType::U16 => (0.0, f64::from(u16::MAX)),
        DataType::I16 => (f64::from(i16::MIN), f64::from(i16::MAX)),
        DataType::U32 => (0.0, f64::from(u32::MAX)),
        DataType::I32 => (f64::from(i32::MIN), f64::from(i32::MAX)),
        DataType::F32 | DataType::F64 => return None,
    })
}

/// Writes a NIfTI-1 file (`.nii` or `.nii.gz`) with header extensions between
/// the header and the voxels. Extensions are dropped by [`write_image`].
#[allow(clippy::case_sensitive_file_extension_comparisons)]
pub fn write_nifti_with_extensions<T: Pixel>(
    path: impl AsRef<Path>,
    image: &Image<T>,
    dt: DataType,
    extensions: &[NiftiExtension],
) -> Result<()> {
    let raw = nifti::encode_full(image, dt, 1, None, extensions)?;
    write_nifti_file(path.as_ref(), &raw)
}

/// [`write_nifti_with_extensions`] for NIfTI-2 files, which hold dimensions above 32767.
#[allow(clippy::case_sensitive_file_extension_comparisons)]
pub fn write_nifti2_with_extensions<T: Pixel>(
    path: impl AsRef<Path>,
    image: &Image<T>,
    dt: DataType,
    extensions: &[NiftiExtension],
) -> Result<()> {
    let raw = nifti::encode_full(image, dt, 2, None, extensions)?;
    write_nifti_file(path.as_ref(), &raw)
}

/// Reads the header extensions of a NIfTI-1 or NIfTI-2 file, gzipped or not.
/// Voxel data is not decoded.
pub fn read_nifti_extensions(path: impl AsRef<Path>) -> Result<Vec<NiftiExtension>> {
    let raw = fs::read(path)?;
    let bytes = if is_gzip(&raw) { gunzip(&raw)? } else { raw };
    nifti::extensions(&bytes)
}

/// Writes NIfTI bytes to a `.nii` or `.nii.gz` path.
#[allow(clippy::case_sensitive_file_extension_comparisons)]
fn write_nifti_file(path: &Path, raw: &[u8]) -> Result<()> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if name.ends_with(".nii.gz") {
        fs::write(path, gzip(raw)?)?;
    } else if name.ends_with(".nii") {
        fs::write(path, raw)?;
    } else {
        return Err(Error::Unsupported(
            "NIfTI output must end in .nii or .nii.gz".into(),
        ));
    }
    Ok(())
}

/// Writes an image as NIfTI-1 (`.nii` or `.nii.gz`) with a scale in the header.
///
/// Each value `v` is stored as `(v - intercept) / slope`, rounded and saturated into
/// `dt`. Use [`NiftiScale::fit`] to choose the scale from the data. Other formats have
/// no scale field here, so they are not supported by this function.
#[allow(clippy::case_sensitive_file_extension_comparisons)]
pub fn write_image_scaled(
    path: impl AsRef<Path>,
    image: &Image<impl Pixel>,
    dt: DataType,
    scale: NiftiScale,
) -> Result<()> {
    let path = path.as_ref();
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if !(scale.slope.is_finite() && scale.slope != 0.0 && scale.intercept.is_finite()) {
        return Err(Error::Unsupported(
            "NIfTI scale slope must be finite and non-zero, and the intercept finite".into(),
        ));
    }
    let raw = nifti::encode_scaled(image, dt, 1, Some((scale.slope, scale.intercept)))?;
    if name.ends_with(".nii.gz") {
        fs::write(path, gzip(&raw)?)?;
    } else if name.ends_with(".nii") {
        fs::write(path, raw)?;
    } else {
        return Err(Error::Unsupported(
            "scaled output must end in .nii or .nii.gz".into(),
        ));
    }
    Ok(())
}

/// Writes an image as a NIfTI-2 file (`.nii` or `.nii.gz`). Use this for
/// volumes with a dimension above 32767, which NIfTI-1 cannot store.
#[allow(clippy::case_sensitive_file_extension_comparisons)]
pub fn write_nifti2(path: impl AsRef<Path>, image: &Image<impl Pixel>, dt: DataType) -> Result<()> {
    let path = path.as_ref();
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let raw = nifti::encode(image, dt, 2)?;
    if name.ends_with(".nii.gz") {
        fs::write(path, gzip(&raw)?)?;
    } else if name.ends_with(".nii") {
        fs::write(path, raw)?;
    } else {
        return Err(Error::Unsupported(
            "NIfTI-2 output must end in .nii or .nii.gz".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tpt-io-{tag}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn volume() -> Image<f32> {
        let mut img =
            Image::from_vec(&[5, 4, 3], (0..60).map(|v| v as f32 * 0.25).collect()).unwrap();
        img.set_geometry(
            Geometry::new(
                vec![1.0, 1.25, 2.0],
                vec![-10.0, 4.0, 2.0],
                vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            )
            .unwrap(),
        )
        .unwrap();
        img
    }

    #[test]
    fn reading_detects_nifti_and_nrrd_by_content_not_extension() {
        let dir = temp_dir("sniff");
        let img = volume();
        write_image(dir.join("a.nii"), &img, DataType::F32).unwrap();
        write_image(dir.join("b.nrrd"), &img, DataType::F32).unwrap();
        fs::copy(dir.join("a.nii"), dir.join("a.dat")).unwrap();
        fs::copy(dir.join("b.nrrd"), dir.join("b.bin")).unwrap();
        for name in ["a.dat", "b.bin"] {
            let back: Image<f32> = read_image(dir.join(name)).unwrap();
            assert_eq!(back.data(), img.data(), "{name}");
        }
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn nifti_scaling_and_header_extensions_are_honoured_on_read() {
        use byteorder::{ByteOrder, LittleEndian};
        let dir = temp_dir("scl_ext");
        let img = volume();
        write_image(dir.join("base.nii"), &img, DataType::F32).unwrap();
        let raw = fs::read(dir.join("base.nii")).unwrap();
        let payload_start = 352; // header (348) + 4-byte extension flag slot
        assert_eq!(
            LittleEndian::read_f32(&raw[108..112]) as usize,
            payload_start
        );

        // Scaling: slope 2, intercept 1 at offsets 112 and 116.
        let mut scaled = raw.clone();
        LittleEndian::write_f32(&mut scaled[112..116], 2.0);
        LittleEndian::write_f32(&mut scaled[116..120], 1.0);
        fs::write(dir.join("scaled.nii"), &scaled).unwrap();
        let back: Image<f32> = read_image(dir.join("scaled.nii")).unwrap();
        for (got, want) in back.data().iter().zip(img.data()) {
            assert!((got - (want * 2.0 + 1.0)).abs() < 1e-4, "{got} vs {want}");
        }

        // One 16-byte extension block (size, code, 8 data bytes) before the voxels.
        let mut ext = raw[..348].to_vec();
        ext.extend_from_slice(&[1, 0, 0, 0]);
        let mut esize = [0u8; 4];
        LittleEndian::write_i32(&mut esize, 16);
        ext.extend_from_slice(&esize);
        ext.extend_from_slice(&[0, 0, 0, 0, 0xAA, 0xAA, 0xAA, 0xAA, 0xBB, 0xBB, 0xBB, 0xBB]);
        ext.extend_from_slice(&raw[payload_start..]);
        LittleEndian::write_f32(&mut ext[108..112], 368.0);
        fs::write(dir.join("ext.nii"), &ext).unwrap();
        let back: Image<f32> = read_image(dir.join("ext.nii")).unwrap();
        assert_eq!(back.data(), img.data());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn every_path_format_round_trips() {
        let dir = temp_dir("roundtrip");
        let img = volume();
        for name in ["vol.nii", "vol.nii.gz", "vol.nrrd", "vol.nhdr", "vol.hdr"] {
            let path = dir.join(name);
            write_image(&path, &img, DataType::F32).unwrap();
            let back: Image<f32> = read_image(&path).unwrap();
            assert_eq!(back.data(), img.data(), "{name}");
            assert_eq!(back.shape(), img.shape(), "{name}");
            let info = inspect(&path).unwrap();
            assert_eq!(info.shape, vec![5, 4, 3], "{name}");
            assert_eq!(info.geometry.spacing(), img.geometry().spacing(), "{name}");
        }
        assert!(inspect(dir.join("vol.nii.gz")).unwrap().gzip);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn nifti2_round_trip_via_file() {
        let dir = temp_dir("nifti2");
        let path = dir.join("big.nii.gz");
        let img = volume();
        write_nifti2(&path, &img, DataType::F64).unwrap();
        let info = inspect(&path).unwrap();
        assert_eq!(info.format, Format::Nifti2);
        let back: Image<f64> = read_image(&path).unwrap();
        assert_eq!(back.shape(), img.shape());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn in_memory_nifti_round_trip() {
        let img = volume();
        let bytes = nifti::encode(&img, DataType::F32, 1).unwrap();
        let back: Image<f32> = read_image_bytes(&bytes).unwrap();
        assert_eq!(back.data(), img.data());
        let gz = gzip(&bytes).unwrap();
        let back2: Image<f32> = read_image_bytes(&gz).unwrap();
        assert_eq!(back2.data(), img.data());
    }

    #[test]
    fn unknown_formats_are_rejected() {
        let dir = temp_dir("reject");
        let path = dir.join("junk.nii");
        fs::write(&path, b"not an image at all, just text").unwrap();
        assert!(read_image::<f32>(&path).is_err());
        assert!(write_image(dir.join("x.tiff"), &volume(), DataType::F32).is_err());
        fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod scale_tests {
    use super::*;
    use byteorder::{ByteOrder, LittleEndian};

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tpt-io-{tag}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn ramp() -> Image<f32> {
        Image::from_vec(
            &[6, 5, 4],
            (0..120).map(|v| -300.0 + v as f32 * 7.5).collect(),
        )
        .unwrap()
    }

    #[test]
    fn fit_maps_the_range_onto_the_integer_type() {
        let values: Vec<f64> = vec![-300.0, 0.0, 597.5];
        let s = NiftiScale::fit(&values, DataType::I16);
        // The minimum maps to i16::MIN and the maximum to i16::MAX (within f32 rounding).
        let lo = (-300.0 - s.intercept) / s.slope;
        let hi = (597.5 - s.intercept) / s.slope;
        assert!((lo - f64::from(i16::MIN)).abs() < 1.0, "{lo}");
        assert!((hi - f64::from(i16::MAX)).abs() < 1.0, "{hi}");
    }

    #[test]
    fn float_types_and_constant_data_are_not_scaled() {
        assert_eq!(
            NiftiScale::fit(&[1.0, 2.0], DataType::F32),
            NiftiScale::IDENTITY
        );
        let flat = NiftiScale::fit(&[5.0, 5.0], DataType::U8);
        assert_eq!(flat.slope, 1.0);
        assert_eq!(flat.intercept, 5.0);
        assert_eq!(
            NiftiScale::fit(&[f64::NAN], DataType::I16),
            NiftiScale::IDENTITY
        );
    }

    #[test]
    fn scaled_nifti1_round_trip_is_within_half_a_step() {
        let dir = temp_dir("scale-v1");
        let img = ramp();
        let values: Vec<f64> = img.data().iter().map(|&v| f64::from(v)).collect();
        let scale = NiftiScale::fit(&values, DataType::I16);
        let path = dir.join("scaled.nii.gz");
        write_image_scaled(&path, &img, DataType::I16, scale).unwrap();

        // The scale is in the header at the NIfTI-1 offsets 112 and 116.
        let raw = gunzip(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(
            f64::from(LittleEndian::read_f32(&raw[112..116])),
            scale.slope
        );
        assert_eq!(
            f64::from(LittleEndian::read_f32(&raw[116..120])),
            scale.intercept
        );

        let back: Image<f32> = read_image(&path).unwrap();
        let tol = scale.slope / 2.0 + 1e-6;
        for (got, want) in back.data().iter().zip(img.data()) {
            assert!(
                (f64::from(*got) - f64::from(*want)).abs() <= tol,
                "{got} vs {want}"
            );
        }
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn scaled_nifti2_header_round_trips() {
        let dir = temp_dir("scale-v2");
        let img = ramp();
        let values: Vec<f64> = img.data().iter().map(|&v| f64::from(v)).collect();
        let scale = NiftiScale::fit(&values, DataType::U16);
        let bytes =
            nifti::encode_scaled(&img, DataType::U16, 2, Some((scale.slope, scale.intercept)))
                .unwrap();
        // NIfTI-2 stores the scale as f64 at offsets 176 and 184.
        assert_eq!(LittleEndian::read_f64(&bytes[176..184]), scale.slope);
        assert_eq!(LittleEndian::read_f64(&bytes[184..192]), scale.intercept);
        let path = dir.join("scaled2.nii");
        fs::write(&path, bytes).unwrap();
        let back: Image<f32> = read_image(&path).unwrap();
        let tol = scale.slope / 2.0 + 1e-6;
        for (got, want) in back.data().iter().zip(img.data()) {
            assert!(
                (f64::from(*got) - f64::from(*want)).abs() <= tol,
                "{got} vs {want}"
            );
        }
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn scaled_writer_rejects_formats_without_a_scale_field() {
        let dir = temp_dir("scale-ext");
        let img = ramp();
        let err = write_image_scaled(
            dir.join("x.nrrd"),
            &img,
            DataType::I16,
            NiftiScale::IDENTITY,
        );
        assert!(matches!(err, Err(Error::Unsupported(_))));
        let bad = NiftiScale {
            slope: 0.0,
            intercept: 0.0,
        };
        let err = write_image_scaled(dir.join("x.nii"), &img, DataType::I16, bad);
        assert!(matches!(err, Err(Error::Unsupported(_))));
        fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod extension_tests {
    use super::*;
    use byteorder::{ByteOrder, LittleEndian};

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tpt-io-ext-{tag}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn volume() -> Image<f32> {
        Image::from_vec(&[5, 4, 3], (0..60).map(|v| v as f32 * 0.5).collect()).unwrap()
    }

    fn two_extensions() -> Vec<NiftiExtension> {
        vec![
            NiftiExtension {
                code: 4,
                data: b"hello".to_vec(),
            },
            NiftiExtension {
                code: 42,
                data: (0..16).collect(),
            },
        ]
    }

    #[test]
    fn nifti1_extensions_round_trip_and_move_the_voxel_offset() {
        let dir = temp_dir("v1");
        let path = dir.join("ext.nii");
        let img = volume();
        write_nifti_with_extensions(&path, &img, DataType::F32, &two_extensions()).unwrap();
        let raw = fs::read(&path).unwrap();
        // Header 348 + flag 4 + block of 8+5 padded to 16 + block of 8+16 padded to 32.
        assert_eq!(
            LittleEndian::read_f32(&raw[108..112]) as usize,
            348 + 4 + 16 + 32
        );
        assert_eq!(raw[348], 1, "extension flag");

        let got = read_nifti_extensions(&path).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].code, 4);
        assert_eq!(&got[0].data[..5], b"hello");
        assert_eq!(got[0].data.len(), 8);
        assert_eq!(got[1].code, 42);
        // 8 + 16 bytes pad to 32, so the read returns 24 payload bytes.
        assert_eq!(got[1].data.len(), 24);
        assert_eq!(&got[1].data[..16], (0..16).collect::<Vec<u8>>().as_slice());

        let back: Image<f32> = read_image(&path).unwrap();
        assert_eq!(back.data(), img.data());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn nifti2_gzipped_extensions_round_trip() {
        let dir = temp_dir("v2");
        let path = dir.join("ext.nii.gz");
        let img = volume();
        write_nifti2_with_extensions(&path, &img, DataType::F32, &two_extensions()).unwrap();
        let got = read_nifti_extensions(&path).unwrap();
        assert_eq!(got.iter().map(|e| e.code).collect::<Vec<_>>(), vec![4, 42]);
        let back: Image<f32> = read_image(&path).unwrap();
        assert_eq!(back.data(), img.data());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn files_without_extensions_report_none() {
        let dir = temp_dir("none");
        let path = dir.join("plain.nii");
        write_image(&path, &volume(), DataType::F32).unwrap();
        let got = read_nifti_extensions(&path).unwrap();
        assert_eq!(got, Vec::new());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn malformed_extension_block_is_rejected() {
        let dir = temp_dir("bad");
        let path = dir.join("bad.nii");
        write_nifti_with_extensions(&path, &volume(), DataType::F32, &two_extensions()).unwrap();
        let mut raw = fs::read(&path).unwrap();
        // Make the first block's size 20, which is not a multiple of 16.
        LittleEndian::write_i32(&mut raw[352..356], 20);
        fs::write(&path, &raw).unwrap();
        assert!(read_nifti_extensions(&path).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn extensions_need_a_nifti_output_name() {
        let dir = temp_dir("name");
        let err = write_nifti_with_extensions(
            dir.join("vol.nrrd"),
            &volume(),
            DataType::F32,
            &two_extensions(),
        )
        .unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{err}");
        fs::remove_dir_all(&dir).ok();
    }
}
