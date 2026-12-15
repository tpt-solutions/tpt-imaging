//! DICOM reader for single files and series directories.
//!
//! Parses Part 10 files and raw datasets in implicit VR little endian,
//! explicit VR little endian, explicit VR big endian (retired) and deflated
//! explicit VR little endian. Pixel data is decoded for uncompressed transfer
//! syntaxes, for RLE Lossless (8 and 16 bit, one sample per pixel), for JPEG
//! Baseline (8 bit, sequential Huffman), JPEG Extended (8 or 12 bit, sequential
//! Huffman) and JPEG Lossless (SOF3, process 14, up to 16 bit). The JPEG decoders
//! are in-house and pure Rust.
//!
//! JPEG-LS, JPEG 2000 and progressive JPEG are not implemented. Files that use
//! them return [`Error::Unsupported`]. Colour data (`SamplesPerPixel` above 1,
//! including RGB and YBR) also returns `Unsupported`: the [`Image`] type holds one
//! value per voxel, so channels are never dropped silently.
//!
//! Decisions:
//!
//! - `MONOCHROME1` values are returned as stored, without inversion.
//!   [`DicomMetadata::photometric`] tells the caller which interpretation applies.
//! - `RescaleSlope` and `RescaleIntercept` are applied to every slice.
//! - Slices are ordered by their projection of `ImagePositionPatient` onto the
//!   slice normal. Unevenly spaced slices return [`Error::NonUniformSpacing`]
//!   and are never resampled. A non-zero gantry tilt adds a warning.
//! - Coordinates follow the crate's RAS+ convention. DICOM LPS values are
//!   converted by negating x and y, including the origin.
//! - Multi-frame objects (`NumberOfFrames` above 1) are read for uncompressed
//!   and RLE Lossless data. Each frame is one slice of the third axis. Frame
//!   positions come from `PerFrameFunctionalGroupsSequence` when present. Without
//!   them the origin is the top-level `ImagePositionPatient`, and frames are
//!   spaced by `SpacingBetweenSlices`, with a warning. Without either, the object
//!   is rejected with [`Error::Invalid`] rather than given invented geometry.
//!   Orientation and pixel spacing fall back to the shared and per-frame groups.
//!   Multi-frame JPEG is unsupported.
//! - Patient tags are read into the metadata unless `skip_phi` is set. Error
//!   messages never include tag values, and the patient tag type redacts its
//!   `Debug` output.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use tpt_imaging_core::{Geometry, Image, Pixel};

use crate::error::{invalid, unsupported, Error, Result};
use crate::jpeg::{self, Process};

/// Nesting limit for sequences. It bounds recursion on hostile input.
const MAX_DEPTH: u32 = 32;
/// The length value that marks an element or item as undefined length.
const UNDEFINED: u32 = 0xFFFF_FFFF;

const fn tag_of(group: u16, element: u16) -> u32 {
    ((group as u32) << 16) | element as u32
}

const ITEM: u32 = tag_of(0xFFFE, 0xE000);
const ITEM_DELIM: u32 = tag_of(0xFFFE, 0xE00D);
const SEQ_DELIM: u32 = tag_of(0xFFFE, 0xE0DD);
const TRANSFER_SYNTAX_UID: u32 = tag_of(0x0002, 0x0010);
const MODALITY: u32 = tag_of(0x0008, 0x0060);
const SERIES_DESCRIPTION: u32 = tag_of(0x0008, 0x103E);
const PATIENT_NAME: u32 = tag_of(0x0010, 0x0010);
const PATIENT_ID: u32 = tag_of(0x0010, 0x0020);
const PATIENT_BIRTH_DATE: u32 = tag_of(0x0010, 0x0030);
const PATIENT_SEX: u32 = tag_of(0x0010, 0x0040);
const SERIES_UID: u32 = tag_of(0x0020, 0x000E);
const IMAGE_POSITION: u32 = tag_of(0x0020, 0x0032);
const IMAGE_ORIENTATION: u32 = tag_of(0x0020, 0x0037);
const SAMPLES_PER_PIXEL: u32 = tag_of(0x0028, 0x0002);
const PHOTOMETRIC: u32 = tag_of(0x0028, 0x0004);
const NUMBER_OF_FRAMES: u32 = tag_of(0x0028, 0x0008);
const ROWS: u32 = tag_of(0x0028, 0x0010);
const COLUMNS: u32 = tag_of(0x0028, 0x0011);
const PIXEL_SPACING: u32 = tag_of(0x0028, 0x0030);
const BITS_ALLOCATED: u32 = tag_of(0x0028, 0x0100);
const BITS_STORED: u32 = tag_of(0x0028, 0x0101);
const PIXEL_REPRESENTATION: u32 = tag_of(0x0028, 0x0103);
const RESCALE_INTERCEPT: u32 = tag_of(0x0028, 0x1052);
const RESCALE_SLOPE: u32 = tag_of(0x0028, 0x1053);
const SLICE_THICKNESS: u32 = tag_of(0x0018, 0x0050);
const SPACING_BETWEEN_SLICES: u32 = tag_of(0x0018, 0x0088);
const GANTRY_TILT: u32 = tag_of(0x0018, 0x1120);
const PIXEL_DATA: u32 = tag_of(0x7FE0, 0x0010);
const SHARED_GROUPS: u32 = tag_of(0x5200, 0x9229);
const PER_FRAME_GROUPS: u32 = tag_of(0x5200, 0x9230);
const PIXEL_MEASURES_SEQ: u32 = tag_of(0x0028, 0x9110);
const PLANE_POSITION_SEQ: u32 = tag_of(0x0020, 0x9113);
const PLANE_ORIENTATION_SEQ: u32 = tag_of(0x0020, 0x9116);

/// Value representations known to the parser. Explicit VR data with any other
/// code is rejected, which catches misread offsets early.
const KNOWN_VRS: &[[u8; 2]] = &[
    *b"AE", *b"AS", *b"AT", *b"CS", *b"DA", *b"DS", *b"DT", *b"FL", *b"FD", *b"IS", *b"LO", *b"LT",
    *b"OB", *b"OD", *b"OF", *b"OL", *b"OV", *b"OW", *b"PN", *b"SH", *b"SL", *b"SQ", *b"SS", *b"ST",
    *b"SV", *b"TM", *b"UC", *b"UI", *b"UL", *b"UN", *b"UR", *b"US", *b"UT", *b"UV",
];

/// A transfer syntax this reader can parse.
///
/// ```
/// use tpt_imaging_io::dicom::TransferSyntax;
/// let ts = TransferSyntax::from_uid("1.2.840.10008.1.2.1").unwrap();
/// assert_eq!(ts, TransferSyntax::ExplicitLittle);
/// assert_eq!(ts.uid(), "1.2.840.10008.1.2.1");
/// // JPEG 2000 is not decoded by this reader.
/// assert!(TransferSyntax::from_uid("1.2.840.10008.1.2.4.91").is_none());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TransferSyntax {
    /// Implicit VR little endian (`1.2.840.10008.1.2`).
    ImplicitLittle,
    /// Explicit VR little endian (`1.2.840.10008.1.2.1`).
    ExplicitLittle,
    /// Explicit VR big endian, retired (`1.2.840.10008.1.2.2`).
    ExplicitBig,
    /// Deflated explicit VR little endian (`1.2.840.10008.1.2.1.99`).
    DeflatedExplicitLittle,
    /// RLE Lossless (`1.2.840.10008.1.2.5`).
    RleLossless,
    /// JPEG Baseline, sequential Huffman 8 bit (`1.2.840.10008.1.2.4.50`).
    JpegBaseline,
    /// JPEG Lossless, non-hierarchical, first-order prediction
    /// (`1.2.840.10008.1.2.4.70`). Also decodes the other predictors.
    JpegLossless,
    /// JPEG Extended, sequential Huffman, 8 or 12 bit (`1.2.840.10008.1.2.4.51`).
    JpegExtended,
    /// JPEG Full Progression, non-hierarchical, Huffman, Processes 10 and 12
    /// (`1.2.840.10008.1.2.4.55`). Retired. The UID comes from secondary sources
    /// that agree with each other, not from the current standard text.
    JpegProgressive,
}

impl TransferSyntax {
    /// Looks up a transfer syntax by UID. Returns `None` for syntaxes this
    /// reader does not decode.
    pub fn from_uid(uid: &str) -> Option<Self> {
        Some(match uid {
            "1.2.840.10008.1.2" => Self::ImplicitLittle,
            "1.2.840.10008.1.2.1" => Self::ExplicitLittle,
            "1.2.840.10008.1.2.2" => Self::ExplicitBig,
            "1.2.840.10008.1.2.1.99" => Self::DeflatedExplicitLittle,
            "1.2.840.10008.1.2.5" => Self::RleLossless,
            "1.2.840.10008.1.2.4.50" => Self::JpegBaseline,
            "1.2.840.10008.1.2.4.70" => Self::JpegLossless,
            "1.2.840.10008.1.2.4.51" => Self::JpegExtended,
            "1.2.840.10008.1.2.4.55" => Self::JpegProgressive,
            _ => return None,
        })
    }

    /// The UID of this transfer syntax.
    pub fn uid(self) -> &'static str {
        match self {
            Self::ImplicitLittle => "1.2.840.10008.1.2",
            Self::ExplicitLittle => "1.2.840.10008.1.2.1",
            Self::ExplicitBig => "1.2.840.10008.1.2.2",
            Self::DeflatedExplicitLittle => "1.2.840.10008.1.2.1.99",
            Self::RleLossless => "1.2.840.10008.1.2.5",
            Self::JpegBaseline => "1.2.840.10008.1.2.4.50",
            Self::JpegLossless => "1.2.840.10008.1.2.4.70",
            Self::JpegExtended => "1.2.840.10008.1.2.4.51",
            Self::JpegProgressive => "1.2.840.10008.1.2.4.55",
        }
    }

    fn explicit(self) -> bool {
        self != Self::ImplicitLittle
    }

    fn big_endian(self) -> bool {
        self == Self::ExplicitBig
    }
}

/// Options for reading DICOM data.
///
/// # Example
/// ```
/// use tpt_imaging_io::DicomOptions;
/// // Drop patient identifiers when reading. The default keeps them.
/// let options = DicomOptions { skip_phi: true, ..Default::default() };
/// assert!(options.skip_phi);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DicomOptions {
    /// Leave patient identifying tags out of the metadata. Default `false`.
    pub skip_phi: bool,
    /// Transfer syntax for raw datasets that have no Part 10 preamble. When
    /// `None`, the syntax is detected from the first element.
    pub raw_transfer_syntax: Option<TransferSyntax>,
}

/// Patient identifying tags. Present in the metadata unless `skip_phi` is set.
///
/// ```
/// use tpt_imaging_io::dicom::PatientTags;
/// let tags = PatientTags {
///     name: "DOE^JANE".to_string(),
///     ..Default::default()
/// };
/// // Debug output never shows the stored values.
/// assert_eq!(format!("{tags:?}"), "PatientTags { <redacted> }");
/// ```
#[derive(Clone, PartialEq, Eq, Default)]
pub struct PatientTags {
    /// Patient's name, as stored (PN format).
    pub name: String,
    /// Patient identifier.
    pub id: String,
    /// Birth date (DA format, `YYYYMMDD`).
    pub birth_date: String,
    /// Patient's sex.
    pub sex: String,
}

impl fmt::Debug for PatientTags {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PatientTags { <redacted> }")
    }
}

/// Descriptive metadata of a DICOM series or single file.
///
/// ```no_run
/// use tpt_imaging_io::dicom::{read_dicom_series, DicomOptions};
/// let series = read_dicom_series::<i16>("scan/", None, &DicomOptions::default())?;
/// let meta = &series.metadata;
/// println!("{} {}", meta.modality, meta.series_description);
/// # Ok::<(), tpt_imaging_io::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DicomMetadata {
    /// SeriesInstanceUID, empty for single files without one.
    pub series_uid: String,
    /// UID of the transfer syntax the data was parsed with.
    pub transfer_syntax: String,
    /// Modality, such as `CT` or `MR`.
    pub modality: String,
    /// Series description, possibly empty.
    pub series_description: String,
    /// `MONOCHROME1` or `MONOCHROME2`. Values are returned as stored.
    pub photometric: String,
    /// Patient tags, or `None` when `skip_phi` was set.
    pub patient: Option<PatientTags>,
}

/// A decoded DICOM series or single file.
///
/// ```no_run
/// use tpt_imaging_io::dicom::{read_dicom_series, DicomOptions};
/// let series = read_dicom_series::<i16>("scan/", None, &DicomOptions::default())?;
/// println!("{:?}", series.image.shape());
/// for w in &series.warnings {
///     eprintln!("warning: {w}");
/// }
/// # Ok::<(), tpt_imaging_io::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct DicomSeries<T: Pixel> {
    /// Voxels in RAS+ geometry. Axes are columns, rows and slices.
    pub image: Image<T>,
    /// Descriptive metadata.
    pub metadata: DicomMetadata,
    /// Non-fatal issues, such as gantry tilt or assumed defaults.
    pub warnings: Vec<String>,
}

/// One series found in a directory.
///
/// ```no_run
/// for s in tpt_imaging_io::dicom::list_dicom_series("scan/")? {
///     println!("{} {} slices", s.modality, s.slice_count);
/// }
/// # Ok::<(), tpt_imaging_io::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeriesSummary {
    /// SeriesInstanceUID.
    pub series_uid: String,
    /// Modality of the first slice.
    pub modality: String,
    /// Series description of the first slice.
    pub series_description: String,
    /// Number of files that carry this series UID.
    pub slice_count: usize,
}

/// Returns true if `bytes` has the 128-byte preamble and `DICM` magic of Part 10.
pub fn is_dicom(bytes: &[u8]) -> bool {
    has_preamble(bytes)
}

/// Returns true if the file at `path` starts with the Part 10 preamble.
pub fn is_dicom_file(path: impl AsRef<Path>) -> bool {
    let mut head = [0u8; 132];
    fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut head))
        .is_ok()
        && has_preamble(&head)
}

fn has_preamble(bytes: &[u8]) -> bool {
    bytes.get(128..132) == Some(&b"DICM"[..])
}

/// Reads a single DICOM file as a three-dimensional image with one slice.
///
/// ```no_run
/// # fn main() -> tpt_imaging_io::Result<()> {
/// let series = tpt_imaging_io::read_dicom_file::<f32>("slice.dcm", &Default::default())?;
/// println!("{:?}", series.image.shape());
/// # Ok(()) }
/// ```
pub fn read_dicom_file<T: Pixel>(
    path: impl AsRef<Path>,
    opts: &DicomOptions,
) -> Result<DicomSeries<T>> {
    let file = parse_file(fs::read(path)?, *opts)?;
    build_series(std::slice::from_ref(&file), *opts)
}

/// Reads a single DICOM object from memory.
pub fn read_dicom_bytes<T: Pixel>(bytes: &[u8], opts: &DicomOptions) -> Result<DicomSeries<T>> {
    let file = parse_file(bytes.to_vec(), *opts)?;
    build_series(std::slice::from_ref(&file), *opts)
}

/// Lists the series in a directory. Files that are not DICOM are skipped.
///
/// ```no_run
/// # fn main() -> tpt_imaging_io::Result<()> {
/// for s in tpt_imaging_io::list_dicom_series("scan/")? {
///     println!("{} {} slices", s.series_uid, s.slice_count);
/// }
/// # Ok(()) }
/// ```
pub fn list_dicom_series(dir: impl AsRef<Path>) -> Result<Vec<SeriesSummary>> {
    let groups = load_directory(dir.as_ref(), DicomOptions::default())?;
    Ok(groups
        .into_iter()
        .map(|(series_uid, files)| {
            let first = &files[0];
            SeriesSummary {
                series_uid,
                modality: first.text(MODALITY).unwrap_or_default(),
                series_description: first.text(SERIES_DESCRIPTION).unwrap_or_default(),
                slice_count: files.len(),
            }
        })
        .collect())
}

/// Reads one series from a directory and assembles it into a volume.
///
/// When the directory holds several series, `series_uid` selects one. Without
/// it, a directory with several series is an error.
///
/// Slices are sorted by position along the slice normal. Spacing must be
/// uniform (see [`Error::NonUniformSpacing`]). The geometry is RAS+.
pub fn read_dicom_series<T: Pixel>(
    dir: impl AsRef<Path>,
    series_uid: Option<&str>,
    opts: &DicomOptions,
) -> Result<DicomSeries<T>> {
    let mut groups = load_directory(dir.as_ref(), *opts)?;
    let key = match series_uid {
        Some(uid) => uid.to_string(),
        None => match groups.len() {
            0 => return invalid("no DICOM files with a SeriesInstanceUID were found"),
            1 => groups.keys().next().cloned().unwrap_or_default(),
            n => {
                return invalid(format!(
                    "directory holds {n} series; pass a SeriesInstanceUID to choose one"
                ))
            }
        },
    };
    let files = groups
        .remove(&key)
        .ok_or_else(|| Error::Invalid(format!("no series with UID {key}")))?;
    build_series(&files, *opts)
}

// ---------------------------------------------------------------------------
// Byte-level parsing
// ---------------------------------------------------------------------------

/// Byte range of an element's value. Encapsulated pixel data keeps its fragments.
#[derive(Debug, Clone)]
struct Element {
    start: usize,
    end: usize,
    fragments: Option<Vec<(usize, usize)>>,
}

/// A parsed object. Element values are ranges into `bytes`.
#[derive(Debug)]
struct DicomFile {
    bytes: Vec<u8>,
    elements: BTreeMap<u32, Element>,
    big_endian: bool,
    syntax: TransferSyntax,
}

/// Bounds-checked reader over a byte buffer.
struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
    be: bool,
}

impl Cursor<'_> {
    fn remaining(&self) -> usize {
        self.b.len() - self.pos
    }

    /// Advances by `n` bytes and returns the start of the consumed range.
    fn take(&mut self, n: usize) -> Result<usize> {
        if n > self.remaining() {
            return invalid("DICOM data ends in the middle of an element");
        }
        let start = self.pos;
        self.pos += n;
        Ok(start)
    }

    fn u16(&mut self) -> Result<u16> {
        let s = self.take(2)?;
        let b = [self.b[s], self.b[s + 1]];
        Ok(if self.be {
            u16::from_be_bytes(b)
        } else {
            u16::from_le_bytes(b)
        })
    }

    fn u32(&mut self) -> Result<u32> {
        let s = self.take(4)?;
        let b = [self.b[s], self.b[s + 1], self.b[s + 2], self.b[s + 3]];
        Ok(if self.be {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        })
    }
}

/// An element or item header. `len` is `None` for undefined length.
#[derive(Debug, Clone, Copy)]
struct Header {
    tag: u32,
    len: Option<usize>,
}

fn is_long_vr(vr: [u8; 2]) -> bool {
    matches!(
        &vr,
        b"OB"
            | b"OD"
            | b"OF"
            | b"OL"
            | b"OV"
            | b"OW"
            | b"SQ"
            | b"UC"
            | b"UN"
            | b"UR"
            | b"UT"
            | b"SV"
            | b"UV"
    )
}

fn read_header(c: &mut Cursor<'_>, explicit: bool) -> Result<Header> {
    let group = c.u16()?;
    let element = c.u16()?;
    let tag = tag_of(group, element);
    let raw_len = if group == 0xFFFE {
        // Item and delimiter tags never carry a VR.
        c.u32()?
    } else if explicit {
        let s = c.take(2)?;
        let vr = [c.b[s], c.b[s + 1]];
        if !KNOWN_VRS.contains(&vr) {
            return invalid("unknown value representation in explicit VR data");
        }
        if is_long_vr(vr) {
            c.take(2)?;
            c.u32()?
        } else {
            u32::from(c.u16()?)
        }
    } else {
        c.u32()?
    };
    Ok(Header {
        tag,
        len: (raw_len != UNDEFINED).then_some(raw_len as usize),
    })
}

/// Walks the items of the sequence at the cursor. For each item, returns the
/// values of the element that ends `path`, entering the sequences named before it.
/// The walk stops at the sequence delimiter or at the end of the buffer.
fn sequence_items<'a>(
    c: &mut Cursor<'a>,
    explicit: bool,
    path: &[u32],
    depth: u32,
) -> Result<Vec<Vec<&'a [u8]>>> {
    if depth > MAX_DEPTH {
        return invalid("DICOM sequences are nested too deeply");
    }
    let mut items = Vec::new();
    while c.remaining() > 0 {
        let h = read_header(c, explicit)?;
        if h.tag == SEQ_DELIM {
            break;
        }
        if h.tag != ITEM {
            return invalid("unexpected element inside a DICOM sequence");
        }
        let mut vals = Vec::new();
        match h.len {
            Some(len) => {
                let s = c.take(len)?;
                let whole: &'a [u8] = c.b;
                let mut item = Cursor {
                    b: &whole[..s + len],
                    pos: s,
                    be: c.be,
                };
                item_values(&mut item, explicit, path, depth, &mut vals, false)?;
            }
            None => item_values(c, explicit, path, depth, &mut vals, true)?,
        }
        items.push(vals);
    }
    Ok(items)
}

/// Reads the elements of one sequence item for `sequence_items`. An undefined-length
/// item ends at its delimiter. A defined-length item ends at the buffer end.
fn item_values<'a>(
    c: &mut Cursor<'a>,
    explicit: bool,
    path: &[u32],
    depth: u32,
    vals: &mut Vec<&'a [u8]>,
    undefined: bool,
) -> Result<()> {
    loop {
        if c.remaining() == 0 {
            return if undefined {
                invalid("DICOM item is truncated")
            } else {
                Ok(())
            };
        }
        let h = read_header(c, explicit)?;
        if h.tag == ITEM_DELIM {
            return if undefined {
                Ok(())
            } else {
                invalid("DICOM item delimiter inside a defined-length item")
            };
        }
        if h.tag >> 16 == 0xFFFE {
            return invalid("unexpected item structure inside a DICOM sequence");
        }
        if h.tag == path[0] {
            if path.len() == 1 {
                let len = h.len.ok_or_else(|| {
                    Error::Invalid("undefined length in a functional group value".into())
                })?;
                let s = c.take(len)?;
                let whole: &'a [u8] = c.b;
                vals.push(&whole[s..s + len]);
            } else {
                let nested = match h.len {
                    Some(len) => {
                        let s = c.take(len)?;
                        let whole: &'a [u8] = c.b;
                        let mut sub = Cursor {
                            b: &whole[..s + len],
                            pos: s,
                            be: c.be,
                        };
                        sequence_items(&mut sub, explicit, &path[1..], depth + 1)?
                    }
                    None => sequence_items(c, explicit, &path[1..], depth + 1)?,
                };
                vals.extend(nested.into_iter().flatten());
            }
        } else {
            match h.len {
                Some(len) => {
                    c.take(len)?;
                }
                None => skip_sequence(c, explicit, depth)?,
            }
        }
    }
}

/// Reads elements until the end of the buffer (top level) or an item delimiter
/// (nested item). Top-level elements are pushed to `sink`. Nested data is walked
/// but not kept.
fn read_dataset(
    c: &mut Cursor<'_>,
    explicit: bool,
    depth: u32,
    sink: &mut Vec<(u32, Element)>,
    top: bool,
) -> Result<()> {
    if depth > MAX_DEPTH {
        return invalid("DICOM sequences are nested too deeply");
    }
    loop {
        if c.remaining() == 0 {
            return if top {
                Ok(())
            } else {
                invalid("DICOM item is truncated")
            };
        }
        if top && c.remaining() < 8 {
            // Trailing bytes too short for an element are padding.
            return Ok(());
        }
        let h = read_header(c, explicit)?;
        if h.tag >> 16 == 0xFFFE {
            if h.tag == ITEM_DELIM && !top {
                return Ok(());
            }
            if h.tag == ITEM || (top && h.tag == ITEM_DELIM) {
                return invalid("DICOM item appears outside a sequence");
            }
            continue;
        }
        match h.len {
            None if top && h.tag == PIXEL_DATA => {
                let fragments = read_fragments(c)?;
                sink.push((
                    h.tag,
                    Element {
                        start: 0,
                        end: 0,
                        fragments: Some(fragments),
                    },
                ));
            }
            None => {
                // Kept as a range so that functional groups can be read later.
                let start = c.pos;
                skip_sequence(c, explicit, depth)?;
                if top {
                    sink.push((
                        h.tag,
                        Element {
                            start,
                            end: c.pos,
                            fragments: None,
                        },
                    ));
                }
            }
            Some(len) => {
                let start = c.take(len)?;
                if top {
                    sink.push((
                        h.tag,
                        Element {
                            start,
                            end: start + len,
                            fragments: None,
                        },
                    ));
                }
            }
        }
    }
}

/// Walks an undefined-length sequence without keeping its contents.
fn skip_sequence(c: &mut Cursor<'_>, explicit: bool, depth: u32) -> Result<()> {
    loop {
        let h = read_header(c, explicit)?;
        if h.tag == SEQ_DELIM {
            return Ok(());
        }
        if h.tag != ITEM {
            return invalid("unexpected element inside a DICOM sequence");
        }
        if let Some(len) = h.len {
            c.take(len)?;
        } else {
            let mut discard = Vec::new();
            read_dataset(c, explicit, depth + 1, &mut discard, false)?;
        }
    }
}

/// Reads the items of encapsulated pixel data. Item 0 is the basic offset table.
fn read_fragments(c: &mut Cursor<'_>) -> Result<Vec<(usize, usize)>> {
    let mut out = Vec::new();
    loop {
        let h = read_header(c, true)?;
        match (h.tag, h.len) {
            (SEQ_DELIM, _) => return Ok(out),
            (ITEM, Some(len)) => {
                let s = c.take(len)?;
                out.push((s, s + len));
            }
            _ => return invalid("malformed encapsulated pixel data"),
        }
    }
}

/// Guesses the syntax of a raw dataset from its first element.
fn detect_raw(b: &[u8]) -> TransferSyntax {
    if b.len() >= 6 && KNOWN_VRS.contains(&[b[4], b[5]]) {
        if b[0] == 0 && b[1] != 0 {
            TransferSyntax::ExplicitBig
        } else {
            TransferSyntax::ExplicitLittle
        }
    } else {
        TransferSyntax::ImplicitLittle
    }
}

fn parse_file(mut bytes: Vec<u8>, opts: DicomOptions) -> Result<DicomFile> {
    let (declared, parse_as, start) = if has_preamble(&bytes) {
        let mut c = Cursor {
            b: &bytes,
            pos: 132,
            be: false,
        };
        let mut uid = None;
        // File meta information is always explicit little endian, group 0002.
        while c.remaining() >= 8 && c.b[c.pos] == 0x02 && c.b[c.pos + 1] == 0x00 {
            let h = read_header(&mut c, true)?;
            let Some(len) = h.len else {
                return invalid("undefined length in file meta information");
            };
            let s = c.take(len)?;
            if h.tag == TRANSFER_SYNTAX_UID {
                uid = Some(text_of(&c.b[s..s + len]));
            }
        }
        let meta_end = c.pos;
        let uid = uid.ok_or_else(|| Error::Invalid("file meta has no TransferSyntaxUID".into()))?;
        let Some(declared) = TransferSyntax::from_uid(&uid) else {
            return unsupported(format!(
                "transfer syntax {uid} (only uncompressed, RLE Lossless and JPEG Baseline, Extended or Lossless are implemented)"
            ));
        };
        if declared == TransferSyntax::DeflatedExplicitLittle {
            let mut inflated = Vec::new();
            flate2::read::DeflateDecoder::new(&bytes[meta_end..])
                .read_to_end(&mut inflated)
                .map_err(|_| Error::Invalid("deflated DICOM data is corrupt".into()))?;
            bytes.truncate(meta_end);
            bytes.extend_from_slice(&inflated);
            (declared, TransferSyntax::ExplicitLittle, meta_end)
        } else {
            (declared, declared, meta_end)
        }
    } else {
        let ts = opts
            .raw_transfer_syntax
            .unwrap_or_else(|| detect_raw(&bytes));
        (ts, ts, 0)
    };

    let mut c = Cursor {
        b: &bytes,
        pos: start,
        be: parse_as.big_endian(),
    };
    let mut sink = Vec::new();
    read_dataset(&mut c, parse_as.explicit(), 0, &mut sink, true)?;
    let elements: BTreeMap<u32, Element> = sink.into_iter().collect();
    Ok(DicomFile {
        bytes,
        elements,
        big_endian: parse_as.big_endian(),
        syntax: declared,
    })
}

/// Decodes text values: trims padding spaces and NUL bytes.
fn text_of(b: &[u8]) -> String {
    String::from_utf8_lossy(b)
        .trim_matches(|c: char| c.is_whitespace() || c == '\0')
        .to_string()
}

impl DicomFile {
    fn value(&self, tag: u32) -> Option<&[u8]> {
        let e = self.elements.get(&tag)?;
        if e.fragments.is_some() {
            return None;
        }
        self.bytes.get(e.start..e.end)
    }

    /// Byte ranges of the items of encapsulated pixel data, offset table included.
    fn fragment_ranges(&self, tag: u32) -> Option<&[(usize, usize)]> {
        self.elements.get(&tag)?.fragments.as_deref()
    }

    fn text(&self, tag: u32) -> Option<String> {
        self.value(tag).map(text_of)
    }

    fn uint16(&self, tag: u32) -> Option<u16> {
        let v = self.value(tag)?;
        let b = [*v.first()?, *v.get(1)?];
        Some(if self.big_endian {
            u16::from_be_bytes(b)
        } else {
            u16::from_le_bytes(b)
        })
    }

    /// Backslash-separated decimal string values. Any non-finite entry is `None`.
    fn decimals(&self, tag: u32) -> Option<Vec<f64>> {
        decimals_of(self.value(tag)?)
    }

    fn decimal(&self, tag: u32) -> Option<f64> {
        self.decimals(tag)?.first().copied()
    }

    fn series_uid(&self) -> Option<String> {
        self.text(SERIES_UID).filter(|s| !s.is_empty())
    }
}

/// Backslash-separated decimal string values. Any non-finite entry is `None`.
fn decimals_of(b: &[u8]) -> Option<Vec<f64>> {
    text_of(b)
        .split('\\')
        .map(|p| p.trim().parse::<f64>().ok().filter(|v| v.is_finite()))
        .collect()
}

fn load_directory(dir: &Path, opts: DicomOptions) -> Result<BTreeMap<String, Vec<DicomFile>>> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<_>>()?;
    paths.retain(|p| p.is_file());
    paths.sort();
    let mut groups: BTreeMap<String, Vec<DicomFile>> = BTreeMap::new();
    for path in paths {
        let bytes = fs::read(&path)?;
        let part10 = has_preamble(&bytes);
        match parse_file(bytes, opts) {
            Ok(file) => {
                if let Some(uid) = file.series_uid() {
                    groups.entry(uid).or_default().push(file);
                }
            }
            // A Part 10 file that fails to parse is a real error. Other files
            // in the directory are skipped.
            Err(e) if part10 => return Err(with_context(e, &path)),
            Err(_) => {}
        }
    }
    Ok(groups)
}

/// Prefixes an invalid-data message with the file name. Tag values are never added.
fn with_context(err: Error, path: &Path) -> Error {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    match err {
        Error::Invalid(m) => Error::Invalid(format!("{name}: {m}")),
        other => other,
    }
}

// ---------------------------------------------------------------------------
// Pixel decoding
// ---------------------------------------------------------------------------

/// One decoded frame, rescaled to physical values.
struct Frame {
    rows: usize,
    cols: usize,
    photometric: String,
    values: Vec<f64>,
}

fn required_u16(f: &DicomFile, tag: u32, name: &str) -> Result<usize> {
    match f.uint16(tag) {
        Some(v) if v > 0 => Ok(usize::from(v)),
        _ => invalid(format!("DICOM {name} is missing or zero")),
    }
}

/// Assembles the bytes of a sample from most to least significant.
fn sample_from(bytes: &[u8], big_endian: bool) -> u64 {
    if big_endian {
        bytes.iter().fold(0u64, |acc, &b| (acc << 8) | u64::from(b))
    } else {
        bytes
            .iter()
            .rev()
            .fold(0u64, |acc, &b| (acc << 8) | u64::from(b))
    }
}

/// Number of frames in an object. An absent NumberOfFrames means one frame.
fn frame_count(f: &DicomFile) -> Result<usize> {
    let Some(text) = f.text(NUMBER_OF_FRAMES) else {
        return Ok(1);
    };
    if text.is_empty() {
        return Ok(1);
    }
    // Each frame occupies at least one byte of the object, which bounds the
    // allocations made from this count.
    match text.parse::<usize>() {
        Ok(n) if (1..=f.bytes.len()).contains(&n) => Ok(n),
        _ => invalid("DICOM NumberOfFrames is not a valid frame count"),
    }
}

/// Reads and decodes frame `index` of an object. Single-frame objects have
/// index 0. Values are not yet rescaled.
fn read_frame(f: &DicomFile, index: usize) -> Result<Frame> {
    let rows = required_u16(f, ROWS, "Rows")?;
    let cols = required_u16(f, COLUMNS, "Columns")?;
    let samples = f.uint16(SAMPLES_PER_PIXEL).unwrap_or(1);
    if samples != 1 {
        return unsupported(format!(
            "SamplesPerPixel {samples} (colour data): the image type holds one value per voxel"
        ));
    }
    let frames = frame_count(f)?;
    if index >= frames {
        return invalid("frame index is outside NumberOfFrames");
    }
    let photometric = f.text(PHOTOMETRIC).unwrap_or_else(|| "MONOCHROME2".into());
    if photometric != "MONOCHROME1" && photometric != "MONOCHROME2" {
        return unsupported(format!("photometric interpretation {photometric}"));
    }
    let bits_alloc = u32::from(f.uint16(BITS_ALLOCATED).unwrap_or(16));
    if !matches!(bits_alloc, 8 | 16 | 32) {
        return unsupported(format!("BitsAllocated {bits_alloc}"));
    }
    let bits_stored = u32::from(f.uint16(BITS_STORED).unwrap_or(bits_alloc as u16));
    if bits_stored == 0 || bits_stored > bits_alloc {
        return invalid("BitsStored is outside 1..=BitsAllocated");
    }
    let signed = f.uint16(PIXEL_REPRESENTATION).unwrap_or(0) == 1;
    let n = rows * cols;

    let samples: Vec<u64> = match f.syntax {
        TransferSyntax::RleLossless => rle_samples(f, n, bits_alloc, index, frames)?,
        TransferSyntax::JpegBaseline => {
            jpeg_samples(f, rows, cols, bits_alloc, Process::Baseline, frames)?
        }
        TransferSyntax::JpegExtended => {
            jpeg_samples(f, rows, cols, bits_alloc, Process::Extended, frames)?
        }
        TransferSyntax::JpegLossless => {
            jpeg_samples(f, rows, cols, bits_alloc, Process::Lossless, frames)?
        }
        TransferSyntax::JpegProgressive => {
            jpeg_samples(f, rows, cols, bits_alloc, Process::Progressive, frames)?
        }
        _ => raw_samples(f, n, bits_alloc, index)?,
    };

    let slope = f
        .decimal(RESCALE_SLOPE)
        .filter(|s| *s != 0.0)
        .unwrap_or(1.0);
    let intercept = f.decimal(RESCALE_INTERCEPT).unwrap_or(0.0);
    let mask = (1u64 << bits_stored) - 1;
    let values = samples
        .into_iter()
        .map(|raw| {
            let v = (raw & mask) as i64;
            let v = if signed && (v >> (bits_stored - 1)) & 1 == 1 {
                v - (1i64 << bits_stored)
            } else {
                v
            };
            v as f64 * slope + intercept
        })
        .collect();
    Ok(Frame {
        rows,
        cols,
        photometric,
        values,
    })
}

fn raw_samples(f: &DicomFile, n: usize, bits: u32, index: usize) -> Result<Vec<u64>> {
    let bpp = (bits / 8) as usize;
    let data = f.value(PIXEL_DATA).ok_or_else(|| {
        Error::Invalid("uncompressed PixelData is missing or encapsulated".into())
    })?;
    let frame_bytes = n
        .checked_mul(bpp)
        .ok_or_else(|| Error::Invalid("image size overflows".into()))?;
    let start = index
        .checked_mul(frame_bytes)
        .ok_or_else(|| Error::Invalid("image size overflows".into()))?;
    let end = start
        .checked_add(frame_bytes)
        .ok_or_else(|| Error::Invalid("image size overflows".into()))?;
    if data.len() < end {
        return invalid(format!("PixelData has {} bytes, need {end}", data.len()));
    }
    Ok(data[start..end]
        .chunks_exact(bpp)
        .map(|c| sample_from(c, f.big_endian))
        .collect())
}

/// The bytes of frame `index` of an encapsulated object with `frames` frames.
///
/// Fragment 0 is the basic offset table when it is empty or holds one 32-bit
/// offset per frame. With one fragment per frame, the frame is that fragment.
/// Otherwise the table gives the byte offset of each frame's first fragment,
/// counted from the item tag of the first fragment (PS3.5 A.4). Multi-frame
/// data that fits neither layout is an error.
fn encapsulated_frame(f: &DicomFile, index: usize, frames: usize) -> Result<Vec<u8>> {
    let ranges = f
        .fragment_ranges(PIXEL_DATA)
        .ok_or_else(|| Error::Invalid("encapsulated PixelData is missing".into()))?;
    let Some(&(bot_start, bot_end)) = ranges.first() else {
        return invalid("encapsulated PixelData has no items");
    };
    let has_bot = bot_end == bot_start || bot_end - bot_start == 4 * frames;
    let (bot, items) = if has_bot {
        (Some((bot_start, bot_end)), &ranges[1..])
    } else {
        (None, ranges)
    };
    if items.is_empty() {
        return invalid("encapsulated PixelData has no frame data");
    }
    if frames == 1 {
        return Ok(items
            .iter()
            .flat_map(|&(s, t)| f.bytes[s..t].iter().copied())
            .collect());
    }
    if items.len() == frames {
        let (s, t) = items[index];
        return Ok(f.bytes[s..t].to_vec());
    }
    let table = match bot {
        Some((s, t)) if t - s == 4 * frames => &f.bytes[s..t],
        _ => {
            return invalid(
                "multi-frame PixelData has neither one fragment per frame nor an offset table",
            )
        }
    };
    let base = items[0].0.saturating_sub(8);
    let tag_pos: Vec<usize> = items
        .iter()
        .map(|&(s, _)| s.saturating_sub(8).saturating_sub(base))
        .collect();
    let mut first_item = Vec::with_capacity(frames);
    for chunk in table.as_chunks::<4>().0 {
        let offset = le_u32(chunk) as usize;
        match tag_pos.iter().position(|&p| p == offset) {
            Some(j) => first_item.push(j),
            None => return invalid("the offset table does not match the fragments"),
        }
    }
    if first_item.windows(2).any(|w| w[0] >= w[1]) {
        return invalid("the offset table is not increasing");
    }
    let start = first_item[index];
    let end = first_item.get(index + 1).copied().unwrap_or(items.len());
    Ok(items[start..end]
        .iter()
        .flat_map(|&(s, t)| f.bytes[s..t].iter().copied())
        .collect())
}

fn rle_samples(
    f: &DicomFile,
    n: usize,
    bits: u32,
    index: usize,
    frames: usize,
) -> Result<Vec<u64>> {
    let bpp = (bits / 8) as usize;
    let frame = encapsulated_frame(f, index, frames)?;
    if frame.len() < 64 {
        return invalid("RLE frame header is truncated");
    }
    let segments = le_u32(&frame[0..4]) as usize;
    if segments != bpp {
        return invalid(format!("RLE frame has {segments} segments, expected {bpp}"));
    }
    let offsets: Vec<usize> = (0..segments)
        .map(|i| le_u32(&frame[4 + 4 * i..8 + 4 * i]) as usize)
        .collect();
    let mut planes = Vec::with_capacity(segments);
    for (i, &start) in offsets.iter().enumerate() {
        let end = offsets.get(i + 1).copied().unwrap_or(frame.len());
        let seg = frame
            .get(start..end)
            .ok_or_else(|| Error::Invalid("RLE segment offset is out of range".into()))?;
        planes.push(packbits(seg, n)?);
    }
    Ok((0..n)
        .map(|k| {
            planes
                .iter()
                .fold(0u64, |acc, p| (acc << 8) | u64::from(p[k]))
        })
        .collect())
}

/// Decodes the JPEG stream of an encapsulated object. The fragments after the
/// basic offset table are concatenated to form the stream. The decoded samples
/// are checked against Rows, Columns and BitsAllocated. The rescale and
/// BitsStored handling in `read_frame` then applies as for other syntaxes.
fn jpeg_samples(
    f: &DicomFile,
    rows: usize,
    cols: usize,
    bits: u32,
    process: Process,
    frames: usize,
) -> Result<Vec<u64>> {
    if frames > 1 {
        return unsupported("multi-frame JPEG (NumberOfFrames above 1)");
    }
    let stream = encapsulated_frame(f, 0, 1)?;
    let img = jpeg::decode(&stream, process)?;
    if img.components != 1 {
        return unsupported(format!(
            "JPEG with {} components (colour data)",
            img.components
        ));
    }
    if img.width != cols || img.height != rows {
        return invalid("JPEG dimensions differ from Rows and Columns");
    }
    if u32::from(img.precision) > bits {
        return invalid("JPEG precision is above BitsAllocated");
    }
    Ok(img.samples.into_iter().map(u64::from).collect())
}

fn le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Decodes one PackBits segment (DICOM PS3.5 Annex G) into exactly `n` bytes.
/// Bytes after the first `n` output bytes are ignored, which tolerates the
/// even-length padding that writers add.
fn packbits(src: &[u8], n: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut i = 0;
    while out.len() < n {
        let Some(&control) = src.get(i) else {
            return invalid("RLE segment ends before the frame is full");
        };
        i += 1;
        let control = control as i8;
        if control >= 0 {
            let run = control as usize + 1;
            let lit = src
                .get(i..i + run)
                .ok_or_else(|| Error::Invalid("RLE literal run is truncated".into()))?;
            if out.len() + run > n {
                return invalid("RLE segment is longer than the frame");
            }
            out.extend_from_slice(lit);
            i += run;
        } else if control == -128 {
            // No-op code.
        } else {
            let run = (1 - i16::from(control)) as usize;
            let Some(&byte) = src.get(i) else {
                return invalid("RLE repeat run is truncated");
            };
            i += 1;
            if out.len() + run > n {
                return invalid("RLE segment is longer than the frame");
            }
            out.extend(std::iter::repeat_n(byte, run));
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Series assembly and geometry
// ---------------------------------------------------------------------------

/// Converts an LPS vector or point to RAS by negating x and y.
fn lps_to_ras(v: [f64; 3]) -> [f64; 3] {
    [-v[0], -v[1], v[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalise(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = dot(v, v).sqrt();
    (len > 1e-12).then(|| [v[0] / len, v[1] / len, v[2] / len])
}

fn orientation(f: &DicomFile) -> Option<[f64; 6]> {
    let v = f.decimals(IMAGE_ORIENTATION).filter(|v| v.len() == 6)?;
    Some([v[0], v[1], v[2], v[3], v[4], v[5]])
}

fn position(f: &DicomFile) -> Option<[f64; 3]> {
    let v = f.decimals(IMAGE_POSITION).filter(|v| v.len() == 3)?;
    Some([v[0], v[1], v[2]])
}

/// Values of `path` in each item of the functional group sequence `group`. The
/// path names sequences to enter and then the element to collect. Returns `None`
/// when the sequence is absent.
fn functional_values<'a>(
    f: &'a DicomFile,
    group: u32,
    path: &[u32],
) -> Result<Option<Vec<Vec<&'a [u8]>>>> {
    let Some(e) = f.elements.get(&group) else {
        return Ok(None);
    };
    let mut c = Cursor {
        b: &f.bytes[..e.end],
        pos: e.start,
        be: f.big_endian,
    };
    sequence_items(&mut c, f.syntax.explicit(), path, 0).map(Some)
}

/// The first value of `path` found in the shared functional groups, or else in
/// the per-frame groups.
fn functional_first<'a>(f: &'a DicomFile, path: &[u32]) -> Result<Option<&'a [u8]>> {
    for group in [SHARED_GROUPS, PER_FRAME_GROUPS] {
        if let Some(items) = functional_values(f, group, path)? {
            if let Some(v) = items.iter().find_map(|vals| vals.first().copied()) {
                return Ok(Some(v));
            }
        }
    }
    Ok(None)
}

fn functional_orientation(f: &DicomFile) -> Result<Option<[f64; 6]>> {
    let path = [PLANE_ORIENTATION_SEQ, IMAGE_ORIENTATION];
    let v = functional_first(f, &path)?.and_then(decimals_of);
    Ok(v.filter(|v| v.len() == 6)
        .map(|v| [v[0], v[1], v[2], v[3], v[4], v[5]]))
}

/// Frame positions from the per-frame functional groups. `None` when the
/// object has no such positions.
fn frame_positions(f: &DicomFile) -> Result<Option<Vec<[f64; 3]>>> {
    let path = [PLANE_POSITION_SEQ, IMAGE_POSITION];
    let Some(items) = functional_values(f, PER_FRAME_GROUPS, &path)? else {
        return Ok(None);
    };
    if items.iter().all(Vec::is_empty) {
        return Ok(None);
    }
    items
        .iter()
        .map(|vals| {
            vals.first()
                .copied()
                .and_then(decimals_of)
                .filter(|v| v.len() == 3)
                .map(|v| [v[0], v[1], v[2]])
                .ok_or_else(|| {
                    Error::Invalid("a per-frame functional group lacks ImagePositionPatient".into())
                })
        })
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

/// Positions of the frames of one multi-frame object, in frame order. The
/// fallbacks are documented at the top of this module.
fn multi_frame_positions(
    f: &DicomFile,
    frames: usize,
    normal: [f64; 3],
    warnings: &mut Vec<String>,
) -> Result<Vec<[f64; 3]>> {
    if let Some(p) = frame_positions(f)? {
        if p.len() != frames {
            return invalid(format!(
                "PerFrameFunctionalGroupsSequence has {} positions for {frames} frames",
                p.len()
            ));
        }
        return Ok(p);
    }
    let origin = position(f).ok_or_else(|| {
        Error::Invalid(
            "multi-frame object has no frame positions: no PerFrameFunctionalGroupsSequence and no ImagePositionPatient"
                .into(),
        )
    })?;
    let spacing = f
        .decimal(SPACING_BETWEEN_SLICES)
        .filter(|s| *s > 0.0)
        .ok_or_else(|| {
            Error::Invalid(
                "multi-frame object has no frame positions and no SpacingBetweenSlices; geometry cannot be determined"
                    .into(),
            )
        })?;
    warnings.push(format!(
        "PerFrameFunctionalGroupsSequence absent: frames placed {spacing} mm apart along the slice normal from ImagePositionPatient"
    ));
    Ok((0..frames)
        .map(|k| {
            let d = k as f64 * spacing;
            [
                origin[0] + d * normal[0],
                origin[1] + d * normal[1],
                origin[2] + d * normal[2],
            ]
        })
        .collect())
}

/// One frame of the volume: the file that holds it and its index in that file.
#[derive(Debug, Clone, Copy)]
struct Slot {
    file: usize,
    frame: usize,
}

/// Assembles a volume from one or more files that share a series, or from one
/// multi-frame object. Each frame becomes one slice. A single-frame file becomes
/// a volume with one slice.
#[allow(clippy::too_many_lines)] // One pass over the series: ordering, spacing, decode, geometry.
fn build_series<T: Pixel>(files: &[DicomFile], opts: DicomOptions) -> Result<DicomSeries<T>> {
    let first = files
        .first()
        .ok_or_else(|| Error::Invalid("no DICOM slices".into()))?;
    let counts = files
        .iter()
        .map(frame_count)
        .collect::<Result<Vec<usize>>>()?;
    let total: usize = counts.iter().sum();
    let multi = counts.iter().any(|&c| c > 1);
    if multi && files.len() > 1 {
        return unsupported("multi-frame object together with other files in one series");
    }
    let lenient = files.len() == 1 && total == 1;
    let mut warnings = Vec::new();

    // Orientation: x is the column direction and y the row direction (LPS).
    let iop = match orientation(first) {
        Some(v) => v,
        None => match functional_orientation(first)? {
            Some(v) => v,
            None if lenient => {
                warnings.push("ImageOrientationPatient missing; identity assumed".into());
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            }
            None => return invalid("slice lacks ImageOrientationPatient"),
        },
    };
    if !lenient {
        for f in &files[1..] {
            let other = orientation(f)
                .ok_or_else(|| Error::Invalid("slice lacks ImageOrientationPatient".into()))?;
            if iop.iter().zip(other).any(|(a, b)| (a - b).abs() > 1e-4) {
                return invalid("slices disagree on ImageOrientationPatient");
            }
        }
    }
    let x_dir = normalise([iop[0], iop[1], iop[2]])
        .ok_or_else(|| Error::Invalid("ImageOrientationPatient is degenerate".into()))?;
    let y_dir = normalise([iop[3], iop[4], iop[5]])
        .ok_or_else(|| Error::Invalid("ImageOrientationPatient is degenerate".into()))?;
    let normal = cross(x_dir, y_dir);

    // One position per frame. Slot k is the file and frame that position k belongs to.
    let (slots, ipp): (Vec<Slot>, Vec<[f64; 3]>) = if multi {
        let ipp = multi_frame_positions(first, total, normal, &mut warnings)?;
        (
            (0..total).map(|frame| Slot { file: 0, frame }).collect(),
            ipp,
        )
    } else {
        let mut ipp = Vec::with_capacity(files.len());
        for f in files {
            match position(f) {
                Some(p) => ipp.push(p),
                None if lenient => {
                    warnings.push("ImagePositionPatient missing; origin set to zero".into());
                    ipp.push([0.0; 3]);
                }
                None => return invalid("slice lacks ImagePositionPatient"),
            }
        }
        (
            (0..files.len())
                .map(|file| Slot { file, frame: 0 })
                .collect(),
            ipp,
        )
    };
    let n = slots.len();

    // Positions along the normal decide the slice order.
    let proj: Vec<f64> = ipp.iter().map(|&p| dot(p, normal)).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| proj[a].total_cmp(&proj[b]));
    let sorted: Vec<f64> = order.iter().map(|&i| proj[i]).collect();

    let slice_spacing = if n >= 2 {
        let diffs: Vec<f64> = sorted.windows(2).map(|w| w[1] - w[0]).collect();
        if diffs.iter().any(|d| *d < 1e-6) {
            return invalid("two slices share the same position");
        }
        let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
        let min = diffs.iter().copied().fold(f64::INFINITY, f64::min);
        let max = diffs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let tol = (0.01 * mean).max(1e-3);
        if max - min > tol {
            return Err(Error::NonUniformSpacing {
                min_mm: min,
                max_mm: max,
            });
        }
        if let Some(sbs) = first.decimal(SPACING_BETWEEN_SLICES) {
            if (sbs - mean).abs() > tol {
                warnings.push(format!(
                    "SpacingBetweenSlices {sbs} differs from the position spacing {mean}; positions were used"
                ));
            }
        }
        mean
    } else {
        let s = first
            .decimal(SLICE_THICKNESS)
            .or_else(|| first.decimal(SPACING_BETWEEN_SLICES))
            .filter(|s| *s > 0.0);
        if let Some(s) = s {
            s
        } else {
            warnings.push("slice thickness missing; 1 mm assumed".into());
            1.0
        }
    };

    if let Some(tilt) = first.decimal(GANTRY_TILT) {
        if tilt.abs() > 1e-6 {
            warnings.push(format!(
                "gantry tilt of {tilt} degrees: the grid is not resampled and may not be orthogonal"
            ));
        }
    }

    // In-plane spacing. PixelSpacing is [row spacing, column spacing].
    let spacing = match first.decimals(PIXEL_SPACING) {
        Some(v) => Some(v),
        None => {
            functional_first(first, &[PIXEL_MEASURES_SEQ, PIXEL_SPACING])?.and_then(decimals_of)
        }
    };
    let (row_sp, col_sp) = match spacing.filter(|v| v.len() == 2) {
        Some(v) if v[0] > 0.0 && v[1] > 0.0 => (v[0], v[1]),
        Some(_) => return invalid("PixelSpacing must be positive"),
        None => {
            warnings.push("PixelSpacing missing; 1 mm assumed".into());
            (1.0, 1.0)
        }
    };

    // Decode in sorted order, one frame at a time.
    let mut data: Vec<T> = Vec::new();
    let mut dims: Option<(usize, usize)> = None;
    let mut photometric = String::new();
    for &i in &order {
        let slot = slots[i];
        let frame = read_frame(&files[slot.file], slot.frame)?;
        match dims {
            None => {
                dims = Some((frame.rows, frame.cols));
                photometric.clone_from(&frame.photometric);
            }
            Some((r, c)) if r != frame.rows || c != frame.cols => {
                return invalid("slices disagree on Rows or Columns");
            }
            Some(_) => {}
        }
        data.extend(frame.values.into_iter().map(T::from_f64));
    }
    let (rows, cols) = dims.ok_or_else(|| Error::Invalid("no DICOM slices".into()))?;

    // Geometry: columns are x, rows are y, slices are z. Convert LPS to RAS.
    let origin = lps_to_ras(ipp[order[0]]);
    let axes = [lps_to_ras(x_dir), lps_to_ras(y_dir), lps_to_ras(normal)];
    let mut direction = vec![0.0; 9];
    for (k, axis) in axes.iter().enumerate() {
        for (r, &v) in axis.iter().enumerate() {
            direction[r * 3 + k] = v;
        }
    }
    let geometry = Geometry::new(
        vec![col_sp, row_sp, slice_spacing],
        origin.to_vec(),
        direction,
    )?;
    let mut image = Image::from_vec(&[cols, rows, n], data)?;
    image.set_geometry(geometry)?;

    let patient = (!opts.skip_phi).then(|| PatientTags {
        name: first.text(PATIENT_NAME).unwrap_or_default(),
        id: first.text(PATIENT_ID).unwrap_or_default(),
        birth_date: first.text(PATIENT_BIRTH_DATE).unwrap_or_default(),
        sex: first.text(PATIENT_SEX).unwrap_or_default(),
    });
    let metadata = DicomMetadata {
        series_uid: first.series_uid().unwrap_or_default(),
        transfer_syntax: first.syntax.uid().to_string(),
        modality: first.text(MODALITY).unwrap_or_default(),
        series_description: first.text(SERIES_DESCRIPTION).unwrap_or_default(),
        photometric,
        patient,
    };
    Ok(DicomSeries {
        image,
        metadata,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    mod progressive {
        use super::*;

        const GRAY_PROGRESSIVE: &[u8] = include_bytes!("../tests/data/gray37x29_progressive.jpg");
        const GRAY_BASELINE: &[u8] = include_bytes!("../tests/data/gray37x29_baseline.jpg");

        #[test]
        fn progressive_jpeg_decodes_through_dicom_and_matches_baseline() {
            let spec = |stream: &[u8]| {
                let mut s = Spec::new(29, 37, 0.0, vec![0; 37 * 29]);
                s.jpeg = Some(vec![stream.to_vec()]);
                s
            };
            let prog = object(
                TransferSyntax::JpegProgressive,
                &spec(GRAY_PROGRESSIVE),
                true,
            );
            let base = object(TransferSyntax::JpegBaseline, &spec(GRAY_BASELINE), true);
            let p: DicomSeries<u8> = read_dicom_bytes(&prog, &DicomOptions::default()).unwrap();
            let b: DicomSeries<u8> = read_dicom_bytes(&base, &DicomOptions::default()).unwrap();
            assert_eq!(p.metadata.transfer_syntax, "1.2.840.10008.1.2.4.55");
            assert_eq!(p.image.data(), b.image.data());
        }

        #[test]
        fn progressive_uid_round_trips() {
            assert_eq!(
                TransferSyntax::from_uid("1.2.840.10008.1.2.4.55"),
                Some(TransferSyntax::JpegProgressive)
            );
            assert_eq!(
                TransferSyntax::JpegProgressive.uid(),
                "1.2.840.10008.1.2.4.55"
            );
        }
    }

    use super::*;

    const CT_UID: &str = "1.2.3.4.5";
    const PATIENT_NAME_TEXT: &str = "Synthetic^Patient";

    /// Element writer for one transfer syntax. Used to build test objects.
    struct Writer {
        be: bool,
        explicit: bool,
        out: Vec<u8>,
    }

    impl Writer {
        fn new(syntax: TransferSyntax) -> Self {
            Writer {
                be: syntax.big_endian(),
                explicit: syntax.explicit(),
                out: Vec::new(),
            }
        }

        fn u16(&mut self, v: u16) {
            let b = if self.be {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            };
            self.out.extend_from_slice(&b);
        }

        fn u32(&mut self, v: u32) {
            let b = if self.be {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            };
            self.out.extend_from_slice(&b);
        }

        fn header(&mut self, tag: u32, vr: [u8; 2], len: u32) {
            self.u16((tag >> 16) as u16);
            self.u16(tag as u16);
            if self.explicit {
                self.out.extend_from_slice(&vr);
                if is_long_vr(vr) {
                    self.out.extend_from_slice(&[0, 0]);
                    self.u32(len);
                } else {
                    self.u16(len as u16);
                }
            } else {
                self.u32(len);
            }
        }

        #[allow(clippy::trivially_copy_pass_by_ref)] // Call sites read better with byte literals.
        fn text(&mut self, tag: u32, vr: &[u8; 2], s: &str) {
            let mut v = s.as_bytes().to_vec();
            if v.len() % 2 == 1 {
                v.push(b' ');
            }
            self.header(tag, *vr, v.len() as u32);
            self.out.extend_from_slice(&v);
        }

        fn us(&mut self, tag: u32, v: u16) {
            self.header(tag, *b"US", 2);
            self.u16(v);
        }

        fn bytes(&mut self, tag: u32, vr: [u8; 2], v: &[u8]) {
            let mut v = v.to_vec();
            if v.len() % 2 == 1 {
                v.push(0);
            }
            self.header(tag, vr, v.len() as u32);
            self.out.extend_from_slice(&v);
        }

        fn item(&mut self, tag: u32, len: u32) {
            self.u16((tag >> 16) as u16);
            self.u16(tag as u16);
            self.u32(len);
        }
    }

    /// One synthetic slice.
    #[derive(Clone)]
    #[allow(clippy::struct_excessive_bools)] // Each flag switches one tag on or off.
    struct Spec {
        rows: usize,
        cols: usize,
        bits: u16,
        stored: u16,
        signed: bool,
        photometric: &'static str,
        ipp: [f64; 3],
        iop: [f64; 6],
        pixel_spacing: [f64; 2],
        slope: Option<f64>,
        intercept: Option<f64>,
        tilt: Option<f64>,
        series_uid: &'static str,
        /// Raw stored values, row-major. Must hold rows * cols entries.
        pixels: Vec<u16>,
        /// Encapsulated frame fragments for JPEG syntaxes (no basic offset table).
        jpeg: Option<Vec<Vec<u8>>>,
        /// NumberOfFrames. Pixels hold all frames in order.
        frames: usize,
        /// Samples per pixel. Only 1 is decodable.
        spp: u16,
        /// Per-frame plane positions, written as PerFrameFunctionalGroupsSequence.
        frame_positions: Option<Vec<[f64; 3]>>,
        /// Whether the top-level ImagePositionPatient is written.
        top_position: bool,
        /// Whether the top-level ImageOrientationPatient is written.
        top_orientation: bool,
        /// SpacingBetweenSlices, written when set.
        sbs: Option<f64>,
        /// Writes each RLE frame as two fragments with a basic offset table.
        rle_split: bool,
    }

    impl Spec {
        fn new(rows: usize, cols: usize, z: f64, pixels: Vec<u16>) -> Self {
            Spec {
                rows,
                cols,
                bits: 16,
                stored: 16,
                signed: false,
                photometric: "MONOCHROME2",
                ipp: [-50.0, -30.0, z],
                iop: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                pixel_spacing: [0.5, 0.25],
                slope: None,
                intercept: None,
                tilt: None,
                series_uid: CT_UID,
                pixels,
                jpeg: None,
                frames: 1,
                spp: 1,
                frame_positions: None,
                top_position: true,
                top_orientation: true,
                sbs: None,
                rle_split: false,
            }
        }
    }

    fn dicom_text(v: [f64; 3]) -> String {
        format!("{}\\{}\\{}", v[0], v[1], v[2])
    }

    /// PackBits encoder, the inverse of the decoder under test.
    fn packbits_encode(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < data.len() {
            let run = data[i..]
                .iter()
                .take(128)
                .take_while(|&&b| b == data[i])
                .count();
            if run >= 2 {
                out.push((1 - run as i32) as i8 as u8);
                out.push(data[i]);
                i += run;
            } else {
                let mut j = i;
                while j < data.len()
                    && j - i < 128
                    && !(j + 1 < data.len() && data[j] == data[j + 1])
                {
                    j += 1;
                }
                out.push((j - i - 1) as u8);
                out.extend_from_slice(&data[i..j]);
                i = j;
            }
        }
        out
    }

    /// Encodes a slice as a dataset in the given transfer syntax, without Part 10 meta.
    #[allow(clippy::too_many_lines)] // One element per line, in tag order.
    fn dataset(syntax: TransferSyntax, s: &Spec) -> Vec<u8> {
        let mut w = Writer::new(syntax);
        w.text(SERIES_UID, b"UI", s.series_uid);
        w.text(MODALITY, b"CS", "CT");
        w.text(SERIES_DESCRIPTION, b"LO", "synthetic");
        w.text(PATIENT_NAME, b"PN", PATIENT_NAME_TEXT);
        w.text(PATIENT_ID, b"LO", "ID-0001");
        w.text(PATIENT_BIRTH_DATE, b"DA", "19700101");
        w.text(PATIENT_SEX, b"CS", "O");
        if s.top_position {
            w.text(IMAGE_POSITION, b"DS", &dicom_text(s.ipp));
        }
        if s.top_orientation {
            w.text(IMAGE_ORIENTATION, b"DS", &iop_text(s.iop));
        }
        w.text(
            PIXEL_SPACING,
            b"DS",
            &format!("{}\\{}", s.pixel_spacing[0], s.pixel_spacing[1]),
        );
        w.text(SLICE_THICKNESS, b"DS", "2");
        if let Some(t) = s.tilt {
            w.text(GANTRY_TILT, b"DS", &t.to_string());
        }
        w.us(SAMPLES_PER_PIXEL, s.spp);
        w.text(PHOTOMETRIC, b"CS", s.photometric);
        w.us(ROWS, s.rows as u16);
        w.us(COLUMNS, s.cols as u16);
        w.us(BITS_ALLOCATED, s.bits);
        w.us(BITS_STORED, s.stored);
        w.us(tag_of(0x0028, 0x0102), s.stored - 1);
        w.us(PIXEL_REPRESENTATION, u16::from(s.signed));
        if let Some(v) = s.slope {
            w.text(RESCALE_SLOPE, b"DS", &v.to_string());
        }
        if let Some(v) = s.intercept {
            w.text(RESCALE_INTERCEPT, b"DS", &v.to_string());
        }
        if s.frames > 1 {
            w.text(NUMBER_OF_FRAMES, b"IS", &s.frames.to_string());
        }
        if let Some(v) = s.sbs {
            w.text(SPACING_BETWEEN_SLICES, b"DS", &v.to_string());
        }

        if let Some(pos) = &s.frame_positions {
            w.header(PER_FRAME_GROUPS, *b"SQ", UNDEFINED);
            for p in pos {
                w.item(ITEM, UNDEFINED);
                w.header(PLANE_POSITION_SEQ, *b"SQ", UNDEFINED);
                w.item(ITEM, UNDEFINED);
                w.text(IMAGE_POSITION, b"DS", &dicom_text(*p));
                w.item(ITEM_DELIM, 0);
                w.item(SEQ_DELIM, 0);
                w.header(PLANE_ORIENTATION_SEQ, *b"SQ", UNDEFINED);
                w.item(ITEM, UNDEFINED);
                w.text(IMAGE_ORIENTATION, b"DS", &iop_text(s.iop));
                w.item(ITEM_DELIM, 0);
                w.item(SEQ_DELIM, 0);
                w.item(ITEM_DELIM, 0);
            }
            w.item(SEQ_DELIM, 0);
        }
        if syntax == TransferSyntax::RleLossless {
            let frames: Vec<Vec<u8>> = s
                .pixels
                .chunks(s.rows * s.cols)
                .map(|chunk| rle_frame(s.bits, chunk))
                .collect();
            // Each frame is one fragment, or two when `rle_split` is set.
            let parts: Vec<Vec<&[u8]>> = frames
                .iter()
                .map(|f| {
                    if s.rle_split {
                        let h = (f.len() / 2) & !1;
                        vec![&f[..h], &f[h..]]
                    } else {
                        vec![&f[..]]
                    }
                })
                .collect();
            w.header(PIXEL_DATA, *b"OB", UNDEFINED);
            if s.rle_split {
                // The offset table holds the position of each frame's first fragment.
                let mut table = Vec::new();
                let mut off = 0u32;
                for part in &parts {
                    table.extend(off.to_le_bytes());
                    for p in part {
                        off += 8 + p.len() as u32;
                    }
                }
                w.item(ITEM, table.len() as u32);
                w.out.extend(table);
            } else {
                w.item(ITEM, 0);
            }
            for part in parts.iter().flatten() {
                w.item(ITEM, part.len() as u32);
                w.out.extend_from_slice(part);
            }
            w.item(SEQ_DELIM, 0);
        } else if let Some(frags) = &s.jpeg {
            w.header(PIXEL_DATA, *b"OB", UNDEFINED);
            w.item(ITEM, 0);
            for frag in frags {
                let mut v = frag.clone();
                if v.len() % 2 == 1 {
                    v.push(0);
                }
                w.item(ITEM, v.len() as u32);
                w.out.extend_from_slice(&v);
            }
            w.item(SEQ_DELIM, 0);
        } else {
            let mut raw = Vec::new();
            for &v in &s.pixels {
                if s.bits == 8 {
                    raw.push(v as u8);
                } else if syntax.big_endian() {
                    raw.extend_from_slice(&v.to_be_bytes());
                } else {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
            }
            let vr = if s.bits == 8 { *b"OB" } else { *b"OW" };
            w.bytes(PIXEL_DATA, vr, &raw);
        }
        w.out
    }

    /// Full object, with a Part 10 preamble and meta when `part10` is set.
    fn object(syntax: TransferSyntax, s: &Spec, part10: bool) -> Vec<u8> {
        let mut data = dataset(syntax, s);
        if syntax == TransferSyntax::DeflatedExplicitLittle {
            use std::io::Write;
            let mut enc =
                flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
            enc.write_all(&data).unwrap();
            data = enc.finish().unwrap();
        }
        if !part10 {
            return data;
        }
        let mut meta = Writer::new(TransferSyntax::ExplicitLittle);
        meta.bytes(TRANSFER_SYNTAX_UID, *b"UI", syntax.uid().as_bytes());
        let mut out = vec![0u8; 128];
        out.extend_from_slice(b"DICM");
        out.extend(meta.out);
        out.extend(data);
        out
    }

    /// Image orientation as a DICOM decimal string.
    fn iop_text(iop: [f64; 6]) -> String {
        iop.map(|v| v.to_string()).join("\\")
    }

    /// One RLE Lossless frame (PS3.5 G): a 64-byte header and one PackBits segment
    /// per byte of sample, most significant byte first. Padded to an even length.
    fn rle_frame(bits: u16, px: &[u16]) -> Vec<u8> {
        let planes: Vec<Vec<u8>> = if bits == 8 {
            vec![px.iter().map(|&v| v as u8).collect()]
        } else {
            vec![
                px.iter().map(|&v| (v >> 8) as u8).collect(),
                px.iter().map(|&v| v as u8).collect(),
            ]
        };
        let mut frame = vec![0u8; 64];
        frame[0..4].copy_from_slice(&(planes.len() as u32).to_le_bytes());
        let mut body = Vec::new();
        for (i, plane) in planes.iter().enumerate() {
            let off = (64 + body.len()) as u32;
            frame[4 + 4 * i..8 + 4 * i].copy_from_slice(&off.to_le_bytes());
            let mut enc = packbits_encode(plane);
            if enc.len() % 2 == 1 {
                enc.push(0);
            }
            body.extend(enc);
        }
        frame.extend(body);
        if frame.len() % 2 == 1 {
            frame.push(0);
        }
        frame
    }

    /// Series of slices at the given z positions, with pixel values `100 * k + index`.
    fn series(rows: usize, cols: usize, zs: &[f64]) -> Vec<Spec> {
        zs.iter()
            .enumerate()
            .map(|(k, &z)| {
                let pixels = (0..rows * cols).map(|i| (100 * k + i) as u16).collect();
                Spec::new(rows, cols, z, pixels)
            })
            .collect()
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tpt-dcm-{tag}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_series(dir: &Path, syntax: TransferSyntax, specs: &[Spec]) {
        for (k, s) in specs.iter().enumerate() {
            fs::write(
                dir.join(format!("slice{k:03}.dcm")),
                object(syntax, s, true),
            )
            .unwrap();
        }
    }

    #[test]
    fn explicit_little_part10_round_trip() {
        let s = Spec::new(3, 4, 10.0, (0..12).map(|v| v * 7).collect());
        let bytes = object(TransferSyntax::ExplicitLittle, &s, true);
        let back: DicomSeries<f32> = read_dicom_bytes(&bytes, &DicomOptions::default()).unwrap();
        assert_eq!(back.image.shape(), &[4, 3, 1]);
        for (got, want) in back.image.data().iter().zip(&s.pixels) {
            assert_eq!(*got, f32::from(*want));
        }
        assert_eq!(back.metadata.transfer_syntax, "1.2.840.10008.1.2.1");
        assert_eq!(back.metadata.series_uid, CT_UID);
        assert_eq!(back.metadata.modality, "CT");
    }

    #[test]
    fn implicit_little_raw_dataset_round_trip() {
        let s = Spec::new(2, 5, 0.0, (1..=10).collect());
        let bytes = object(TransferSyntax::ImplicitLittle, &s, false);
        let opts = DicomOptions {
            raw_transfer_syntax: Some(TransferSyntax::ImplicitLittle),
            ..DicomOptions::default()
        };
        let back: DicomSeries<u16> = read_dicom_bytes(&bytes, &opts).unwrap();
        assert_eq!(back.image.data(), &s.pixels[..]);
        // Auto-detection must pick the same syntax.
        let auto: DicomSeries<u16> = read_dicom_bytes(&bytes, &DicomOptions::default()).unwrap();
        assert_eq!(auto.image.data(), &s.pixels[..]);
    }

    #[test]
    fn explicit_big_endian_round_trip_and_detection() {
        let s = Spec::new(2, 3, 0.0, vec![0x0102, 0xA0B0, 3, 4, 5, 0xFFFE]);
        let bytes = object(TransferSyntax::ExplicitBig, &s, false);
        // Raw explicit big endian is found without being told.
        let auto: DicomSeries<u16> = read_dicom_bytes(&bytes, &DicomOptions::default()).unwrap();
        assert_eq!(auto.image.data(), &s.pixels[..]);
        let mut part10 = s.clone();
        part10.bits = 16;
        let bytes = object(TransferSyntax::ExplicitBig, &part10, true);
        let back: DicomSeries<u16> = read_dicom_bytes(&bytes, &DicomOptions::default()).unwrap();
        assert_eq!(back.image.data(), &s.pixels[..]);
        assert_eq!(back.metadata.transfer_syntax, "1.2.840.10008.1.2.2");
    }

    #[test]
    fn rle_lossless_round_trip_for_8_and_16_bit() {
        let mut s8 = Spec::new(4, 6, 0.0, (0..24).map(|i| (i / 5) as u16).collect());
        s8.bits = 8;
        s8.stored = 8;
        let bytes = object(TransferSyntax::RleLossless, &s8, true);
        let back: DicomSeries<u8> = read_dicom_bytes(&bytes, &DicomOptions::default()).unwrap();
        let want: Vec<u8> = s8.pixels.iter().map(|&v| v as u8).collect();
        assert_eq!(back.image.data(), &want[..]);

        let s16 = Spec::new(
            3,
            5,
            0.0,
            vec![
                0, 0, 0, 0x1234, 0x1234, 0xBEEF, 7, 7, 7, 7, 0xFFFF, 1, 2, 3, 4,
            ],
        );
        let bytes = object(TransferSyntax::RleLossless, &s16, true);
        let back: DicomSeries<u16> = read_dicom_bytes(&bytes, &DicomOptions::default()).unwrap();
        assert_eq!(back.image.data(), &s16.pixels[..]);
    }

    #[test]
    fn deflated_explicit_little_round_trip() {
        let s = Spec::new(2, 2, 0.0, vec![9, 8, 7, 6]);
        let bytes = object(TransferSyntax::DeflatedExplicitLittle, &s, true);
        let back: DicomSeries<u16> = read_dicom_bytes(&bytes, &DicomOptions::default()).unwrap();
        assert_eq!(back.image.data(), &s.pixels[..]);
        assert_eq!(back.metadata.transfer_syntax, "1.2.840.10008.1.2.1.99");
    }

    #[test]
    fn rescale_and_signed_twelve_bit_values_are_decoded() {
        // Stored in 16 bits, 12 significant, signed: -5 is 0xFFB as two's complement.
        let mut s = Spec::new(1, 3, 0.0, vec![0x0FFB, 5, 0x0800]);
        s.stored = 12;
        s.bits = 16;
        s.signed = true;
        s.slope = Some(2.0);
        s.intercept = Some(10.0);
        let bytes = object(TransferSyntax::ExplicitLittle, &s, true);
        let back: DicomSeries<f64> = read_dicom_bytes(&bytes, &DicomOptions::default()).unwrap();
        // -5 -> 0, 5 -> 20, 0x800 is -2048 -> -4086.
        assert_eq!(back.image.data(), &[0.0, 20.0, -4086.0]);
    }

    #[test]
    fn monochrome1_values_are_returned_as_stored() {
        let mut s = Spec::new(1, 2, 0.0, vec![10, 200]);
        s.photometric = "MONOCHROME1";
        let bytes = object(TransferSyntax::ExplicitLittle, &s, true);
        let back: DicomSeries<u16> = read_dicom_bytes(&bytes, &DicomOptions::default()).unwrap();
        assert_eq!(back.image.data(), &[10, 200]);
        assert_eq!(back.metadata.photometric, "MONOCHROME1");
    }

    #[test]
    fn unsupported_codecs_and_colour_are_reported_not_decoded() {
        let s = Spec::new(1, 1, 0.0, vec![1]);
        // Part 10 objects whose transfer syntaxes are JPEG-LS and JPEG 2000.
        for uid in [&b"1.2.840.10008.1.2.4.80"[..], b"1.2.840.10008.1.2.4.91"] {
            let mut meta = Writer::new(TransferSyntax::ExplicitLittle);
            meta.bytes(TRANSFER_SYNTAX_UID, *b"UI", uid);
            let mut bytes = vec![0u8; 128];
            bytes.extend_from_slice(b"DICM");
            bytes.extend(meta.out);
            bytes.extend(dataset(TransferSyntax::ExplicitLittle, &s));
            let err = read_dicom_bytes::<u16>(&bytes, &DicomOptions::default()).unwrap_err();
            assert!(matches!(err, Error::Unsupported(_)), "{err}");
        }

        let mut colour = Spec::new(1, 1, 0.0, vec![1]);
        colour.photometric = "RGB";
        let bytes = object(TransferSyntax::ExplicitLittle, &colour, true);
        assert!(read_dicom_bytes::<u16>(&bytes, &DicomOptions::default()).is_err());
    }

    #[test]
    fn series_is_sorted_by_position_whatever_the_file_order() {
        let dir = temp_dir("sort");
        // Positions 2, 0, 3, 1 mm, stored under names that sort differently.
        let specs = series(2, 2, &[2.0, 0.0, 3.0, 1.0]);
        for (k, s) in specs.iter().enumerate() {
            let name = format!("{}.dcm", 9 - k);
            fs::write(
                dir.join(name),
                object(TransferSyntax::ExplicitLittle, s, true),
            )
            .unwrap();
        }
        let got: DicomSeries<f32> =
            read_dicom_series(&dir, None, &DicomOptions::default()).unwrap();
        assert_eq!(got.image.shape(), &[2, 2, 4]);
        // Slice z holds the spec whose position is z, which is index 1, 0, 3, 2 in input order.
        let by_z = [1usize, 3, 0, 2];
        for (z, &k) in by_z.iter().enumerate() {
            let v = got.image.get(&[0, 0, z]).unwrap();
            assert_eq!(v, (100 * k) as f32, "slice {z}");
        }
        let summary = list_dicom_series(&dir).unwrap();
        assert_eq!(summary.len(), 1);
        assert_eq!(summary[0].slice_count, 4);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn geometry_converts_lps_to_ras() {
        // LPS origin (-50, -30, 10) becomes RAS (50, 30, 10). Columns step
        // 0.25 mm and rows step 0.5 mm. Slices are 2 mm apart.
        let dir = temp_dir("geom");
        let specs = series(2, 3, &[10.0, 12.0]);
        write_series(&dir, TransferSyntax::ExplicitLittle, &specs);
        let got: DicomSeries<f32> =
            read_dicom_series(&dir, None, &DicomOptions::default()).unwrap();
        let g = got.image.geometry();
        assert_eq!(g.origin(), &[50.0, 30.0, 10.0]);
        assert_eq!(g.spacing(), &[0.25, 0.5, 2.0]);
        let aff = g.voxel_to_physical();
        let p = aff.apply(&[1.0, 0.0, 0.0]);
        assert!(
            (p[0] - 49.75).abs() < 1e-9 && (p[1] - 30.0).abs() < 1e-9,
            "{p:?}"
        );
        let p = aff.apply(&[0.0, 1.0, 0.0]);
        assert!(
            (p[0] - 50.0).abs() < 1e-9 && (p[1] - 29.5).abs() < 1e-9,
            "{p:?}"
        );
        let p = aff.apply(&[0.0, 0.0, 1.0]);
        assert!(
            (p[2] - 12.0).abs() < 1e-9 && (p[0] - 50.0).abs() < 1e-9,
            "{p:?}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn uneven_slice_spacing_is_an_error() {
        let dir = temp_dir("uneven");
        write_series(
            &dir,
            TransferSyntax::ExplicitLittle,
            &series(2, 2, &[0.0, 1.0, 3.0]),
        );
        let err = read_dicom_series::<f32>(&dir, None, &DicomOptions::default()).unwrap_err();
        assert!(matches!(err, Error::NonUniformSpacing { .. }), "{err}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn gantry_tilt_adds_a_warning() {
        let mut specs = series(2, 2, &[0.0, 1.0]);
        for s in &mut specs {
            s.tilt = Some(15.0);
        }
        let dir = temp_dir("tilt");
        write_series(&dir, TransferSyntax::ExplicitLittle, &specs);
        let got = read_dicom_series::<f32>(&dir, None, &DicomOptions::default()).unwrap();
        assert!(got.warnings.iter().any(|w| w.contains("gantry tilt")));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn several_series_need_a_uid_and_a_uid_selects_one() {
        let dir = temp_dir("multi");
        let mut a = series(2, 2, &[0.0, 1.0]);
        for s in &mut a {
            s.series_uid = "1.1.1";
        }
        let mut b = series(2, 2, &[0.0]);
        b[0].series_uid = "2.2.2";
        write_series(&dir, TransferSyntax::ExplicitLittle, &a);
        fs::write(
            dir.join("other.dcm"),
            object(TransferSyntax::ExplicitLittle, &b[0], true),
        )
        .unwrap();
        assert!(read_dicom_series::<f32>(&dir, None, &DicomOptions::default()).is_err());
        let one = read_dicom_series::<f32>(&dir, Some("2.2.2"), &DicomOptions::default()).unwrap();
        assert_eq!(one.image.shape(), &[2, 2, 1]);
        assert_eq!(list_dicom_series(&dir).unwrap().len(), 2);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn missing_position_in_a_series_is_an_error() {
        let dir = temp_dir("nopos");
        let specs = series(2, 2, &[0.0, 1.0]);
        // Rename the second slice's ImagePositionPatient tag to an unknown one.
        let mut bytes = object(TransferSyntax::ExplicitLittle, &specs[1], true);
        let needle = b"\x20\x00\x32\x00";
        let at = bytes.windows(4).position(|w| w == needle).unwrap();
        bytes[at + 2] = 0x33;
        fs::write(
            dir.join("a.dcm"),
            object(TransferSyntax::ExplicitLittle, &specs[0], true),
        )
        .unwrap();
        fs::write(dir.join("b.dcm"), bytes).unwrap();
        assert!(read_dicom_series::<f32>(&dir, None, &DicomOptions::default()).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn skip_phi_removes_patient_tags_and_debug_redacts_them() {
        let s = Spec::new(1, 1, 0.0, vec![1]);
        let bytes = object(TransferSyntax::ExplicitLittle, &s, true);
        let with: DicomSeries<u16> = read_dicom_bytes(&bytes, &DicomOptions::default()).unwrap();
        let patient = with.metadata.patient.clone().unwrap();
        assert_eq!(patient.name, PATIENT_NAME_TEXT);
        assert!(!format!("{patient:?}").contains("Synthetic"));
        let opts = DicomOptions {
            skip_phi: true,
            ..DicomOptions::default()
        };
        let without: DicomSeries<u16> = read_dicom_bytes(&bytes, &opts).unwrap();
        assert!(without.metadata.patient.is_none());
        assert!(!format!("{:?}", without.metadata).contains("Synthetic"));
    }

    #[test]
    fn corrupt_and_truncated_input_returns_errors_without_panicking() {
        let s = Spec::new(3, 4, 0.0, (0..12).collect());
        let mut inputs = vec![
            object(TransferSyntax::ExplicitLittle, &s, true),
            object(TransferSyntax::ImplicitLittle, &s, false),
            object(TransferSyntax::ExplicitBig, &s, false),
        ];
        let mut rle = s.clone();
        rle.bits = 8;
        rle.stored = 8;
        inputs.push(object(TransferSyntax::RleLossless, &rle, true));
        let opts = [
            DicomOptions::default(),
            DicomOptions {
                raw_transfer_syntax: Some(TransferSyntax::ImplicitLittle),
                ..DicomOptions::default()
            },
            DicomOptions {
                raw_transfer_syntax: Some(TransferSyntax::ExplicitBig),
                ..DicomOptions::default()
            },
        ];
        for full in &inputs {
            for len in 0..full.len() {
                for o in &opts {
                    let _ = read_dicom_bytes::<f32>(&full[..len], o);
                }
            }
        }

        // Pseudo-random bytes, some with a valid preamble, from a fixed LCG.
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..3000 {
            let len = (next() % 2048) as usize;
            let mut buf: Vec<u8> = (0..len).map(|_| next() as u8).collect();
            if round % 3 == 0 && buf.len() >= 132 {
                buf[128..132].copy_from_slice(b"DICM");
            }
            if round % 5 == 0 && buf.len() >= 8 {
                // Plausible explicit VR header with a huge length.
                buf[4..6].copy_from_slice(b"OW");
            }
            let _ = read_dicom_bytes::<f32>(&buf, &DicomOptions::default());
            let _ = read_dicom_bytes::<u8>(&buf, &opts[1]);
        }
    }

    #[test]
    fn jpeg_baseline_frame_decodes_through_dicom() {
        const GRAY: &[u8] = include_bytes!("../tests/data/gray16.jpg");
        let mut s = Spec::new(16, 16, 0.0, vec![0; 256]);
        s.bits = 8;
        s.stored = 8;
        s.jpeg = Some(vec![GRAY.to_vec()]);
        let bytes = object(TransferSyntax::JpegBaseline, &s, true);
        let back: DicomSeries<f32> = read_dicom_bytes(&bytes, &DicomOptions::default()).unwrap();
        assert_eq!(back.image.shape(), &[16, 16, 1]);
        assert_eq!(back.metadata.transfer_syntax, "1.2.840.10008.1.2.4.50");
        let direct = jpeg::decode(GRAY, Process::Baseline).unwrap();
        for (got, want) in back.image.data().iter().zip(&direct.samples) {
            assert_eq!(*got, f32::from(*want));
        }
    }

    #[test]
    fn jpeg_lossless_fragments_are_joined_and_rescaled() {
        // 12-bit samples in 16-bit storage, rescaled by 2 and offset by 10.
        let (rows, cols) = (4, 6);
        let raw: Vec<u16> = (0..24).map(|i| (i * 37 % 4096) as u16).collect();
        let mut raw = raw;
        raw[5] = 4091; // -5 when read as signed 12-bit.
        let stream = jpeg::tests::encode_lossless(&raw, cols, rows, 12, 1, 0, 0);
        // DICOM item lengths are even, so the split point is too.
        let split = (stream.len() / 2) & !1;
        let mut s = Spec::new(rows, cols, 0.0, vec![0; rows * cols]);
        s.bits = 16;
        s.stored = 12;
        s.signed = true;
        s.slope = Some(2.0);
        s.intercept = Some(10.0);
        s.jpeg = Some(vec![stream[..split].to_vec(), stream[split..].to_vec()]);
        let bytes = object(TransferSyntax::JpegLossless, &s, true);
        let back: DicomSeries<f64> = read_dicom_bytes(&bytes, &DicomOptions::default()).unwrap();
        assert_eq!(back.image.shape(), &[cols, rows, 1]);
        for (got, &v) in back.image.data().iter().zip(&raw) {
            let signed = if v >= 2048 {
                f64::from(v) - 4096.0
            } else {
                f64::from(v)
            };
            assert_eq!(*got, signed * 2.0 + 10.0);
        }
    }

    #[test]
    fn jpeg_frame_with_wrong_size_or_colour_is_rejected() {
        const RGB: &[u8] = include_bytes!("../tests/data/rgb16_444.jpg");
        const GRAY: &[u8] = include_bytes!("../tests/data/gray16.jpg");
        // A three-component stream in an object that declares one sample per pixel.
        let mut s = Spec::new(16, 16, 0.0, vec![0; 256]);
        s.bits = 8;
        s.stored = 8;
        s.jpeg = Some(vec![RGB.to_vec()]);
        let bytes = object(TransferSyntax::JpegBaseline, &s, true);
        let err = read_dicom_bytes::<f32>(&bytes, &DicomOptions::default()).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{err}");
        // A grayscale stream whose size differs from Rows and Columns.
        let mut s = Spec::new(8, 16, 0.0, vec![0; 128]);
        s.bits = 8;
        s.stored = 8;
        s.jpeg = Some(vec![GRAY.to_vec()]);
        let bytes = object(TransferSyntax::JpegBaseline, &s, true);
        let err = read_dicom_bytes::<f32>(&bytes, &DicomOptions::default()).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "{err}");
    }

    #[test]
    fn truncated_jpeg_frames_error_without_panicking() {
        const GRAY: &[u8] = include_bytes!("../tests/data/gray16.jpg");
        for len in 0..GRAY.len() {
            let mut s = Spec::new(16, 16, 0.0, vec![0; 256]);
            s.bits = 8;
            s.stored = 8;
            s.jpeg = Some(vec![GRAY[..len].to_vec()]);
            let bytes = object(TransferSyntax::JpegBaseline, &s, true);
            let r = read_dicom_bytes::<f32>(&bytes, &DicomOptions::default());
            if len < GRAY.len() / 2 {
                assert!(r.is_err(), "truncation to {len} decoded");
            }
        }
    }
    /// A 2 x 3 multi-frame object of `frames` frames, values `1000 + index`.
    fn multi_frame(frames: usize, zs: Option<Vec<[f64; 3]>>) -> Spec {
        let pixels = (0..6 * frames).map(|i| (1000 + i) as u16).collect();
        let mut s = Spec::new(2, 3, 0.0, pixels);
        s.frames = frames;
        s.frame_positions = zs;
        s
    }

    #[test]
    fn multi_frame_uncompressed_is_read_as_slices_in_position_order() {
        // Frames are stored at z = 2, 0, 1 mm, so file frame 1 is the first slice.
        let zs = vec![
            [-50.0, -30.0, 2.0],
            [-50.0, -30.0, 0.0],
            [-50.0, -30.0, 1.0],
        ];
        let s = multi_frame(3, Some(zs));
        let implicit = object(TransferSyntax::ImplicitLittle, &s, false);
        let raw = DicomOptions {
            raw_transfer_syntax: Some(TransferSyntax::ImplicitLittle),
            ..DicomOptions::default()
        };
        let explicit = object(TransferSyntax::ExplicitLittle, &s, true);
        for (bytes, opts) in [(implicit, raw), (explicit, DicomOptions::default())] {
            let got: DicomSeries<f32> = read_dicom_bytes(&bytes, &opts).unwrap();
            assert_eq!(got.image.shape(), &[3, 2, 3]);
            for (z, frame) in [1usize, 2, 0].into_iter().enumerate() {
                for r in 0..2 {
                    for c in 0..3 {
                        let want = (1000 + frame * 6 + r * 3 + c) as f32;
                        assert_eq!(got.image.get(&[c, r, z]).unwrap(), want);
                    }
                }
            }
            assert_eq!(got.image.geometry().origin(), &[50.0, 30.0, 0.0]);
            assert_eq!(got.image.geometry().spacing()[2], 1.0);
        }
    }

    #[test]
    fn multi_frame_without_frame_positions_uses_spacing_between_slices() {
        let mut s = multi_frame(3, None);
        s.sbs = Some(1.5);
        let bytes = object(TransferSyntax::ExplicitLittle, &s, true);
        let got: DicomSeries<f32> = read_dicom_bytes(&bytes, &DicomOptions::default()).unwrap();
        assert_eq!(got.image.shape(), &[3, 2, 3]);
        assert_eq!(got.image.geometry().spacing()[2], 1.5);
        assert_eq!(got.image.geometry().origin(), &[50.0, 30.0, 0.0]);
        assert!(got
            .warnings
            .iter()
            .any(|w| w.contains("PerFrameFunctionalGroupsSequence absent")));
        for z in 0..3 {
            assert_eq!(got.image.get(&[0, 0, z]).unwrap(), (1000 + z * 6) as f32);
        }
        // Without any spacing the geometry is not invented.
        s.sbs = None;
        let bytes = object(TransferSyntax::ExplicitLittle, &s, true);
        let err = read_dicom_bytes::<f32>(&bytes, &DicomOptions::default()).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "{err}");
    }

    #[test]
    fn multi_frame_without_any_position_is_an_error() {
        let mut s = multi_frame(2, None);
        s.top_position = false;
        s.sbs = Some(1.0);
        let bytes = object(TransferSyntax::ExplicitLittle, &s, true);
        let err = read_dicom_bytes::<f32>(&bytes, &DicomOptions::default()).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "{err}");
    }

    #[test]
    fn multi_frame_uneven_positions_are_an_error() {
        let zs = vec![
            [-50.0, -30.0, 0.0],
            [-50.0, -30.0, 1.0],
            [-50.0, -30.0, 3.0],
        ];
        let bytes = object(
            TransferSyntax::ExplicitLittle,
            &multi_frame(3, Some(zs)),
            true,
        );
        let err = read_dicom_bytes::<f32>(&bytes, &DicomOptions::default()).unwrap_err();
        assert!(matches!(err, Error::NonUniformSpacing { .. }), "{err}");
    }

    #[test]
    fn enhanced_positions_and_orientation_come_from_functional_groups() {
        let zs = vec![[-50.0, -30.0, 4.0], [-50.0, -30.0, 2.0]];
        let mut s = multi_frame(2, Some(zs));
        s.top_position = false;
        s.top_orientation = false;
        let bytes = object(TransferSyntax::ExplicitLittle, &s, true);
        let got: DicomSeries<f32> = read_dicom_bytes(&bytes, &DicomOptions::default()).unwrap();
        assert_eq!(got.image.shape(), &[3, 2, 2]);
        assert_eq!(got.image.geometry().origin(), &[50.0, 30.0, 2.0]);
        assert_eq!(got.image.geometry().spacing()[2], 2.0);
        // File frame 1 is at z = 2 mm, so it is the first slice.
        assert_eq!(got.image.get(&[0, 0, 0]).unwrap(), 1006.0);
    }

    #[test]
    fn multi_frame_rle_reads_one_fragment_per_frame_and_with_an_offset_table() {
        for split in [false, true] {
            let mut s = Spec::new(4, 6, 0.0, (0..72).map(|i| (i / 5) as u16).collect());
            s.bits = 8;
            s.stored = 8;
            s.frames = 3;
            s.sbs = Some(1.0);
            s.rle_split = split;
            let bytes = object(TransferSyntax::RleLossless, &s, true);
            let got: DicomSeries<u8> = read_dicom_bytes(&bytes, &DicomOptions::default()).unwrap();
            assert_eq!(got.image.shape(), &[6, 4, 3]);
            let want: Vec<u8> = s.pixels.iter().map(|&v| v as u8).collect();
            assert_eq!(got.image.data(), &want[..], "split {split}");
        }
    }

    #[test]
    fn multi_frame_jpeg_is_unsupported() {
        const GRAY: &[u8] = include_bytes!("../tests/data/gray16.jpg");
        let mut s = Spec::new(16, 16, 0.0, vec![0; 256 * 2]);
        s.frames = 2;
        s.bits = 8;
        s.stored = 8;
        s.sbs = Some(1.0);
        s.jpeg = Some(vec![GRAY.to_vec()]);
        let bytes = object(TransferSyntax::JpegBaseline, &s, true);
        let err = read_dicom_bytes::<f32>(&bytes, &DicomOptions::default()).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{err}");
    }

    #[test]
    fn colour_objects_are_unsupported_not_flattened() {
        for photometric in ["RGB", "YBR_FULL", "YBR_FULL_422"] {
            let mut s = Spec::new(2, 2, 0.0, vec![1, 2, 3, 4]);
            s.photometric = photometric;
            s.spp = 3;
            let bytes = object(TransferSyntax::ExplicitLittle, &s, true);
            let err = read_dicom_bytes::<u16>(&bytes, &DicomOptions::default()).unwrap_err();
            assert!(matches!(err, Error::Unsupported(_)), "{photometric}: {err}");
        }
    }

    #[test]
    fn jpeg_extended_twelve_bit_frame_decodes_through_dicom() {
        let blocks = [4095u16, 1, 3000, 2048];
        let stream = jpeg::tests::encode_constant_blocks(&blocks, 16, 16, 12, 0xC1);
        let mut s = Spec::new(16, 16, 0.0, vec![0; 256]);
        s.bits = 16;
        s.stored = 12;
        s.jpeg = Some(vec![stream]);
        let bytes = object(TransferSyntax::JpegExtended, &s, true);
        let got: DicomSeries<u16> = read_dicom_bytes(&bytes, &DicomOptions::default()).unwrap();
        assert_eq!(got.image.shape(), &[16, 16, 1]);
        assert_eq!(got.metadata.transfer_syntax, "1.2.840.10008.1.2.4.51");
        for (i, &v) in got.image.data().iter().enumerate() {
            let block = (i / 16 / 8) * 2 + (i % 16) / 8;
            assert_eq!(v, blocks[block], "sample {i}");
        }
    }
}
