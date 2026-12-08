//! Bounded-memory access to large volumes.
//!
//! [`SlabReader`] reads a range of slices along the last axis of an
//! uncompressed file, so memory use is one slab rather than the whole volume.
//! [`NiftiWriter`] writes an uncompressed NIfTI-1 file one slab at a time.
//!
//! Gzip-compressed input and output cannot be streamed this way, so both
//! return [`Error::Unsupported`](crate::Error::Unsupported) for it.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use tpt_imaging_core::{Geometry, Image, Pixel};

use crate::datatype::{self, DataType, Endian};
use crate::error::{invalid, unsupported, Result};
use crate::{analyze, nifti, nrrd, Format, Parsed};

/// Bytes read from the start of a file to parse its header. NIfTI extensions
/// and NRRD headers are far smaller than this.
const HEADER_PREFIX: u64 = 1 << 20;

/// Reads slabs of slices from an uncompressed NIfTI, NRRD or Analyze file.
///
/// Slabs are taken along the last axis. For a 3-D volume that is z.
///
/// ```no_run
/// # fn main() -> tpt_imaging_io::Result<()> {
/// let mut reader = tpt_imaging_io::SlabReader::open("big.nii")?;
/// let n = reader.shape()[2];
/// for z in (0..n).step_by(16) {
///     let slab = reader.read_slab::<f32>(z, 16.min(n - z))?;
///     println!("{:?}", slab.shape());
/// }
/// # Ok(()) }
/// ```
#[derive(Debug)]
pub struct SlabReader {
    file: File,
    offset: u64,
    format: Format,
    shape: Vec<usize>,
    datatype: DataType,
    endian: Endian,
    geometry: Geometry,
    scale: Option<(f64, f64)>,
}

impl SlabReader {
    /// Opens a file and parses its header. No voxel data is read.
    ///
    /// For `.hdr` files the voxels come from the `.img` file beside it. For
    /// detached NRRD the voxels come from the named data file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let (parsed, data_path) = locate(path.as_ref())?;
        Self::from_parsed(parsed, &data_path)
    }

    fn from_parsed(parsed: Parsed, data_path: &Path) -> Result<Self> {
        if parsed.gzip_data {
            return unsupported("slab reads need uncompressed data (gzip encoding found)");
        }
        let product = parsed
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d));
        if product.is_none() {
            return invalid("volume size overflows");
        }
        // Analyze voxels start at byte 0 of the .img file.
        let offset = if parsed.format == Format::Analyze {
            0
        } else {
            parsed.data_offset as u64
        };
        Ok(SlabReader {
            file: File::open(data_path)?,
            offset,
            format: parsed.format,
            shape: parsed.shape,
            datatype: parsed.datatype,
            endian: parsed.endian,
            geometry: parsed.geometry,
            scale: parsed.scale,
        })
    }

    /// Size of each axis.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Physical geometry of the whole volume (RAS+ millimetres).
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    /// Stored voxel type.
    pub fn datatype(&self) -> DataType {
        self.datatype
    }

    /// Format the file was detected as.
    pub fn format(&self) -> Format {
        self.format
    }

    /// Reads `count` slices starting at `start` along the last axis.
    ///
    /// The result has the same shape as the volume except that its last axis
    /// is `count`. Its geometry origin is moved to the first slice of the slab,
    /// so physical positions match the full volume.
    pub fn read_slab<T: Pixel>(&mut self, start: usize, count: usize) -> Result<Image<T>> {
        let n = self.shape.len();
        let last = self.shape[n - 1];
        if count == 0 || start.saturating_add(count) > last {
            return invalid(format!(
                "slab {start}..{} is outside 0..{last}",
                start.saturating_add(count)
            ));
        }
        let plane: usize = self.shape[..n - 1].iter().product();
        let plane_bytes = plane * self.datatype.size();
        let byte_offset = self.offset + start as u64 * plane_bytes as u64;
        let mut raw = vec![0u8; count * plane_bytes];
        self.file.seek(SeekFrom::Start(byte_offset))?;
        self.file.read_exact(&mut raw)?;
        let mut values = datatype::decode(self.datatype, self.endian, &raw, count * plane)?;
        if let Some((slope, inter)) = self.scale {
            for v in &mut values {
                *v = *v * slope + inter;
            }
        }
        let mut shape = self.shape[..n - 1].to_vec();
        shape.push(count);
        let data: Vec<T> = values.into_iter().map(T::from_f64).collect();
        let mut img = Image::from_vec(&shape, data)?;
        img.set_geometry(self.slab_geometry(start)?)?;
        Ok(img)
    }

    fn slab_geometry(&self, start: usize) -> Result<Geometry> {
        let n = self.shape.len();
        let g = &self.geometry;
        let dir = g.direction();
        let step = start as f64 * g.spacing()[n - 1];
        let mut origin = g.origin().to_vec();
        for k in 0..n {
            origin[k] += step * dir[k * n + (n - 1)];
        }
        Ok(Geometry::new(g.spacing().to_vec(), origin, dir.to_vec())?)
    }
}

/// Parses the header of an uncompressed file. Returns the parsed header and the
/// file that holds the voxels, which differs from `path` for `.hdr` and
/// detached NRRD. Only a bounded prefix of the header file is read.
pub(crate) fn locate(path: &Path) -> Result<(Parsed, PathBuf)> {
    let mut head_file = File::open(path)?;
    let len = head_file.metadata()?.len();
    let mut head = vec![0u8; len.min(HEADER_PREFIX) as usize];
    head_file.read_exact(&mut head)?;
    if head.len() >= 2 && head[0] == 0x1f && head[1] == 0x8b {
        return unsupported("slab reads need uncompressed input (gzip found)");
    }
    let is_hdr = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("hdr"));
    let dir = path.parent().unwrap_or(Path::new("."));
    if nifti::is_nifti(&head) {
        Ok((nifti::parse(&head)?, path.to_path_buf()))
    } else if nrrd::is_nrrd(&head) {
        let p = nrrd::parse(&head)?;
        let data_path = match &p.data_file {
            Some(name) => dir.join(name),
            None => path.to_path_buf(),
        };
        Ok((p, data_path))
    } else if is_hdr {
        Ok((analyze::parse(&head)?, path.with_extension("img")))
    } else {
        invalid("unrecognised image format")
    }
}

/// Writes an uncompressed NIfTI-1 file one slab at a time.
///
/// The header is written by [`create`](Self::create) from the full shape and
/// geometry. Slabs are then appended in order along the last axis, and
/// [`finish`](Self::finish) checks that the whole volume was written.
///
/// ```no_run
/// # fn main() -> tpt_imaging_io::Result<()> {
/// use tpt_imaging_io::{DataType, NiftiWriter};
/// # let slab: tpt_imaging_core::Image<f32> = tpt_imaging_core::Image::new(&[4, 4, 2], 0.0)?;
/// let geometry = tpt_imaging_core::Geometry::identity(3)?;
/// let mut w = NiftiWriter::create("out.nii", &[4, 4, 4], &geometry, DataType::F32)?;
/// w.write_slab(&slab)?;
/// w.write_slab(&slab)?;
/// w.finish()?;
/// # Ok(()) }
/// ```
#[derive(Debug)]
pub struct NiftiWriter {
    out: BufWriter<File>,
    shape: Vec<usize>,
    datatype: DataType,
    written: usize,
}

impl NiftiWriter {
    /// Creates `path` and writes the header. Only `.nii` is accepted.
    pub fn create(
        path: impl AsRef<Path>,
        shape: &[usize],
        geometry: &Geometry,
        dt: DataType,
    ) -> Result<Self> {
        let path = path.as_ref();
        let is_nii = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("nii"));
        if !is_nii {
            return unsupported("streaming output must end in .nii (gzip is not streamed)");
        }
        if geometry.rank() != shape.len() {
            return invalid("geometry rank does not match the shape");
        }
        let header = nifti::header(shape, geometry, dt, 1)?;
        let mut out = BufWriter::new(File::create(path)?);
        out.write_all(&header)?;
        Ok(NiftiWriter {
            out,
            shape: shape.to_vec(),
            datatype: dt,
            written: 0,
        })
    }

    /// Appends a slab. Its shape must match the volume except along the last axis.
    pub fn write_slab<T: Pixel>(&mut self, slab: &Image<T>) -> Result<()> {
        let n = self.shape.len();
        if slab.rank() != n || slab.shape()[..n - 1] != self.shape[..n - 1] {
            return invalid("slab shape does not match the volume");
        }
        let k = slab.shape()[n - 1];
        if self.written + k > self.shape[n - 1] {
            return invalid("slab extends past the last slice");
        }
        let bytes = datatype::encode(self.datatype, Endian::Little, slab.data());
        self.out.write_all(&bytes)?;
        self.written += k;
        Ok(())
    }

    /// Flushes the file. Fails if fewer slices were written than the shape needs.
    pub fn finish(mut self) -> Result<()> {
        let total = self.shape[self.shape.len() - 1];
        if self.written != total {
            return invalid(format!(
                "volume incomplete: {} of {total} slices written",
                self.written
            ));
        }
        self.out.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{read_image, write_image};
    use std::fs;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("tpt-slab-{tag}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn volume() -> Image<f32> {
        let mut img = Image::from_vec(
            &[6, 5, 9],
            (0..270).map(|v| v as f32 * 0.5 - 20.0).collect(),
        )
        .unwrap();
        img.set_geometry(
            Geometry::new(
                vec![0.8, 1.2, 2.5],
                vec![-10.0, 4.0, 2.0],
                vec![0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            )
            .unwrap(),
        )
        .unwrap();
        img
    }

    /// Reads every slab of `count` slices and checks it against the full read.
    fn check_slabs(path: &Path, count: usize) {
        let full: Image<f32> = read_image(path).unwrap();
        let mut reader = SlabReader::open(path).unwrap();
        assert_eq!(reader.shape(), full.shape());
        let n = full.shape()[2];
        let plane = full.shape()[0] * full.shape()[1];
        let mut joined = Vec::new();
        let mut z = 0;
        while z < n {
            let k = count.min(n - z);
            let slab: Image<f32> = reader.read_slab(z, k).unwrap();
            assert_eq!(slab.shape(), &[full.shape()[0], full.shape()[1], k]);
            let want = full
                .geometry()
                .voxel_to_physical()
                .apply(&[0.0, 0.0, z as f64]);
            let got = slab.geometry().origin();
            for axis in 0..3 {
                assert!((got[axis] - want[axis]).abs() < 1e-9, "z={z} axis {axis}");
            }
            joined.extend_from_slice(slab.data());
            z += k;
        }
        assert_eq!(joined.len(), plane * n);
        assert_eq!(joined, full.data(), "{}", path.display());
    }

    #[test]
    fn slab_reads_match_full_read_for_every_raw_format() {
        let dir = temp_dir("read");
        let img = volume();
        for name in ["v.nii", "v.nrrd", "v.nhdr", "v.hdr"] {
            write_image(dir.join(name), &img, DataType::F32).unwrap();
            check_slabs(&dir.join(name), 2);
            check_slabs(&dir.join(name), 9);
        }
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn gzip_input_is_refused_for_streaming() {
        let dir = temp_dir("gz");
        write_image(dir.join("v.nii.gz"), &volume(), DataType::F32).unwrap();
        assert!(SlabReader::open(dir.join("v.nii.gz")).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn out_of_range_slabs_are_rejected() {
        let dir = temp_dir("range");
        write_image(dir.join("v.nii"), &volume(), DataType::F32).unwrap();
        let mut r = SlabReader::open(dir.join("v.nii")).unwrap();
        assert!(r.read_slab::<f32>(8, 2).is_err());
        assert!(r.read_slab::<f32>(0, 0).is_err());
        assert!(r.read_slab::<f32>(usize::MAX, 2).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn streaming_writer_matches_in_memory_writer() {
        let dir = temp_dir("write");
        let img = volume();
        let path = dir.join("stream.nii");
        let mut w = NiftiWriter::create(&path, img.shape(), img.geometry(), DataType::F32).unwrap();
        let plane = img.shape()[0] * img.shape()[1];
        for z in (0..img.shape()[2]).step_by(4) {
            let k = 4.min(img.shape()[2] - z);
            let data = img.data()[z * plane..(z + k) * plane].to_vec();
            let slab = Image::from_vec(&[img.shape()[0], img.shape()[1], k], data).unwrap();
            w.write_slab(&slab).unwrap();
        }
        w.finish().unwrap();
        let back: Image<f32> = read_image(&path).unwrap();
        assert_eq!(back.data(), img.data());
        // NIfTI stores the affine as f32, so compare with a tolerance.
        for (a, b) in back.geometry().origin().iter().zip(img.geometry().origin()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        for (a, b) in back
            .geometry()
            .spacing()
            .iter()
            .zip(img.geometry().spacing())
        {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn incomplete_or_oversized_streams_fail() {
        let dir = temp_dir("bad");
        let img = volume();
        let g = img.geometry().clone();
        let mut w = NiftiWriter::create(dir.join("a.nii"), &[6, 5, 9], &g, DataType::F32).unwrap();
        let slab = Image::from_vec(&[6, 5, 4], vec![0.0f32; 120]).unwrap();
        w.write_slab(&slab).unwrap();
        assert!(w.finish().is_err());

        let mut w = NiftiWriter::create(dir.join("b.nii"), &[6, 5, 9], &g, DataType::F32).unwrap();
        let big = Image::from_vec(&[6, 5, 10], vec![0.0f32; 300]).unwrap();
        assert!(w.write_slab(&big).is_err());
        assert!(NiftiWriter::create(dir.join("c.nii.gz"), &[6, 5, 9], &g, DataType::F32).is_err());
        fs::remove_dir_all(&dir).ok();
    }
}
