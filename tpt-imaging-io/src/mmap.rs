//! Zero-copy access to uncompressed volumes through a read-only memory map.
//!
//! This is the only module in the crate that contains `unsafe` code. It is
//! compiled only with the `mmap` feature, and the crate lint allows unsafe
//! here alone.
//!
//! The one `unsafe` block is the call to [`memmap2::Mmap::map`]. Its contract
//! is that the mapped file is not truncated or modified while the map is
//! alive. This module upholds that for its own use: the map is read-only, it
//! is never written through, and it is owned by [`MappedVolume`], so it lives
//! no longer than the volume. Nothing in this crate can change the file. If
//! another process truncates the file while a volume is open, reading past
//! the new end raises a signal (SIGBUS on Unix). Callers that share files
//! with other writers should copy them first.

use std::fmt;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use tpt_imaging_core::{Geometry, Image, Pixel};

use crate::datatype::DataType;
use crate::error::{invalid, Result};
use crate::slab::locate;
use crate::{build_image, Format, Parsed};

/// An uncompressed volume whose voxel bytes are read from a memory map.
///
/// [`payload`](Self::payload) returns the stored voxel bytes without copying.
/// [`to_image`](Self::to_image) decodes them into an [`Image`], as
/// [`read_image`](crate::read_image) does.
///
/// ```no_run
/// # fn main() -> tpt_imaging_io::Result<()> {
/// let vol = tpt_imaging_io::MappedVolume::open("big.nii")?;
/// let first_bytes = &vol.payload()[..16];
/// let img = vol.to_image::<f32>()?;
/// # let _ = (first_bytes, img); Ok(()) }
/// ```
pub struct MappedVolume {
    map: Mmap,
    parsed: Parsed,
    start: usize,
    end: usize,
}

impl fmt::Debug for MappedVolume {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MappedVolume")
            .field("format", &self.parsed.format)
            .field("shape", &self.parsed.shape)
            .field("datatype", &self.parsed.datatype)
            .finish_non_exhaustive()
    }
}

impl MappedVolume {
    /// Maps an uncompressed NIfTI, NRRD or Analyze volume.
    ///
    /// Gzip input is refused because mapping it would need a full copy.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let (parsed, data_path) = locate(path.as_ref())?;
        let file = File::open(&data_path)?;
        // SAFETY: the map is read-only and owned by the returned value. This
        // crate never writes to it, and the caller is responsible for not
        // truncating or modifying the file while the volume is open. See the
        // module documentation.
        let map = unsafe { Mmap::map(&file)? };
        let count = parsed
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d));
        let Some(count) = count else {
            return invalid("volume size overflows");
        };
        let bytes = count
            .checked_mul(parsed.datatype.size())
            .ok_or_else(|| crate::Error::Invalid("volume size overflows".into()))?;
        // Analyze voxels start at byte 0 of the .img file.
        let start = if parsed.format == Format::Analyze {
            0
        } else {
            parsed.data_offset
        };
        let end = start.checked_add(bytes);
        match end {
            Some(end) if end <= map.len() && !parsed.gzip_data => Ok(MappedVolume {
                map,
                parsed,
                start,
                end,
            }),
            _ => invalid("file is shorter than its header describes or is compressed"),
        }
    }

    /// Size of each axis.
    pub fn shape(&self) -> &[usize] {
        &self.parsed.shape
    }

    /// Physical geometry (RAS+ millimetres).
    pub fn geometry(&self) -> &Geometry {
        &self.parsed.geometry
    }

    /// Stored voxel type.
    pub fn datatype(&self) -> DataType {
        self.parsed.datatype
    }

    /// Format the file was detected as.
    pub fn format(&self) -> Format {
        self.parsed.format
    }

    /// The stored voxel bytes in file byte order, without a copy.
    pub fn payload(&self) -> &[u8] {
        &self.map[self.start..self.end]
    }

    /// Decodes the voxels into an image of type `T`. Scaling is applied.
    pub fn to_image<T: Pixel>(&self) -> Result<Image<T>> {
        build_image(&self.parsed, self.payload())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{read_image, write_image, DataType};
    use std::fs;

    #[test]
    fn mapped_payload_is_the_file_bytes_and_decodes_like_read_image() {
        let dir = std::env::temp_dir().join(format!("tpt-mmap-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let mut img =
            Image::from_vec(&[4, 3, 2], (0..24).map(|v| v as f32 * 1.5).collect()).unwrap();
        img.set_geometry(
            Geometry::new(
                vec![0.5, 0.5, 3.0],
                vec![1.0, 2.0, 3.0],
                vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            )
            .unwrap(),
        )
        .unwrap();
        for name in ["m.nii", "m.nrrd", "m.nhdr", "m.hdr"] {
            write_image(dir.join(name), &img, DataType::F32).unwrap();
            let vol = MappedVolume::open(dir.join(name)).unwrap();
            assert_eq!(vol.shape(), &[4, 3, 2], "{name}");
            assert_eq!(vol.payload().len(), 24 * 4, "{name}");
            let back = vol.to_image::<f32>().unwrap();
            let want: Image<f32> = read_image(dir.join(name)).unwrap();
            assert_eq!(back.data(), want.data(), "{name}");
            assert_eq!(back.data(), img.data(), "{name}");
        }
        // The NIfTI payload bytes are the little-endian f32 values.
        let vol = MappedVolume::open(dir.join("m.nii")).unwrap();
        assert_eq!(&vol.payload()[4..8], &1.5f32.to_le_bytes());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn gzip_and_truncated_files_are_refused() {
        let dir = std::env::temp_dir().join(format!("tpt-mmap-bad-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let img = Image::from_vec(&[4, 4], vec![1.0f32; 16]).unwrap();
        write_image(dir.join("g.nii.gz"), &img, DataType::F32).unwrap();
        assert!(MappedVolume::open(dir.join("g.nii.gz")).is_err());
        write_image(dir.join("t.nii"), &img, DataType::F32).unwrap();
        let bytes = fs::read(dir.join("t.nii")).unwrap();
        fs::write(dir.join("short.nii"), &bytes[..bytes.len() - 4]).unwrap();
        assert!(MappedVolume::open(dir.join("short.nii")).is_err());
        fs::remove_dir_all(&dir).ok();
    }
}
