//! NIfTI displacement fields (intent `NIFTI_INTENT_DISPVECT`, code 1006).
//!
//! A [`tpt_imaging_core::DisplacementField`] is stored as a NIfTI-1 file with
//! dimensions `(x, y, z, 1, 3)`. The three components sit in the fifth
//! dimension, which is the slowest-varying index in the file, so the payload is
//! all x-components, then all y-components, then all z-components, each in
//! first-axis-fastest order.
//!
//! # Units and axes
//!
//! - **In memory**, the field stores displacements in voxel units of its own
//!   grid: component `k` is the shift along voxel axis `k`.
//! - **In the file**, the vectors are in millimetres in the RAS+ physical frame
//!   given by the geometry. The conversion is `mm = M * u`, where
//!   `M = direction * diag(spacing)` is the linear part of
//!   [`Geometry::voxel_to_physical`], which is the same matrix written to the
//!   sform. Reading applies `M^-1`. Translation (origin) does not affect
//!   displacements and is only stored in the header.
//!
//! # Geometry defaults
//!
//! Writing always sets `sform_code = 1` (scanner) and writes the sform from the
//! geometry, as [`write_image`](crate::write_image) does. Reading follows the
//! crate's usual precedence: sform, then qform, then `pixdim`. If neither sform
//! nor qform is present, the spacing comes from `pixdim`, the origin is zero,
//! and the direction is the identity.
//!
//! The NIfTI-1 specification defines displacement vectors in millimetres. This
//! crate has been checked only against its own files; see the crate README.

use byteorder::{BigEndian, ByteOrder, LittleEndian};
use tpt_imaging_core::{DisplacementField, Geometry};

use crate::datatype::{self, DataType, Endian};
use crate::error::{invalid, unsupported, Error, Result};
use crate::nifti;
use crate::{gzip, load_header, Format, Parsed};

/// `NIFTI_INTENT_DISPVECT`: displacement vector.
const INTENT_DISPVECT: i32 = 1006;

/// Byte offset of `intent_code` (int16) in a NIfTI-1 header.
const V1_INTENT_OFFSET: usize = 68;
/// Byte offset of `intent_code` (int32) in a NIfTI-2 header.
const V2_INTENT_OFFSET: usize = 504;

/// Writes a displacement field as a NIfTI-1 file with intent `DISPVECT`.
///
/// `geometry` must be rank 3 and describes the field's grid. Its spacing and
/// direction convert the field from voxel units to millimetres (see the module
/// documentation). The file name selects the compression: `.nii` writes plain
/// NIfTI, `.nii.gz` writes gzip. Other names are rejected.
///
/// ```no_run
/// # fn main() -> tpt_imaging_io::Result<()> {
/// use tpt_imaging_core::{DisplacementField, Geometry};
/// let field = DisplacementField::zeros(&[8, 8, 8]).unwrap();
/// let geometry = Geometry::new(vec![1.0, 1.0, 2.5], vec![0.0; 3], vec![
///     1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
/// ]).unwrap();
/// tpt_imaging_io::write_displacement("warp.nii.gz", &field, &geometry)?;
/// # Ok(()) }
/// ```
#[allow(clippy::case_sensitive_file_extension_comparisons)]
pub fn write_displacement(
    path: impl AsRef<std::path::Path>,
    field: &DisplacementField,
    geometry: &Geometry,
) -> Result<()> {
    let path = path.as_ref();
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let compressed = if name.ends_with(".nii.gz") {
        true
    } else if name.ends_with(".nii") {
        false
    } else {
        return unsupported(format!(
            "displacement output must end in .nii or .nii.gz, got '{name}'"
        ));
    };
    if field.rank() != 3 {
        return Err(Error::Core(tpt_imaging_core::Error::RankMismatch {
            expected: 3,
            actual: field.rank(),
        }));
    }
    if geometry.rank() != 3 {
        return Err(Error::Core(tpt_imaging_core::Error::RankMismatch {
            expected: 3,
            actual: geometry.rank(),
        }));
    }

    // Voxel units to millimetres: mm[r] = sum_c M[r][c] * u[c], per voxel.
    let n = field.len();
    let m = geometry.voxel_to_physical();
    let lin = m.matrix();
    let voxel: Vec<Vec<f64>> = (0..3)
        .map(|k| field.component(k))
        .collect::<tpt_imaging_core::Result<_>>()?;
    let mut mm = vec![0.0; 3 * n];
    for i in 0..n {
        for r in 0..3 {
            mm[r * n + i] = (0..3).map(|c| lin[r * 3 + c] * voxel[c][i]).sum();
        }
    }

    let shape = [field.shape()[0], field.shape()[1], field.shape()[2], 1, 3];
    let mut bytes = nifti::header(&shape, &embed(geometry)?, DataType::F32, 1)?;
    bytes[V1_INTENT_OFFSET..V1_INTENT_OFFSET + 2]
        .copy_from_slice(&(INTENT_DISPVECT as i16).to_le_bytes());
    bytes.extend(datatype::encode(DataType::F32, Endian::Little, &mm));

    std::fs::write(path, if compressed { gzip(&bytes)? } else { bytes })?;
    Ok(())
}

/// Reads a NIfTI displacement file written with intent `DISPVECT`.
///
/// Returns the field in voxel units and the rank-3 geometry of its grid. Files
/// are checked before any voxel data is decoded:
///
/// - the intent code must be 1006, otherwise [`Error::NotDisplacement`];
/// - the fifth dimension must be 3, otherwise [`Error::ComponentCount`];
/// - the file must be 5-dimensional with a fourth dimension of 1.
///
/// Gzip input (`.nii.gz`) is detected from its magic bytes. Voxel values of any
/// NIfTI numeric type are converted to `f64`, and the NIfTI scale slope and
/// intercept are applied.
///
/// ```no_run
/// # fn main() -> tpt_imaging_io::Result<()> {
/// let (field, geometry) = tpt_imaging_io::read_displacement("warp.nii.gz")?;
/// println!("{:?} {:?}", field.shape(), geometry.spacing());
/// # Ok(()) }
/// ```
pub fn read_displacement(
    path: impl AsRef<std::path::Path>,
) -> Result<(DisplacementField, Geometry)> {
    let (parsed, _, bytes) = load_header(path.as_ref())?;
    let intent = intent_code(&bytes, &parsed)?;
    if intent != INTENT_DISPVECT {
        return Err(Error::NotDisplacement { intent });
    }

    let shape = &parsed.shape;
    if shape.len() != 5 {
        return invalid(format!(
            "displacement field needs 5 dimensions (x, y, z, 1, 3), found {}",
            shape.len()
        ));
    }
    if shape[4] != 3 {
        return Err(Error::ComponentCount { found: shape[4] });
    }
    if shape[3] != 1 {
        return invalid(format!(
            "displacement field needs a fourth dimension of 1, found {}",
            shape[3]
        ));
    }
    let grid = &shape[..3];
    let n = grid
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .and_then(|v| v.checked_mul(3).map(|c| (v, c)));
    let Some((voxels, count)) = n else {
        return invalid("displacement field is too large to address");
    };

    let payload = bytes.get(parsed.data_offset..).unwrap_or_default();
    let mut mm = datatype::decode(parsed.datatype, parsed.endian, payload, count)?;
    if let Some((slope, inter)) = parsed.scale {
        for v in &mut mm {
            *v = *v * slope + inter;
        }
    }

    // Millimetres to voxel units: u = M^-1 * mm, per voxel.
    let geometry = contract(&parsed.geometry)?;
    let inverse = geometry.physical_to_voxel()?;
    let a = inverse.matrix();
    let mut u = vec![0.0; count];
    for i in 0..voxels {
        for j in 0..3 {
            u[j * voxels + i] = (0..3).map(|k| a[j * 3 + k] * mm[k * voxels + i]).sum();
        }
    }
    let components: Vec<Vec<f64>> = u.chunks(voxels).map(<[f64]>::to_vec).collect();
    let field = DisplacementField::from_components(grid, &components)?;
    Ok((field, geometry))
}

/// Reads the intent code from the raw header, in the file's byte order.
fn intent_code(bytes: &[u8], parsed: &Parsed) -> Result<i32> {
    match parsed.format {
        Format::Nifti1 => {
            let s = &bytes[V1_INTENT_OFFSET..V1_INTENT_OFFSET + 2];
            Ok(i32::from(match parsed.endian {
                Endian::Little => LittleEndian::read_i16(s),
                Endian::Big => BigEndian::read_i16(s),
            }))
        }
        Format::Nifti2 => {
            let s = &bytes[V2_INTENT_OFFSET..V2_INTENT_OFFSET + 4];
            Ok(match parsed.endian {
                Endian::Little => LittleEndian::read_i32(s),
                Endian::Big => BigEndian::read_i32(s),
            })
        }
        _ => invalid("displacement fields must be NIfTI files"),
    }
}

/// Builds the 5-D geometry that describes a 3-D grid plus the trivial
/// fourth and fifth dimensions of a displacement file.
fn embed(g: &Geometry) -> Result<Geometry> {
    let mut direction = vec![0.0; 25];
    for i in 0..5 {
        direction[i * 5 + i] = 1.0;
    }
    for r in 0..3 {
        for c in 0..3 {
            direction[r * 5 + c] = g.direction()[r * 3 + c];
        }
    }
    let mut spacing = g.spacing().to_vec();
    spacing.extend([1.0, 1.0]);
    let mut origin = g.origin().to_vec();
    origin.extend([0.0, 0.0]);
    Ok(Geometry::new(spacing, origin, direction)?)
}

/// Extracts the rank-3 spatial geometry from a parsed 5-D header.
fn contract(g: &Geometry) -> Result<Geometry> {
    let mut direction = vec![0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            direction[r * 3 + c] = g.direction()[r * 5 + c];
        }
    }
    Ok(Geometry::new(
        g.spacing()[..3].to_vec(),
        g.origin()[..3].to_vec(),
        direction,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{read_image, write_image};
    use byteorder::{ByteOrder, LittleEndian};
    use std::fs;
    use std::path::PathBuf;
    use tpt_imaging_core::Image;

    /// Largest accepted absolute error after a round trip, in voxel units.
    /// Millimetre values are stored as f32, which carries a relative rounding
    /// error of at most 2^-24 per value. The test fields have components with
    /// magnitude below 2 voxels, so a bound of 1e-5 leaves a wide margin above
    /// that rounding error.
    const TOL: f64 = 1e-5;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tpt-disp-{tag}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A smooth field with a small deterministic hash-noise term.
    fn smooth_field(shape: [usize; 3]) -> DisplacementField {
        let [nx, ny, nz] = shape;
        let n = nx * ny * nz;
        let mut comps = vec![vec![0.0; n]; 3];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let (fx, fy, fz) = (x as f64, y as f64, z as f64);
                    let h = (x as u64).wrapping_mul(73_856_093)
                        ^ (y as u64).wrapping_mul(19_349_663)
                        ^ (z as u64).wrapping_mul(83_492_791);
                    let noise = ((h % 2001) as f64 - 1000.0) / 1000.0 * 0.05;
                    let lin = x + nx * (y + ny * z);
                    comps[0][lin] = 0.8 * (0.7 * fx + 0.3 * fy).sin()
                        + 0.4 * (1.1 * fz - 0.5 * fx).cos()
                        + noise;
                    comps[1][lin] = 0.6 * (0.9 * fy + 0.2 * fz).cos() - 0.3 * (0.4 * fx).sin();
                    comps[2][lin] = 0.5 * (0.6 * fx - 0.8 * fy + 1.3 * fz).sin();
                }
            }
        }
        DisplacementField::from_components(&shape, &comps).unwrap()
    }

    /// Spacing (0.8, 1.2, 2.5), a 90-degree rotation about z, and an origin.
    fn rotated_geometry() -> Geometry {
        Geometry::new(
            vec![0.8, 1.2, 2.5],
            vec![-30.0, 12.0, 5.0],
            vec![0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        )
        .unwrap()
    }

    fn constant_field(shape: [usize; 3], v: [f64; 3]) -> DisplacementField {
        let n: usize = shape.iter().product();
        let comps: Vec<Vec<f64>> = v.iter().map(|&c| vec![c; n]).collect();
        DisplacementField::from_components(&shape, &comps).unwrap()
    }

    /// Writes a NIfTI file with the given shape and intent and zero payload.
    fn raw_file(path: &std::path::Path, shape: &[usize], intent: i16) {
        let g = Geometry::identity(shape.len()).unwrap();
        let mut bytes = nifti::header(shape, &g, DataType::F32, 1).unwrap();
        bytes[68..70].copy_from_slice(&intent.to_le_bytes());
        let count: usize = shape.iter().product();
        bytes.extend(vec![0u8; count * 4]);
        fs::write(path, bytes).unwrap();
    }

    fn assert_geometry_close(a: &Geometry, b: &Geometry, tol: f64) {
        assert_eq!(a.rank(), b.rank());
        for (x, y) in a.spacing().iter().zip(b.spacing()) {
            assert!((x - y).abs() < tol, "spacing {x} vs {y}");
        }
        for (x, y) in a.origin().iter().zip(b.origin()) {
            assert!((x - y).abs() < tol, "origin {x} vs {y}");
        }
        for (x, y) in a.direction().iter().zip(b.direction()) {
            assert!((x - y).abs() < tol, "direction {x} vs {y}");
        }
    }

    #[test]
    fn round_trip_3d_field_within_float32_tolerance() {
        let dir = temp_dir("rt");
        let field = smooth_field([6, 5, 4]);
        let geometry = rotated_geometry();
        let path = dir.join("warp.nii");
        write_displacement(&path, &field, &geometry).unwrap();
        let (back, back_geometry) = read_displacement(&path).unwrap();

        assert_eq!(back.shape(), field.shape());
        let mut worst = 0.0f64;
        for k in 0..3 {
            let a = field.component(k).unwrap();
            let b = back.component(k).unwrap();
            for (x, y) in a.iter().zip(&b) {
                worst = worst.max((x - y).abs());
            }
        }
        assert!(worst <= TOL, "max error {worst} exceeds {TOL}");
        assert_geometry_close(&geometry, &back_geometry, 1e-5);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn components_are_stored_in_millimetres_with_spacing_and_direction() {
        let dir = temp_dir("mm");
        let path = dir.join("mm.nii");
        let field = constant_field([2, 2, 2], [1.0, 0.5, -1.0]);

        // Identity direction: mm = spacing * u.
        let identity = Geometry::new(
            vec![2.0, 3.0, 4.0],
            vec![0.0; 3],
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        write_displacement(&path, &field, &identity).unwrap();
        let raw = fs::read(&path).unwrap();
        let n = 8;
        let expect = [2.0, 1.5, -4.0];
        for (k, want) in expect.iter().enumerate() {
            for i in 0..n {
                let at = 352 + 4 * (k * n + i);
                let got = f64::from(LittleEndian::read_f32(&raw[at..at + 4]));
                assert_eq!(got, *want, "component {k} voxel {i}");
            }
        }

        // Rotated direction: mm = D * diag(spacing) * u.
        write_displacement(&path, &field, &rotated_geometry()).unwrap();
        let raw = fs::read(&path).unwrap();
        let want = [-0.6, 0.8, -2.5];
        for (k, w) in want.iter().enumerate() {
            let at = 352 + 4 * (k * n);
            let got = f64::from(LittleEndian::read_f32(&raw[at..at + 4]));
            assert!(
                (got - w).abs() < 1e-6,
                "rotated component {k}: {got} vs {w}"
            );
        }

        // Reading inverts the conversion.
        let (back, _) = read_displacement(&path).unwrap();
        assert_eq!(back.vector(&[1, 0, 1]).unwrap().len(), 3);
        for (x, y) in back
            .vector(&[1, 1, 1])
            .unwrap()
            .iter()
            .zip([1.0, 0.5, -1.0])
        {
            assert!((x - y).abs() < 1e-6);
        }
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn file_uses_dispvect_intent_and_five_dimensions() {
        let dir = temp_dir("hdr");
        let path = dir.join("hdr.nii");
        write_displacement(&path, &smooth_field([3, 2, 2]), &rotated_geometry()).unwrap();
        let info = crate::inspect(&path).unwrap();
        assert_eq!(info.shape, vec![3, 2, 2, 1, 3]);
        assert_eq!(info.datatype, DataType::F32);
        let raw = fs::read(&path).unwrap();
        assert_eq!(LittleEndian::read_i16(&raw[68..70]), 1006);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn wrong_intent_is_rejected() {
        let dir = temp_dir("intent");
        let path = dir.join("img.nii");
        let mut img = Image::from_vec(&[3, 2, 2], vec![0.0f32; 12]).unwrap();
        img.set_geometry(Geometry::identity(3).unwrap()).unwrap();
        write_image(&path, &img, DataType::F32).unwrap();
        match read_displacement(&path) {
            Err(Error::NotDisplacement { intent }) => assert_eq!(intent, 0),
            other => panic!("expected NotDisplacement, got {other:?}"),
        }

        let good = dir.join("good.nii");
        write_displacement(&good, &smooth_field([3, 2, 2]), &rotated_geometry()).unwrap();
        let mut raw = fs::read(&good).unwrap();
        LittleEndian::write_i16(&mut raw[68..70], 1007);
        fs::write(dir.join("other.nii"), &raw).unwrap();
        assert!(matches!(
            read_displacement(dir.join("other.nii")),
            Err(Error::NotDisplacement { intent: 1007 })
        ));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn wrong_component_count_is_rejected() {
        let dir = temp_dir("comps");
        let path = dir.join("two.nii");
        raw_file(&path, &[3, 3, 2, 1, 2], 1006);
        assert!(matches!(
            read_displacement(&path),
            Err(Error::ComponentCount { found: 2 })
        ));

        let short = dir.join("short.nii");
        raw_file(&short, &[3, 3, 2], 1006);
        assert!(read_displacement(&short).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn gzipped_file_round_trips() {
        let dir = temp_dir("gz");
        let path = dir.join("warp.nii.gz");
        let field = smooth_field([4, 3, 3]);
        let geometry = rotated_geometry();
        write_displacement(&path, &field, &geometry).unwrap();
        let raw = fs::read(&path).unwrap();
        assert_eq!(&raw[..2], &[0x1f, 0x8b], "output is gzip");
        assert!(crate::inspect(&path).unwrap().gzip);
        let (back, back_geometry) = read_displacement(&path).unwrap();
        for k in 0..3 {
            for (x, y) in field
                .component(k)
                .unwrap()
                .iter()
                .zip(back.component(k).unwrap())
            {
                assert!((x - y).abs() <= TOL);
            }
        }
        assert_geometry_close(&geometry, &back_geometry, 1e-5);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn missing_sform_and_qform_fall_back_to_pixdim_identity() {
        let dir = temp_dir("default");
        let path = dir.join("nosform.nii");
        let geometry = Geometry::new(
            vec![2.0, 3.0, 4.0],
            vec![10.0, 20.0, 30.0],
            vec![0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        write_displacement(&path, &smooth_field([3, 3, 3]), &geometry).unwrap();
        let mut raw = fs::read(&path).unwrap();
        LittleEndian::write_i16(&mut raw[254..256], 0); // sform_code
        LittleEndian::write_i16(&mut raw[252..254], 0); // qform_code
        fs::write(&path, &raw).unwrap();
        let (_, g) = read_displacement(&path).unwrap();
        assert_eq!(g.spacing(), &[2.0, 3.0, 4.0]);
        assert_eq!(g.origin(), &[0.0, 0.0, 0.0]);
        assert_eq!(
            g.direction(),
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn truncated_files_error_without_panicking() {
        let dir = temp_dir("trunc");
        let good = dir.join("good.nii");
        write_displacement(&good, &smooth_field([3, 2, 2]), &rotated_geometry()).unwrap();
        let full = fs::read(&good).unwrap();
        let gz = dir.join("good.nii.gz");
        write_displacement(&gz, &smooth_field([3, 2, 2]), &rotated_geometry()).unwrap();
        let full_gz = fs::read(&gz).unwrap();

        for (name, bytes) in [("cut.nii", &full), ("cut.nii.gz", &full_gz)] {
            let path = dir.join(name);
            for len in 0..bytes.len() {
                fs::write(&path, &bytes[..len]).unwrap();
                assert!(
                    read_displacement(&path).is_err(),
                    "{name} truncated to {len} of {} bytes was accepted",
                    bytes.len()
                );
            }
        }
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn non_spatial_inputs_are_rejected_on_write() {
        let dir = temp_dir("rank");
        let field2 = DisplacementField::zeros(&[3, 3]).unwrap();
        let g3 = Geometry::identity(3).unwrap();
        assert!(write_displacement(dir.join("a.nii"), &field2, &g3).is_err());
        let field3 = DisplacementField::zeros(&[3, 3, 3]).unwrap();
        let g2 = Geometry::identity(2).unwrap();
        assert!(write_displacement(dir.join("b.nii"), &field3, &g2).is_err());
        assert!(write_displacement(dir.join("c.nrrd"), &field3, &g3).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn displacement_file_is_a_valid_plain_nifti_image() {
        // A displacement file is still a valid NIfTI image. Plain readers see
        // the five-dimensional shape and the float data.
        let dir = temp_dir("plain");
        let path = dir.join("plain.nii");
        write_displacement(&path, &smooth_field([3, 2, 2]), &rotated_geometry()).unwrap();
        let img: Image<f32> = read_image(&path).unwrap();
        assert_eq!(img.shape(), &[3, 2, 2, 1, 3]);
        fs::remove_dir_all(&dir).ok();
    }
}
