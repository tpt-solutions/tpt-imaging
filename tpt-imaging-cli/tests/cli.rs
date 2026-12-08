//! End-to-end tests that run the compiled `tptimg` binary.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tpt_imaging_core::{phantom, Image};
use tpt_imaging_io::{write_image, DataType};

fn tptimg(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tptimg"))
        .args(args)
        .output()
        .expect("tptimg runs")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tptimg-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_phantom(path: &Path) -> Image<f32> {
    let img = phantom::sphere::<f32>(&[16, 16, 16], &[8.0, 8.0, 8.0], 4.0, 100.0).unwrap();
    write_image(path, &img, DataType::F32).unwrap();
    img
}

fn cleanup(dir: &Path) {
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn info_prints_header_fields() {
    let dir = temp_dir("info");
    let input = dir.join("phantom.nii.gz");
    write_phantom(&input);
    let out = tptimg(&["info", input.to_str().unwrap()]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("NIfTI-1 (gzip)"), "{text}");
    assert!(text.contains("[16, 16, 16]"), "{text}");
    assert!(text.contains("orientation: RAS"), "{text}");
    cleanup(&dir);
}

#[test]
fn convert_nifti_to_nrrd_keeps_voxels() {
    let dir = temp_dir("convert");
    let input = dir.join("in.nii");
    let output = dir.join("out.nrrd");
    let original = write_phantom(&input);
    let out = tptimg(&["convert", input.to_str().unwrap(), output.to_str().unwrap()]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let back: Image<f32> = tpt_imaging_io::read_image(&output).unwrap();
    assert_eq!(back.data(), original.data());
    cleanup(&dir);
}

#[test]
#[allow(clippy::naive_bytecount)]
fn threshold_otsu_writes_binary_mask() {
    let dir = temp_dir("threshold");
    let input = dir.join("in.nii");
    let output = dir.join("mask.nii");
    write_phantom(&input);
    let out = tptimg(&[
        "threshold",
        input.to_str().unwrap(),
        output.to_str().unwrap(),
        "--otsu",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mask: Image<u8> = tpt_imaging_io::read_image(&output).unwrap();
    let ones = mask.data().iter().filter(|&&v| v == 1).count();
    // A sphere of radius 4 has about 268 voxels; allow for discretisation.
    assert!((200..340).contains(&ones), "foreground voxels: {ones}");
    cleanup(&dir);
}

#[test]
fn filter_requires_exactly_one_choice_and_exits_with_usage_code() {
    let dir = temp_dir("usage");
    let input = dir.join("in.nii");
    write_phantom(&input);
    let out = tptimg(&[
        "filter",
        input.to_str().unwrap(),
        dir.join("o.nii").to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(2));
    cleanup(&dir);
}

#[test]
fn missing_input_exits_with_runtime_code() {
    let out = tptimg(&["info", "does-not-exist.nii"]);
    assert_eq!(out.status.code(), Some(1));
}

#[test]
fn resample_halving_spacing_doubles_the_shape() {
    let dir = temp_dir("resample");
    let input = dir.join("in.nii");
    let output = dir.join("out.nii");
    write_phantom(&input);
    let out = tptimg(&[
        "resample",
        input.to_str().unwrap(),
        output.to_str().unwrap(),
        "--spacing",
        "0.5,0.5,0.5",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let back: Image<f32> = tpt_imaging_io::read_image(&output).unwrap();
    assert_eq!(back.shape(), &[32, 32, 32]);
    assert_eq!(back.geometry().spacing(), &[0.5, 0.5, 0.5]);
    cleanup(&dir);
}

#[test]
#[allow(clippy::naive_bytecount)]
fn segment_recovers_the_sphere() {
    let dir = temp_dir("segment");
    let input = dir.join("in.nii");
    let output = dir.join("mask.nii");
    let original = write_phantom(&input);
    let out = tptimg(&[
        "segment",
        input.to_str().unwrap(),
        output.to_str().unwrap(),
        "--seed",
        "8,8,8",
        "--lo",
        "50",
        "--hi",
        "200",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mask: Image<u8> = tpt_imaging_io::read_image(&output).unwrap();
    let expected = original.data().iter().filter(|&&v| v >= 50.0).count();
    let got = mask.data().iter().filter(|&&v| v == 1).count();
    assert!(expected > 0);
    assert_eq!(got, expected);
    cleanup(&dir);
}

#[test]
fn mesh_extract_writes_obj_and_rejects_unknown_extension() {
    let dir = temp_dir("mesh");
    let input = dir.join("in.nii");
    let output = dir.join("sphere.obj");
    write_phantom(&input);
    let out = tptimg(&[
        "mesh",
        "extract",
        input.to_str().unwrap(),
        output.to_str().unwrap(),
        "--iso",
        "50",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::fs::read_to_string(&output).unwrap();
    assert!(text.lines().any(|l| l.starts_with("v ")), "no vertices");
    assert!(text.lines().any(|l| l.starts_with("f ")), "no faces");

    let bad = dir.join("sphere.txt");
    let out = tptimg(&[
        "mesh",
        "extract",
        input.to_str().unwrap(),
        bad.to_str().unwrap(),
        "--iso",
        "50",
    ]);
    assert_eq!(out.status.code(), Some(2));
    cleanup(&dir);
}

#[test]
fn segment_seed_with_wrong_rank_exits_with_usage_code() {
    let dir = temp_dir("segment-usage");
    let input = dir.join("in.nii");
    let output = dir.join("mask.nii");
    write_phantom(&input);
    let out = tptimg(&[
        "segment",
        input.to_str().unwrap(),
        output.to_str().unwrap(),
        "--seed",
        "8,8",
        "--lo",
        "50",
        "--hi",
        "200",
    ]);
    assert_eq!(out.status.code(), Some(2));
    cleanup(&dir);
}

#[test]
fn register_aligns_a_shifted_sphere_onto_the_fixed_grid() {
    let dir = temp_dir("register");
    let fixed_path = dir.join("fixed.nii");
    let moving_path = dir.join("moving.nii");
    let output = dir.join("aligned.nii");
    let fixed = phantom::sphere::<f32>(&[24, 24, 24], &[12.0, 12.0, 12.0], 5.0, 100.0).unwrap();
    let moving = phantom::sphere::<f32>(&[24, 24, 24], &[14.0, 11.0, 12.0], 5.0, 100.0).unwrap();
    write_image(&fixed_path, &fixed, DataType::F32).unwrap();
    write_image(&moving_path, &moving, DataType::F32).unwrap();
    let out = tptimg(&[
        "register",
        fixed_path.to_str().unwrap(),
        moving_path.to_str().unwrap(),
        output.to_str().unwrap(),
        "--transform",
        "translation",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let aligned: Image<f32> = tpt_imaging_io::read_image(&output).unwrap();
    // The aligned sphere should overlap the fixed sphere almost exactly.
    let overlap: f32 = aligned
        .data()
        .iter()
        .zip(fixed.data())
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / fixed.len() as f32;
    assert!(overlap < 2.0, "mean abs difference {overlap}");
    cleanup(&dir);
}

/// One explicit little endian data element. Values are padded to even length.
fn dicom_element(tag: u32, vr: [u8; 2], value: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&((tag >> 16) as u16).to_le_bytes());
    v.extend_from_slice(&(tag as u16).to_le_bytes());
    v.extend_from_slice(&vr);
    if &vr == b"OW" {
        v.extend_from_slice(&[0, 0]);
        v.extend_from_slice(&(value.len() as u32).to_le_bytes());
    } else {
        v.extend_from_slice(&(value.len() as u16).to_le_bytes());
    }
    v.extend_from_slice(value);
    v
}

/// Writes a three-slice synthetic CT series (4 rows, 5 columns, 1.5 mm apart).
/// Returns the stored pixel values per slice, in file order.
fn write_dicom_series(dir: &Path) -> Vec<Vec<u16>> {
    let mut expected = Vec::new();
    for k in 0..3u16 {
        let pixels: Vec<u16> = (0..20).map(|i| 1000 * k + i).collect();
        let pixel_bytes: Vec<u8> = pixels.iter().flat_map(|v| v.to_le_bytes()).collect();
        let us = |tag: u32, v: u16| dicom_element(tag, *b"US", &v.to_le_bytes());
        let position = format!("-10\\-20\\{}", 1.5 * f64::from(k));
        let mut body = Vec::new();
        body.extend(dicom_element(0x0008_0060, *b"CS", b"CT"));
        body.extend(dicom_element(0x0020_000E, *b"UI", b"1.2.3.9.9\0"));
        body.extend(dicom_element(0x0020_0032, *b"DS", position.as_bytes()));
        body.extend(dicom_element(0x0020_0037, *b"DS", b"1\\0\\0\\0\\1\\0 "));
        body.extend(dicom_element(0x0028_0030, *b"DS", b"1\\1 "));
        body.extend(us(0x0028_0002, 1));
        body.extend(dicom_element(0x0028_0004, *b"CS", b"MONOCHROME2"));
        body.extend(us(0x0028_0010, 4));
        body.extend(us(0x0028_0011, 5));
        body.extend(us(0x0028_0100, 16));
        body.extend(us(0x0028_0101, 16));
        body.extend(us(0x0028_0102, 15));
        body.extend(us(0x0028_0103, 0));
        body.extend(dicom_element(0x7FE0_0010, *b"OW", &pixel_bytes));

        let uid = b"1.2.840.10008.1.2.1\0";
        let meta = dicom_element(0x0002_0010, *b"UI", uid);
        let mut file = vec![0u8; 128];
        file.extend_from_slice(b"DICM");
        file.extend(meta);
        file.extend(body);
        std::fs::write(dir.join(format!("slice{k}.dcm")), file).unwrap();
        expected.push(pixels);
    }
    expected
}

#[test]
fn convert_dicom_series_directory_to_nifti() {
    let dir = temp_dir("dicom");
    let series = dir.join("series");
    std::fs::create_dir_all(&series).unwrap();
    let expected = write_dicom_series(&series);
    let output = dir.join("series.nii");
    let out = tptimg(&[
        "convert",
        series.to_str().unwrap(),
        output.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let back: Image<f32> = tpt_imaging_io::read_image(&output).unwrap();
    assert_eq!(back.shape(), &[5, 4, 3]);
    let flat: Vec<f32> = expected.iter().flatten().map(|&v| f32::from(v)).collect();
    assert_eq!(back.data(), &flat[..]);
    // The first slice sits at LPS (-10, -20, 0), which is RAS (10, 20, 0).
    assert_eq!(back.geometry().origin(), &[10.0, 20.0, 0.0]);
    cleanup(&dir);
}
