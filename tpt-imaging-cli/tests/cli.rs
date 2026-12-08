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
