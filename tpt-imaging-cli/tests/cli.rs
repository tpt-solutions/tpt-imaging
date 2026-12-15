//! End-to-end tests that run the compiled `tptimg` binary.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tpt_imaging_core::phantom::{self, HeadOptions};
use tpt_imaging_core::Image;
use tpt_imaging_io::{read_image, write_image, DataType};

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
fn missing_input_exits_with_input_code() {
    let out = tptimg(&["info", "does-not-exist.nii"]);
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("error:"));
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

#[test]
fn malformed_file_exits_with_input_code() {
    let dir = temp_dir("badformat");
    let input = dir.join("garbage.nii");
    std::fs::write(&input, b"this is not a NIfTI header at all").unwrap();
    let out = tptimg(&["info", input.to_str().unwrap()]);
    assert_eq!(
        out.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    cleanup(&dir);
}

#[test]
fn bad_argument_exits_with_usage_code() {
    let dir = temp_dir("badarg");
    let input = dir.join("in.nii");
    write_phantom(&input);
    let out = tptimg(&[
        "segment",
        input.to_str().unwrap(),
        dir.join("o.nii").to_str().unwrap(),
        "--seed",
        "1,1,1",
        "--lo",
        "5",
        "--hi",
        "1",
    ]);
    assert_eq!(out.status.code(), Some(2));
    let unknown = tptimg(&["info", "--no-such-flag"]);
    assert_eq!(unknown.status.code(), Some(2));
    cleanup(&dir);
}

#[test]
fn unwritable_output_exits_with_output_code() {
    let dir = temp_dir("outcode");
    let input = dir.join("in.nii");
    write_phantom(&input);
    let output = dir.join("no-such-dir").join("out.nii");
    let out = tptimg(&["convert", input.to_str().unwrap(), output.to_str().unwrap()]);
    assert_eq!(
        out.status.code(),
        Some(4),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    cleanup(&dir);
}

#[test]
fn quiet_keeps_errors_and_result_output() {
    let out = tptimg(&["-q", "info", "does-not-exist.nii"]);
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("error:"));

    let dir = temp_dir("quiet");
    let input = dir.join("in.nii");
    write_phantom(&input);
    let ok = tptimg(&["--quiet", "info", input.to_str().unwrap()]);
    assert!(ok.status.success());
    assert!(String::from_utf8_lossy(&ok.stdout).contains("shape:"));
    cleanup(&dir);
}

#[test]
fn quiet_and_verbose_conflict_is_a_usage_error() {
    let out = tptimg(&["-q", "-v", "info", "x.nii"]);
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn verbose_reports_on_stderr_and_stdout_stays_empty() {
    let dir = temp_dir("verbose");
    let input = dir.join("in.nii");
    let output = dir.join("out.nrrd");
    write_phantom(&input);
    let out = tptimg(&[
        "-v",
        "convert",
        input.to_str().unwrap(),
        output.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    assert!(out.stdout.is_empty(), "stdout: {:?}", out.stdout);
    assert!(String::from_utf8_lossy(&out.stderr).contains("converting"));
    cleanup(&dir);
}

#[test]
fn default_run_is_silent_on_stderr_when_piped() {
    let dir = temp_dir("silent");
    let input = dir.join("in.nii");
    let output = dir.join("out.nrrd");
    write_phantom(&input);
    let out = tptimg(&["convert", input.to_str().unwrap(), output.to_str().unwrap()]);
    assert!(out.status.success());
    assert_eq!(out.stdout, Vec::<u8>::new());
    assert!(out.stderr.is_empty(), "stderr: {:?}", out.stderr);
    cleanup(&dir);
}

#[test]
fn completions_cover_every_shell() {
    for shell in ["bash", "zsh", "fish", "powershell", "elvish"] {
        let out = tptimg(&["completions", shell]);
        assert!(
            out.status.success(),
            "{shell}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(!text.is_empty(), "{shell}: empty script");
        assert!(
            text.contains("tptimg"),
            "{shell}: script does not name the binary"
        );
    }
}

#[test]
fn completions_reject_an_unknown_shell() {
    let out = tptimg(&["completions", "tcsh"]);
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn man_writes_top_level_and_subcommand_pages() {
    let dir = temp_dir("man");
    let target = dir.join("man1");
    let out = tptimg(&["man", target.to_str().unwrap()]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let top = std::fs::read_to_string(target.join("tptimg.1")).expect("top-level page");
    assert!(top.contains("tptimg"), "{top}");
    assert!(target.join("tptimg-convert.1").exists());
    assert!(target.join("tptimg-mesh-extract.1").exists());
    cleanup(&dir);
}

#[test]
fn help_documents_the_exit_codes() {
    let out = tptimg(&["--help"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("Exit codes:"), "{text}");
    assert!(text.contains("3  input error"), "{text}");
    assert!(text.contains("5  numerical error"), "{text}");
}

#[test]
fn phantom_head_matches_the_core_generator_and_writes_labels() {
    let dir = temp_dir("head");
    let output = dir.join("head.nii");
    let labels = dir.join("labels.nii");
    let out = tptimg(&[
        "phantom",
        "head",
        output.to_str().unwrap(),
        "--shape",
        "96,96,96",
        "--labels",
        labels.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let written: Image<f32> = read_image(&output).unwrap();
    let written_labels: Image<u8> = read_image(&labels).unwrap();
    let expected = phantom::head::<f32>(&[96, 96, 96], &HeadOptions::default()).unwrap();
    assert_eq!(written.shape(), &[96, 96, 96]);
    assert_eq!(written.data(), expected.intensity.data());
    assert_eq!(written_labels.data(), expected.labels.data());
    assert_eq!(written.geometry().spacing(), &[1.0, 1.0, 1.0]);
    cleanup(&dir);
}

#[test]
fn phantom_head_noise_is_reproducible_for_a_seed() {
    let dir = temp_dir("head-seed");
    let first = dir.join("a.nii");
    let second = dir.join("b.nii");
    for path in [&first, &second] {
        let out = tptimg(&[
            "phantom",
            "head",
            path.to_str().unwrap(),
            "--shape",
            "32,32,32",
            "--noise",
            "20",
            "--seed",
            "5",
            "--rician",
            "--partial-volume",
            "2",
        ]);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    assert_eq!(
        std::fs::read(&first).unwrap(),
        std::fs::read(&second).unwrap()
    );
    cleanup(&dir);
}

#[test]
fn phantom_head_rejects_a_two_dimensional_shape_with_usage_code() {
    let dir = temp_dir("head-usage");
    let output = dir.join("head.nii");
    let out = tptimg(&[
        "phantom",
        "head",
        output.to_str().unwrap(),
        "--shape",
        "32,32",
    ]);
    assert_eq!(out.status.code(), Some(2));
    assert!(!output.exists());
    cleanup(&dir);
}

#[test]
fn phantom_pair_deformed_writes_the_moving_image_and_the_truth() {
    let dir = temp_dir("pair");
    let input = dir.join("fixed.nii");
    let moving = dir.join("moving.nii");
    let truth = dir.join("truth");
    write_phantom(&input);
    let out = tptimg(&[
        "phantom",
        "pair",
        input.to_str().unwrap(),
        moving.to_str().unwrap(),
        "--max-displacement",
        "1.5",
        "--smoothness",
        "3",
        "--seed",
        "9",
        "--displacement",
        truth.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let warped: Image<f32> = read_image(&moving).unwrap();
    assert_eq!(warped.shape(), &[16, 16, 16]);
    for axis in ["x", "y", "z"] {
        let field: Image<f32> = read_image(truth.join(format!("{axis}.nii"))).unwrap();
        assert_eq!(field.shape(), &[16, 16, 16]);
        let peak = field.data().iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(peak > 0.1 && peak < 3.0, "{axis} peak {peak}");
    }
    cleanup(&dir);
}

#[test]
fn phantom_pair_rigid_translation_moves_the_content() {
    let dir = temp_dir("pair-rigid");
    let input = dir.join("fixed.nii");
    let moving = dir.join("moving.nii");
    let truth = dir.join("truth");
    let fixed = write_phantom(&input);
    let out = tptimg(&[
        "phantom",
        "pair",
        input.to_str().unwrap(),
        moving.to_str().unwrap(),
        "--kind",
        "rigid",
        "--translation",
        "2,0,0",
        "--displacement",
        truth.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    // moving(x) = fixed(x + truth(x)), so the sphere appears 2 voxels earlier along x.
    let warped: Image<f32> = read_image(&moving).unwrap();
    // Data is stored x-fastest, so the voxel (x, y, z) of a 16-cube is at x + 16 y + 256 z.
    let at = |img: &Image<f32>, x: usize, y: usize, z: usize| img.data()[x + 16 * y + 256 * z];
    for (x, y, z) in [(4, 8, 8), (5, 7, 9), (3, 8, 6)] {
        assert_eq!(at(&warped, x, y, z), at(&fixed, x + 2, y, z));
    }
    let field: Image<f32> = read_image(truth.join("x.nii")).unwrap();
    assert!(field.data().iter().all(|&v| (v - 2.0).abs() < 1e-6));
    cleanup(&dir);
}

#[test]
fn phantom_pair_rejects_options_from_the_other_kind() {
    let dir = temp_dir("pair-usage");
    let input = dir.join("fixed.nii");
    let moving = dir.join("moving.nii");
    write_phantom(&input);
    let out = tptimg(&[
        "phantom",
        "pair",
        input.to_str().unwrap(),
        moving.to_str().unwrap(),
        "--translation",
        "1,0,0",
    ]);
    assert_eq!(out.status.code(), Some(2));
    assert!(!moving.exists());
    cleanup(&dir);
}

#[test]
fn doctor_reports_a_clean_image_and_strict_passes() {
    let dir = temp_dir("doctor-clean");
    let path = dir.join("sphere.nii");
    write_phantom(&path);
    let out = tptimg(&["doctor", path.to_str().unwrap()]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("result:      no problems found"), "{text}");
    let strict = tptimg(&["doctor", "--strict", path.to_str().unwrap()]);
    assert!(strict.status.success());
    cleanup(&dir);
}

#[test]
fn doctor_flags_a_constant_volume_and_strict_exits_3() {
    let dir = temp_dir("doctor-constant");
    let path = dir.join("flat.nii");
    let img = Image::<f32>::new(&[8, 8, 8], 5.0).unwrap();
    write_image(&path, &img, DataType::F32).unwrap();
    let report = tptimg(&["doctor", path.to_str().unwrap()]);
    assert!(report.status.success(), "report-only mode must not fail");
    let text = String::from_utf8_lossy(&report.stdout);
    assert!(text.contains("problem:     constant volume"), "{text}");
    let strict = tptimg(&["doctor", "--strict", path.to_str().unwrap()]);
    assert_eq!(strict.status.code(), Some(3));
    cleanup(&dir);
}

#[test]
fn doctor_flags_an_empty_volume() {
    let dir = temp_dir("doctor-empty");
    let path = dir.join("zero.nii");
    let img = Image::<f32>::new(&[8, 8, 8], 0.0).unwrap();
    write_image(&path, &img, DataType::F32).unwrap();
    let out = tptimg(&["doctor", path.to_str().unwrap()]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("volume is empty"), "{text}");
    cleanup(&dir);
}

#[test]
fn mesh_report_gives_genus_zero_for_a_closed_tetrahedron() {
    let dir = temp_dir("report-tet");
    let path = dir.join("tet.obj");
    std::fs::write(
        &path,
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n",
    )
    .unwrap();
    let out = tptimg(&["mesh", "report", path.to_str().unwrap()]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("closed:        yes"), "{text}");
    assert!(text.contains("manifold:      yes"), "{text}");
    assert!(text.contains("euler:         2"), "{text}");
    assert!(text.contains("genus:         0"), "{text}");
    cleanup(&dir);
}

#[test]
fn mesh_report_does_not_give_a_genus_for_an_open_mesh() {
    let dir = temp_dir("report-open");
    let path = dir.join("tri.obj");
    std::fs::write(&path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
    let out = tptimg(&["mesh", "report", path.to_str().unwrap()]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("closed:        no"), "{text}");
    assert!(text.contains("genus:         n/a"), "{text}");
    cleanup(&dir);
}

#[test]
fn mesh_report_rejects_an_unknown_extension() {
    let dir = temp_dir("report-ext");
    let path = dir.join("mesh.txt");
    std::fs::write(&path, "v 0 0 0\n").unwrap();
    let out = tptimg(&["mesh", "report", path.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(2));
    cleanup(&dir);
}

#[test]
fn recon_writes_surfaces_and_a_report_for_a_head_phantom() {
    let dir = temp_dir("recon");
    let head = dir.join("head.nii");
    let out = dir.join("out");
    let made = tptimg(&[
        "phantom",
        "head",
        head.to_str().unwrap(),
        "--shape",
        "40,40,40",
    ]);
    assert!(made.status.success());
    let run = tptimg(&[
        "recon",
        "--no-bias",
        head.to_str().unwrap(),
        out.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let report = std::fs::read_to_string(out.join("recon_report.txt")).unwrap();
    assert!(report.contains("white_closed: true"), "{report}");
    assert!(report.contains("white_genus: 0"), "{report}");
    assert!(report.contains("pial_genus: 0"), "{report}");
    assert!(report.contains("thickness_mean_mm:"), "{report}");
    assert!(out.join("white.obj").exists() && out.join("pial.obj").exists());
    cleanup(&dir);
}

#[test]
fn recon_rejects_a_2d_input() {
    let dir = temp_dir("recon-2d");
    let path = dir.join("slice.nii");
    let img = Image::<f32>::new(&[8, 8], 1.0).unwrap();
    write_image(&path, &img, DataType::F32).unwrap();
    let out = tptimg(&[
        "recon",
        path.to_str().unwrap(),
        dir.join("o").to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(2));
    cleanup(&dir);
}

#[test]
fn register_accepts_sampling_and_rejects_bad_values() {
    let dir = temp_dir("register-sampling");
    let fixed = dir.join("fixed.nii");
    let moving = dir.join("moving.nii");
    let img = phantom::sphere::<f32>(&[24, 24, 24], &[12.0, 12.0, 12.0], 5.0, 100.0).unwrap();
    write_image(&fixed, &img, DataType::F32).unwrap();
    write_image(&moving, &img, DataType::F32).unwrap();
    let out = dir.join("out.nii");
    let ok = tptimg(&[
        "register",
        "--transform",
        "translation",
        "--sampling",
        "random:0.25:7",
        fixed.to_str().unwrap(),
        moving.to_str().unwrap(),
        out.to_str().unwrap(),
    ]);
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let bad = tptimg(&[
        "register",
        "--sampling",
        "regular:0",
        fixed.to_str().unwrap(),
        moving.to_str().unwrap(),
        out.to_str().unwrap(),
    ]);
    assert_eq!(bad.status.code(), Some(2));
    cleanup(&dir);
}
