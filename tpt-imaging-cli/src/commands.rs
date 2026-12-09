//! The command implementations. Each returns a `Failure` that carries its exit class.

use std::fmt::Display;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use tpt_imaging_core::{orientation_code, resample, BorderPolicy, Geometry, Image, Interpolator};
use tpt_imaging_io::{
    inspect, is_dicom_file, read_dicom_file, read_dicom_series, read_image, write_image, DataType,
    DicomOptions,
};
use tpt_imaging_mesh as mesh;
use tpt_imaging_process as process;

use crate::cli::{Command, Dt, Interp, MeshCommand, MetricArg, Xform};
use crate::error::{on_compute, on_read, on_write, Failure};
use crate::output::{Progress, Ui};

/// Runs the selected command.
pub fn run(command: Command, ui: Ui) -> Result<(), Failure> {
    match command {
        Command::Info { input } => info(&input),
        Command::Convert {
            input,
            output,
            datatype,
        } => convert_cmd(&input, &output, datatype, ui),
        Command::Filter {
            input,
            output,
            gaussian,
            mean,
            median,
            datatype,
        } => filter_cmd(&input, &output, gaussian, mean, median, datatype, ui),
        Command::Threshold {
            input,
            output,
            otsu,
            lo,
            hi,
        } => threshold_cmd(&input, &output, otsu, lo, hi, ui),
        Command::Resample {
            input,
            output,
            spacing,
            interp,
            datatype,
        } => resample_cmd(&input, &output, &spacing, interp, datatype, ui),
        Command::Segment {
            input,
            output,
            seed,
            lo,
            hi,
        } => segment_cmd(&input, &output, &seed, lo, hi, ui),
        Command::Register {
            fixed,
            moving,
            output,
            transform,
            metric,
        } => register_cmd(&fixed, &moving, &output, transform, metric, ui),
        Command::Mesh { command } => match command {
            MeshCommand::Extract { input, output, iso } => extract_mesh(&input, &output, iso, ui),
        },
        Command::Completions { shell } => crate::generated::completions(shell),
        Command::Man { dir } => crate::generated::man_pages(&dir),
    }
}

/// Prints DICOM reader warnings, clearing any progress bar first.
fn emit_warnings(ui: Ui, progress: &mut Progress, warnings: &[impl Display]) {
    if !warnings.is_empty() {
        progress.clear();
    }
    for w in warnings {
        ui.warn(w);
    }
}

fn info(input: &Path) -> Result<(), Failure> {
    let info = inspect(input).map_err(on_read)?;
    println!("file:        {}", input.display());
    println!(
        "format:      {}{}",
        info.format,
        if info.gzip { " (gzip)" } else { "" }
    );
    println!("shape:       {:?}", info.shape);
    println!("datatype:    {:?}", info.datatype);
    println!("spacing:     {:?}", info.geometry.spacing());
    println!("origin:      {:?}", info.geometry.origin());
    let orientation = orientation_code(&info.geometry).unwrap_or_else(|_| "n/a".into());
    println!("orientation: {orientation}");
    if !info.description.is_empty() {
        println!("description: {}", info.description);
    }
    Ok(())
}

/// `tptimg convert`: re-encodes an image; the output extension selects the format.
fn convert_cmd(input: &Path, output: &Path, datatype: Option<Dt>, ui: Ui) -> Result<(), Failure> {
    let mut progress = ui.progress(2);
    progress.phase("reading input");
    // DICOM input is read as physical values, so it defaults to f32 on disk.
    let (img, stored) = if input.is_dir() {
        let series =
            read_dicom_series::<f64>(input, None, &DicomOptions::default()).map_err(on_read)?;
        emit_warnings(ui, &mut progress, &series.warnings);
        (series.image, DataType::F32)
    } else if is_dicom_file(input) {
        let series = read_dicom_file::<f64>(input, &DicomOptions::default()).map_err(on_read)?;
        emit_warnings(ui, &mut progress, &series.warnings);
        (series.image, DataType::F32)
    } else {
        (
            read_image::<f64>(input).map_err(on_read)?,
            inspect(input).map_err(on_read)?.datatype,
        )
    };
    let dt = match datatype {
        Some(d) => d.into(),
        None => stored,
    };
    ui.info(format!(
        "converting {} -> {} as {dt:?}",
        input.display(),
        output.display()
    ));
    progress.phase("writing output");
    write_image(output, &img, dt).map_err(on_write)?;
    Ok(())
}

/// `tptimg filter`: one Gaussian, mean or median filter.
fn filter_cmd(
    input: &Path,
    output: &Path,
    gaussian: Option<f64>,
    mean: Option<usize>,
    median: Option<usize>,
    datatype: Option<Dt>,
    ui: Ui,
) -> Result<(), Failure> {
    let chosen = [gaussian.is_some(), mean.is_some(), median.is_some()]
        .iter()
        .filter(|&&b| b)
        .count();
    if chosen != 1 {
        return Err(Failure::Usage(
            "choose exactly one of --gaussian, --mean, --median".into(),
        ));
    }
    if gaussian.is_some_and(|s| s <= 0.0) {
        return Err(Failure::Usage("--gaussian must be positive".into()));
    }
    let mut progress = ui.progress(3);
    progress.phase("reading input");
    let img = read_image::<f64>(input).map_err(on_read)?;
    progress.phase("filtering");
    let out: Image<f64> = if let Some(sigma) = gaussian {
        process::gaussian_smooth(&img, &vec![sigma; img.rank()], BorderPolicy::Clamp)
            .map_err(on_compute)?
    } else if let Some(r) = mean {
        process::mean_filter(&img, r, BorderPolicy::Clamp).map_err(on_compute)?
    } else {
        process::median_filter(&img, median.unwrap_or(1), BorderPolicy::Clamp)
            .map_err(on_compute)?
    };
    progress.phase("writing output");
    write_image(output, &out, datatype.map_or(DataType::F32, Into::into)).map_err(on_write)?;
    Ok(())
}

/// `tptimg threshold`: writes a 0/1 mask.
fn threshold_cmd(
    input: &Path,
    output: &Path,
    otsu: bool,
    lo: Option<f64>,
    hi: Option<f64>,
    ui: Ui,
) -> Result<(), Failure> {
    let mut progress = ui.progress(3);
    progress.phase("reading input");
    let img = read_image::<f64>(input).map_err(on_read)?;
    let (low, high) = match (otsu, lo) {
        (true, _) => (process::otsu_threshold(&img), f64::INFINITY),
        (false, Some(l)) => (l, hi.unwrap_or(f64::INFINITY)),
        (false, None) => {
            return Err(Failure::Usage(
                "give --otsu or --lo (and optionally --hi)".into(),
            ))
        }
    };
    ui.info(format!("threshold range [{low}, {high}]"));
    progress.phase("thresholding");
    let mask = process::threshold(&img, low, high).map_err(on_compute)?;
    progress.phase("writing output");
    write_image(output, &mask, DataType::U8).map_err(on_write)?;
    Ok(())
}

/// `tptimg resample`: change spacing while keeping the physical extent.
fn resample_cmd(
    input: &Path,
    output: &Path,
    spacing: &[f64],
    interp: Interp,
    datatype: Option<Dt>,
    ui: Ui,
) -> Result<(), Failure> {
    let mut progress = ui.progress(3);
    progress.phase("reading input");
    let img = read_image::<f64>(input).map_err(on_read)?;
    if spacing.len() != img.rank() {
        return Err(Failure::Usage(format!(
            "--spacing needs {} values for this {}-D image",
            img.rank(),
            img.rank()
        )));
    }
    if spacing.iter().any(|&s| !(s.is_finite() && s > 0.0)) {
        return Err(Failure::Usage("--spacing values must be positive".into()));
    }
    let old = img.geometry();
    // Same physical extent: the sample count scales with the spacing ratio.
    let shape: Vec<usize> = img
        .shape()
        .iter()
        .zip(old.spacing().iter().zip(spacing))
        .map(|(&n, (&s_old, &s_new))| {
            let m = (n as f64 * s_old / s_new).round();
            (m as usize).max(1)
        })
        .collect();
    let target = Geometry::new(
        spacing.to_vec(),
        old.origin().to_vec(),
        old.direction().to_vec(),
    )
    .map_err(on_compute)?;
    ui.info(format!(
        "resampling to shape {shape:?}, spacing {spacing:?}"
    ));
    progress.phase("resampling");
    let out =
        resample(&img, &shape, &target, interp.into(), BorderPolicy::Clamp).map_err(on_compute)?;
    let dt = match datatype {
        Some(d) => d.into(),
        None => inspect(input).map_err(on_read)?.datatype,
    };
    progress.phase("writing output");
    write_image(output, &out, dt).map_err(on_write)?;
    Ok(())
}

/// `tptimg segment`: seeded region growing, written as a 0/1 mask.
fn segment_cmd(
    input: &Path,
    output: &Path,
    seed: &[usize],
    lo: f64,
    hi: f64,
    ui: Ui,
) -> Result<(), Failure> {
    if lo > hi {
        return Err(Failure::Usage("--lo must not exceed --hi".into()));
    }
    let mut progress = ui.progress(3);
    progress.phase("reading input");
    let img = read_image::<f64>(input).map_err(on_read)?;
    if seed.len() != img.rank() {
        return Err(Failure::Usage(format!(
            "--seed needs {} indices for this {}-D image",
            img.rank(),
            img.rank()
        )));
    }
    progress.phase("growing region");
    let mask = process::connected_threshold(&img, seed, lo, hi).map_err(on_compute)?;
    progress.phase("writing output");
    write_image(output, &mask, DataType::U8).map_err(on_write)?;
    Ok(())
}

/// `tptimg register`: rigid or translation alignment, written on the fixed grid.
fn register_cmd(
    fixed: &Path,
    moving: &Path,
    output: &Path,
    transform: Xform,
    metric: MetricArg,
    ui: Ui,
) -> Result<(), Failure> {
    let mut progress = ui.progress(4);
    progress.phase("reading images");
    let f = read_image::<f64>(fixed).map_err(on_read)?;
    let m = read_image::<f64>(moving).map_err(on_read)?;
    let options = process::RegistrationOptions {
        transform: match transform {
            Xform::Translation => process::TransformKind::Translation,
            Xform::Rigid => process::TransformKind::Rigid,
            Xform::Similarity => process::TransformKind::Similarity,
            Xform::Affine => process::TransformKind::Affine,
        },
        metric: match metric {
            MetricArg::Mse => process::Metric::MeanSquares,
            MetricArg::Mi => process::Metric::MutualInformation,
            MetricArg::Nmi => process::Metric::NormalizedMutualInformation,
            MetricArg::Ncc => process::Metric::NormalizedCrossCorrelation,
            MetricArg::Mattes => process::Metric::MattesMutualInformation { bins: 32 },
        },
        ..Default::default()
    };
    progress.phase("registering");
    let reg = process::register(&f, &m, &options).map_err(on_compute)?;
    println!("parameters: {:?}", reg.params);
    println!("cost:       {:.6}", reg.cost);
    ui.info(format!("metric evaluations: {}", reg.evaluations));
    progress.phase("resampling moving image");
    let aligned = process::apply_registration(
        &m,
        f.shape(),
        f.geometry(),
        &reg,
        Interpolator::Linear,
        BorderPolicy::Zero,
    )
    .map_err(on_compute)?;
    let dt = inspect(moving).map_err(on_read)?.datatype;
    progress.phase("writing output");
    write_image(output, &aligned, dt).map_err(on_write)?;
    Ok(())
}

/// Runs marching tetrahedra on `input` and writes the surface by extension.
fn extract_mesh(input: &Path, output: &Path, iso: f64, ui: Ui) -> Result<(), Failure> {
    let ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if !matches!(ext.as_str(), "obj" | "ply" | "stl") {
        return Err(Failure::Usage(
            "mesh output must end in .obj, .ply or .stl".into(),
        ));
    }
    let mut progress = ui.progress(3);
    progress.phase("reading input");
    let img = read_image::<f64>(input).map_err(on_read)?;
    if img.rank() != 3 {
        return Err(Failure::Usage("mesh extraction needs a 3-D image".into()));
    }
    progress.phase("extracting surface");
    let surface = mesh::marching_tetrahedra(&img, iso).map_err(on_compute)?;
    ui.info(format!(
        "{} vertices, {} faces at iso {iso}",
        surface.vertices.len(),
        surface.faces.len()
    ));
    progress.phase("writing mesh");
    let file = File::create(output)
        .map_err(|e| Failure::Output(format!("cannot create {}: {e}", output.display())))?;
    let mut w = BufWriter::new(file);
    let written = match ext.as_str() {
        "obj" => mesh::write_obj(&surface, &mut w),
        "ply" => mesh::write_ply_ascii(&surface, &mut w),
        _ => mesh::write_stl_ascii(&surface, "tptimg", &mut w),
    };
    written.map_err(on_write)?;
    w.flush()
        .map_err(|e| Failure::Output(format!("cannot write {}: {e}", output.display())))?;
    Ok(())
}
