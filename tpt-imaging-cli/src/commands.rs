//! The command implementations. Each returns a `Failure` that carries its exit class.

use std::fmt::Display;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

use tpt_imaging_core::phantom::{self, HeadOptions};
use tpt_imaging_core::{orientation_code, resample, BorderPolicy, Geometry, Image, Interpolator};
use tpt_imaging_io::{
    inspect, is_dicom_file, read_dicom_file, read_dicom_series, read_image, write_image, DataType,
    DicomOptions,
};
use tpt_imaging_mesh as mesh;
use tpt_imaging_process as process;

use crate::cli::{
    Command, Dt, HeadArgs, Interp, MeshCommand, MetricArg, PairArgs, PairKind, PhantomCommand,
    Xform,
};
use crate::error::{on_compute, on_read, on_write, Failure};
use crate::output::{say, Progress, Ui};

/// Runs the selected command.
pub fn run(command: Command, ui: Ui) -> Result<(), Failure> {
    match command {
        Command::Info { input } => info(&input),
        Command::Doctor { input, strict } => doctor(&input, strict),
        Command::Recon {
            input,
            outdir,
            no_bias,
            topology_budget,
        } => crate::recon::run(
            &input,
            &outdir,
            &crate::recon::ReconOptions {
                no_bias,
                topology_budget,
            },
            ui,
        ),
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
            sampling,
        } => register_cmd(&fixed, &moving, &output, transform, metric, sampling, ui),
        Command::Mesh { command } => match command {
            MeshCommand::Extract { input, output, iso } => extract_mesh(&input, &output, iso, ui),
            MeshCommand::Report { input } => mesh_report(&input),
        },
        Command::Phantom { command } => match command {
            PhantomCommand::Head(args) => phantom_head(&args, ui),
            PhantomCommand::Pair(args) => phantom_pair(&args, ui),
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
    say!("file:        {}", input.display());
    say!(
        "format:      {}{}",
        info.format,
        if info.gzip { " (gzip)" } else { "" }
    );
    say!("shape:       {:?}", info.shape);
    say!("datatype:    {:?}", info.datatype);
    say!("spacing:     {:?}", info.geometry.spacing());
    say!("origin:      {:?}", info.geometry.origin());
    let orientation = orientation_code(&info.geometry).unwrap_or_else(|_| "n/a".into());
    say!("orientation: {orientation}");
    if !info.description.is_empty() {
        say!("description: {}", info.description);
    }
    Ok(())
}

/// `tptimg doctor`: a preflight report on an image, before a long run.
///
/// The report goes to stdout so that `--quiet` does not hide it. Problems are listed
/// as `problem:` lines. They do not change the exit status unless `--strict` is given.
fn doctor(input: &Path, strict: bool) -> Result<(), Failure> {
    let info = inspect(input).map_err(on_read)?;
    let img = read_image::<f64>(input).map_err(on_read)?;
    let mut problems: Vec<String> = Vec::new();

    say!("file:        {}", input.display());
    say!(
        "format:      {}{}",
        info.format,
        if info.gzip { " (gzip)" } else { "" }
    );
    say!("shape:       {:?}", img.shape());
    say!("datatype:    {:?}", info.datatype);
    say!("spacing:     {:?}", img.geometry().spacing());
    match orientation_code(img.geometry()) {
        Ok(code) => say!("orientation: {code}"),
        Err(e) => {
            say!("orientation: unknown");
            problems.push(format!("orientation could not be determined: {e}"));
        }
    }

    if img.rank() != 3 {
        problems.push(format!(
            "image is {}-D; mesh extraction and most tools expect 3-D",
            img.rank()
        ));
    }
    let spacing = img.geometry().spacing();
    if spacing.iter().any(|s| !s.is_finite() || *s <= 0.0) {
        problems.push("spacing must be finite and positive on every axis".into());
    } else {
        let (lo, hi) = spacing
            .iter()
            .fold((f64::INFINITY, 0.0_f64), |(lo, hi), &s| {
                (lo.min(s), hi.max(s))
            });
        if hi / lo > 4.0 {
            problems.push(format!(
                "strongly anisotropic spacing (ratio {:.1}); check the voxel sizes",
                hi / lo
            ));
        }
    }

    let data = img.data();
    let non_finite = data.iter().filter(|v| !v.is_finite()).count();
    if non_finite > 0 {
        problems.push(format!("{non_finite} voxel(s) are NaN or infinite"));
    }
    let finite: Vec<f64> = data.iter().copied().filter(|v| v.is_finite()).collect();
    if data.is_empty() {
        problems.push("image has no voxels".into());
    } else if finite.is_empty() {
        problems.push("no finite values".into());
    } else {
        let n = finite.len() as f64;
        let min = finite.iter().copied().fold(f64::INFINITY, f64::min);
        let max = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mean = finite.iter().sum::<f64>() / n;
        let std = (finite.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
        say!("values:      min {min} max {max} mean {mean:.3} std {std:.3}");
        if max == min {
            if min == 0.0 {
                problems.push("volume is empty (every voxel is 0)".into());
            } else {
                problems.push(format!("constant volume (every voxel is {min})"));
            }
        }
    }

    if problems.is_empty() {
        say!("result:      no problems found");
    } else {
        for p in &problems {
            say!("problem:     {p}");
        }
        say!("result:      {} problem(s) found", problems.len());
    }
    if strict && !problems.is_empty() {
        return Err(Failure::Input(format!(
            "{} problem(s) found in {}",
            problems.len(),
            input.display()
        )));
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
/// Parses `--sampling`: `dense`, `regular:STEP` or `random:FRACTION[:SEED]`.
pub fn parse_sampling(text: &str) -> Result<process::Sampling, String> {
    let mut parts = text.split(':');
    match parts.next() {
        Some("dense") if parts.next().is_none() => Ok(process::Sampling::Dense),
        Some("regular") => {
            let step = parts
                .next()
                .ok_or("regular needs a step, as regular:STEP")?
                .parse::<usize>()
                .map_err(|_| "the regular step must be a whole number of at least 1")?;
            if step == 0 || parts.next().is_some() {
                return Err("the regular step must be a whole number of at least 1".into());
            }
            Ok(process::Sampling::Regular { step })
        }
        Some("random") => {
            let fraction = parts
                .next()
                .ok_or("random needs a fraction, as random:FRACTION[:SEED]")?
                .parse::<f64>()
                .map_err(|_| "the random fraction must be a number in (0, 1]")?;
            let seed = match parts.next() {
                Some(s) => s
                    .parse::<u64>()
                    .map_err(|_| "the random seed must be a whole number")?,
                None => 0,
            };
            if parts.next().is_some() || !(fraction > 0.0 && fraction <= 1.0) {
                return Err("the random fraction must be a number in (0, 1]".into());
            }
            Ok(process::Sampling::Random { fraction, seed })
        }
        _ => Err("expected dense, regular:STEP or random:FRACTION[:SEED]".into()),
    }
}

fn register_cmd(
    fixed: &Path,
    moving: &Path,
    output: &Path,
    transform: Xform,
    metric: MetricArg,
    sampling: process::Sampling,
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
        sampling,
        ..Default::default()
    };
    progress.phase("registering");
    let reg = process::register(&f, &m, &options).map_err(on_compute)?;
    say!("parameters: {:?}", reg.params);
    say!("cost:       {:.6}", reg.cost);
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

/// `tptimg mesh report`: a topology and size summary for a mesh file.
///
/// The genus is given only for a closed, manifold mesh, since it is undefined otherwise.
/// The gyrification index and sulcal depth use the convex hull, so they are proxies.
fn mesh_report(input: &Path) -> Result<(), Failure> {
    let ext = input
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let open = || {
        File::open(input)
            .map(BufReader::new)
            .map_err(|e| Failure::Input(format!("cannot open {}: {e}", input.display())))
    };
    let surface = match ext.as_str() {
        "obj" => mesh::read_obj(open()?).map_err(on_read)?,
        "ply" => mesh::read_ply(open()?).map_err(on_read)?,
        "stl" => mesh::read_stl(open()?).map_err(on_read)?,
        _ => {
            return Err(Failure::Usage(
                "mesh report needs a .obj, .ply or .stl file".into(),
            ))
        }
    };

    let t = mesh::analyze(&surface);
    let defects = mesh::find_defects(&surface);
    let closed = t.boundary_edges == 0;
    let manifold = defects.is_manifold();
    let orientable = defects.inconsistent_edges.is_empty();
    let crossings = mesh::self_intersections(&surface).len();

    let genus = if closed && manifold {
        let twice = 2 * t.components as i64 - t.euler;
        if twice >= 0 && twice % 2 == 0 {
            (twice / 2).to_string()
        } else {
            "n/a (Euler characteristic inconsistent with the component count)".into()
        }
    } else {
        "n/a (the mesh is not closed and manifold)".into()
    };
    let gyri = match mesh::gyrification_index(&surface) {
        Ok(g) => format!("{g:.4}"),
        Err(e) => format!("n/a ({e})"),
    };
    let max_depth = match mesh::sulcal_depth(&surface) {
        Ok(d) => format!("{:.4}", d.iter().copied().fold(0.0_f64, f64::max)),
        Err(e) => format!("n/a ({e})"),
    };

    say!("file:          {}", input.display());
    say!("vertices:      {}", t.vertices);
    say!("faces:         {}", t.faces);
    say!("edges:         {}", t.edges);
    say!("components:    {}", t.components);
    say!(
        "closed:        {} ({} boundary edges)",
        yes_no(closed),
        t.boundary_edges
    );
    say!(
        "manifold:      {} ({} non-manifold edges, {} non-manifold vertices)",
        yes_no(manifold),
        defects.non_manifold_edges.len(),
        defects.non_manifold_vertices.len()
    );
    say!(
        "orientable:    {} ({} inconsistent edges)",
        yes_no(orientable),
        defects.inconsistent_edges.len()
    );
    say!("self-crossing: {crossings} face pair(s)");
    say!("euler:         {}", t.euler);
    say!("genus:         {genus}");
    say!("area:          {:.4}", surface.area());
    say!(
        "volume:        {:.4} (negative means inward-facing normals)",
        surface.signed_volume()
    );
    say!("gyrification:  {gyri} (convex hull proxy; convex surface gives 1)");
    say!("max sulcal:    {max_depth} (distance to the convex hull)");
    Ok(())
}

fn yes_no(b: bool) -> &'static str {
    if b {
        "yes"
    } else {
        "no"
    }
}

/// Identity direction cosines for a rank-`n` grid, row-major.
fn identity_direction(rank: usize) -> Vec<f64> {
    let mut d = vec![0.0; rank * rank];
    for i in 0..rank {
        d[i * rank + i] = 1.0;
    }
    d
}

/// `tptimg phantom head`: a synthetic head, and optionally its ground-truth labels.
fn phantom_head(args: &HeadArgs, ui: Ui) -> Result<(), Failure> {
    if args.shape.len() != 3 || args.shape.contains(&0) {
        return Err(Failure::Usage(
            "--shape needs three sizes, each at least 1".into(),
        ));
    }
    if args.spacing.len() != 3 || args.spacing.iter().any(|&s| !(s.is_finite() && s > 0.0)) {
        return Err(Failure::Usage(
            "--spacing needs three positive values".into(),
        ));
    }
    if !(args.noise.is_finite() && args.noise >= 0.0) {
        return Err(Failure::Usage("--noise must be zero or positive".into()));
    }
    if !args.bias.is_finite() {
        return Err(Failure::Usage("--bias must be a finite number".into()));
    }
    let mut options = HeadOptions::default();
    options.tissue.seed = args.seed;
    options.tissue.noise_sigma = args.noise;
    options.tissue.bias_strength = args.bias;
    options.partial_volume = args.partial_volume;
    options.rician = args.rician;

    let mut progress = ui.progress(3);
    progress.phase("generating head");
    let mut head = phantom::head::<f32>(&args.shape, &options).map_err(on_compute)?;
    let geometry = Geometry::new(args.spacing.clone(), vec![0.0; 3], identity_direction(3))
        .map_err(on_compute)?;
    head.intensity
        .set_geometry(geometry.clone())
        .map_err(on_compute)?;
    head.labels.set_geometry(geometry).map_err(on_compute)?;
    ui.info(format!(
        "head {:?}, seed {}, noise {}, partial volume {}",
        args.shape, args.seed, args.noise, args.partial_volume
    ));
    progress.phase("writing output");
    write_image(&args.output, &head.intensity, DataType::F32).map_err(on_write)?;
    if let Some(path) = &args.labels {
        write_image(path, &head.labels, DataType::U8).map_err(on_write)?;
    }
    Ok(())
}

/// `tptimg phantom pair`: applies a known motion to a fixed image.
fn phantom_pair(args: &PairArgs, ui: Ui) -> Result<(), Failure> {
    let deformed_only = args.max_displacement.is_some() || args.smoothness.is_some();
    let rigid_only = args.translation.is_some() || args.rotation.is_some();
    match args.kind {
        PairKind::Deformed if rigid_only => {
            return Err(Failure::Usage(
                "--translation and --rotation need --kind rigid".into(),
            ))
        }
        PairKind::Rigid if deformed_only => {
            return Err(Failure::Usage(
                "--max-displacement and --smoothness need --kind deformed".into(),
            ))
        }
        _ => {}
    }
    let vector = |name: &str, v: &Option<Vec<f64>>| -> Result<[f64; 3], Failure> {
        match v.as_deref() {
            None => Ok([0.0; 3]),
            Some(values) => <[f64; 3]>::try_from(values)
                .map_err(|_| Failure::Usage(format!("{name} needs exactly three values"))),
        }
    };

    let mut progress = ui.progress(3);
    progress.phase("reading input");
    let fixed = read_image::<f64>(&args.input).map_err(on_read)?;
    progress.phase("applying known motion");
    let (moving, truth) = match args.kind {
        PairKind::Deformed => {
            let max = args.max_displacement.unwrap_or(2.0);
            let smooth = args.smoothness.unwrap_or(4.0);
            if !(max.is_finite() && max >= 0.0) {
                return Err(Failure::Usage(
                    "--max-displacement must be zero or positive".into(),
                ));
            }
            if !(smooth.is_finite() && smooth >= 0.0) {
                return Err(Failure::Usage(
                    "--smoothness must be zero or positive".into(),
                ));
            }
            process::deformed_pair(&fixed, max, smooth, args.seed).map_err(on_compute)?
        }
        PairKind::Rigid => {
            let t = vector("--translation", &args.translation)?;
            let r = vector("--rotation", &args.rotation)?;
            process::rigid_pair(&fixed, t, r).map_err(on_compute)?
        }
    };
    let mut moving = moving;
    moving
        .set_geometry(fixed.geometry().clone())
        .map_err(on_compute)?;
    progress.phase("writing output");
    write_image(&args.output, &moving, DataType::F32).map_err(on_write)?;
    if let Some(dir) = &args.displacement {
        std::fs::create_dir_all(dir)
            .map_err(|e| Failure::Output(format!("cannot create {}: {e}", dir.display())))?;
        for k in 0..truth.rank() {
            let name = ["x", "y", "z"]
                .get(k)
                .map_or_else(|| format!("axis{k}"), |s| (*s).to_string());
            let values = truth.component(k).map_err(on_compute)?;
            let mut img = Image::from_vec(truth.shape(), values).map_err(on_compute)?;
            img.set_geometry(fixed.geometry().clone())
                .map_err(on_compute)?;
            write_image(dir.join(format!("{name}.nii")), &img, DataType::F32).map_err(on_write)?;
        }
        ui.info(format!("displacement written to {}", dir.display()));
    }
    Ok(())
}
