//! `tptimg`: command-line front end for tpt-imaging.
//!
//! Exit codes: `0` success, `1` a runtime error (unreadable file, unsupported
//! format), `2` invalid arguments.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{ArgAction, Parser, Subcommand, ValueEnum};
use std::fs::File;
use std::io::BufWriter;

use tpt_imaging_core::{orientation_code, resample, BorderPolicy, Geometry, Image, Interpolator};
use tpt_imaging_io::{
    inspect, is_dicom_file, read_dicom_file, read_dicom_series, read_image, write_image, DataType,
    DicomOptions,
};
use tpt_imaging_mesh as mesh;
use tpt_imaging_process as process;

/// Exit code for runtime failures.
const EXIT_FAILURE: u8 = 1;
/// Exit code for invalid arguments.
const EXIT_USAGE: u8 = 2;

#[derive(Parser)]
#[command(name = "tptimg", version, about = "tpt-imaging command-line tool")]
struct Cli {
    /// Increase logging detail (repeat for more).
    #[arg(short, long, action = ArgAction::Count, global = true)]
    verbose: u8,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print header information for an image file.
    Info {
        /// Image to inspect (.nii, .nii.gz, .nrrd, .nhdr, .hdr).
        input: PathBuf,
    },
    /// Convert between formats. The output extension selects the format.
    /// The input may be an image, a DICOM file, or a directory holding one DICOM series.
    Convert {
        /// Input image, DICOM file, or DICOM series directory.
        input: PathBuf,
        /// Output image.
        output: PathBuf,
        /// Voxel type to store. Defaults to the input's type.
        #[arg(long, value_enum)]
        datatype: Option<Dt>,
    },
    /// Smooth or rank-filter an image. Choose exactly one filter.
    Filter {
        /// Input image.
        input: PathBuf,
        /// Output image.
        output: PathBuf,
        /// Gaussian sigma in voxels, applied on every axis.
        #[arg(long)]
        gaussian: Option<f64>,
        /// Box mean filter radius in voxels.
        #[arg(long)]
        mean: Option<usize>,
        /// Median filter radius in voxels.
        #[arg(long)]
        median: Option<usize>,
        /// Voxel type to store. Defaults to f32.
        #[arg(long, value_enum)]
        datatype: Option<Dt>,
    },
    /// Write a binary mask (1 inside the range, 0 outside).
    Threshold {
        /// Input image.
        input: PathBuf,
        /// Output mask (stored as u8).
        output: PathBuf,
        /// Use Otsu's method to choose the lower bound. Upper bound is +infinity.
        #[arg(long)]
        otsu: bool,
        /// Lower bound, inclusive.
        #[arg(long)]
        lo: Option<f64>,
        /// Upper bound, inclusive.
        #[arg(long)]
        hi: Option<f64>,
    },
    /// Change voxel spacing, keeping the physical extent, origin and direction.
    Resample {
        /// Input image.
        input: PathBuf,
        /// Output image.
        output: PathBuf,
        /// New spacing per axis, in mm, comma-separated (e.g. 1,1,2).
        #[arg(long, value_delimiter = ',', required = true)]
        spacing: Vec<f64>,
        /// Interpolation method.
        #[arg(long, value_enum, default_value_t = Interp::Linear)]
        interp: Interp,
        /// Voxel type to store. Defaults to the input's type.
        #[arg(long, value_enum)]
        datatype: Option<Dt>,
    },
    /// Grow a connected region from a seed and write it as a 0/1 mask.
    Segment {
        /// Input image.
        input: PathBuf,
        /// Output mask (stored as u8).
        output: PathBuf,
        /// Seed voxel index per axis, comma-separated (e.g. 10,20,30).
        #[arg(long, value_delimiter = ',', required = true)]
        seed: Vec<usize>,
        /// Lower intensity bound, inclusive.
        #[arg(long, allow_negative_numbers = true)]
        lo: f64,
        /// Upper intensity bound, inclusive.
        #[arg(long, allow_negative_numbers = true)]
        hi: f64,
    },
    /// Align a moving image to a fixed image and write it on the fixed grid.
    Register {
        /// Reference image.
        fixed: PathBuf,
        /// Image to align.
        moving: PathBuf,
        /// Output: the aligned moving image on the fixed grid.
        output: PathBuf,
        /// Transform family.
        #[arg(long, value_enum, default_value_t = Xform::Rigid)]
        transform: Xform,
        /// Similarity metric.
        #[arg(long, value_enum, default_value_t = MetricArg::Mse)]
        metric: MetricArg,
    },
    /// Surface meshes.
    Mesh {
        #[command(subcommand)]
        command: MeshCommand,
    },
}

#[derive(Subcommand)]
enum MeshCommand {
    /// Extract the iso-surface of an image. Output format follows the extension.
    Extract {
        /// Input image.
        input: PathBuf,
        /// Output mesh: .obj, .ply (ASCII) or .stl (ASCII).
        output: PathBuf,
        /// Iso-level in image intensity units.
        #[arg(long, allow_negative_numbers = true)]
        iso: f64,
    },
}

/// Transform families accepted on the command line.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum Xform {
    Translation,
    Rigid,
    Similarity,
    Affine,
}

/// Metrics accepted on the command line.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum MetricArg {
    /// Mean squared difference.
    Mse,
    /// Mutual information.
    Mi,
    /// Normalised mutual information.
    Nmi,
    /// Normalised cross-correlation.
    Ncc,
    /// Mattes mutual information, 32 bins.
    Mattes,
}

/// Interpolation methods accepted on the command line.
#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum Interp {
    Nearest,
    #[default]
    Linear,
    Cubic,
}

impl From<Interp> for Interpolator {
    fn from(i: Interp) -> Self {
        match i {
            Interp::Nearest => Interpolator::Nearest,
            Interp::Linear => Interpolator::Linear,
            Interp::Cubic => Interpolator::Cubic,
        }
    }
}

/// Voxel types accepted on the command line.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum Dt {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    F64,
}

impl From<Dt> for DataType {
    fn from(d: Dt) -> Self {
        match d {
            Dt::U8 => DataType::U8,
            Dt::I8 => DataType::I8,
            Dt::U16 => DataType::U16,
            Dt::I16 => DataType::I16,
            Dt::U32 => DataType::U32,
            Dt::I32 => DataType::I32,
            Dt::F32 => DataType::F32,
            Dt::F64 => DataType::F64,
        }
    }
}

/// Runs the selected command.
fn run(cli: Cli) -> Result<(), Failure> {
    let verbose = cli.verbose;
    match cli.command {
        Command::Info { input } => info(&input),
        Command::Convert {
            input,
            output,
            datatype,
        } => convert_cmd(&input, &output, datatype, verbose),
        Command::Filter {
            input,
            output,
            gaussian,
            mean,
            median,
            datatype,
        } => {
            let chosen = [gaussian.is_some(), mean.is_some(), median.is_some()]
                .iter()
                .filter(|&&b| b)
                .count();
            if chosen != 1 {
                return Err(Failure::Usage(
                    "choose exactly one of --gaussian, --mean, --median".into(),
                ));
            }
            let img = read_image::<f64>(&input)?;
            let out: Image<f64> = if let Some(sigma) = gaussian {
                if sigma <= 0.0 {
                    return Err(Failure::Usage("--gaussian must be positive".into()));
                }
                process::gaussian_smooth(&img, &vec![sigma; img.rank()], BorderPolicy::Clamp)?
            } else if let Some(r) = mean {
                process::mean_filter(&img, r, BorderPolicy::Clamp)?
            } else {
                process::median_filter(&img, median.unwrap_or(1), BorderPolicy::Clamp)?
            };
            write_image(&output, &out, datatype.map_or(DataType::F32, Into::into))?;
            Ok(())
        }
        Command::Threshold {
            input,
            output,
            otsu,
            lo,
            hi,
        } => {
            let img = read_image::<f64>(&input)?;
            let (low, high) = match (otsu, lo) {
                (true, _) => (process::otsu_threshold(&img), f64::INFINITY),
                (false, Some(l)) => (l, hi.unwrap_or(f64::INFINITY)),
                (false, None) => {
                    return Err(Failure::Usage(
                        "give --otsu or --lo (and optionally --hi)".into(),
                    ))
                }
            };
            if verbose > 0 {
                eprintln!("threshold range [{low}, {high}]");
            }
            let mask = process::threshold(&img, low, high)?;
            write_image(&output, &mask, DataType::U8)?;
            Ok(())
        }
        Command::Resample {
            input,
            output,
            spacing,
            interp,
            datatype,
        } => resample_cmd(&input, &output, &spacing, interp, datatype, verbose),
        Command::Segment {
            input,
            output,
            seed,
            lo,
            hi,
        } => segment_cmd(&input, &output, &seed, lo, hi),
        Command::Register {
            fixed,
            moving,
            output,
            transform,
            metric,
        } => register_cmd(&fixed, &moving, &output, transform, metric, verbose),
        Command::Mesh { command } => match command {
            MeshCommand::Extract { input, output, iso } => {
                extract_mesh(&input, &output, iso, verbose)
            }
        },
    }
}

/// `tptimg convert`: re-encodes an image; the output extension selects the format.
fn convert_cmd(
    input: &Path,
    output: &Path,
    datatype: Option<Dt>,
    verbose: u8,
) -> Result<(), Failure> {
    // DICOM input is read as physical values, so it defaults to f32 on disk.
    let (img, stored) = if input.is_dir() {
        let series = read_dicom_series::<f64>(input, None, &DicomOptions::default())?;
        for w in &series.warnings {
            eprintln!("warning: {w}");
        }
        (series.image, DataType::F32)
    } else if is_dicom_file(input) {
        let series = read_dicom_file::<f64>(input, &DicomOptions::default())?;
        for w in &series.warnings {
            eprintln!("warning: {w}");
        }
        (series.image, DataType::F32)
    } else {
        (read_image::<f64>(input)?, inspect(input)?.datatype)
    };
    let dt = match datatype {
        Some(d) => d.into(),
        None => stored,
    };
    if verbose > 0 {
        eprintln!(
            "converting {} -> {} as {dt:?}",
            input.display(),
            output.display()
        );
    }
    write_image(output, &img, dt)?;
    Ok(())
}

/// `tptimg resample`: change spacing while keeping the physical extent.
fn resample_cmd(
    input: &Path,
    output: &Path,
    spacing: &[f64],
    interp: Interp,
    datatype: Option<Dt>,
    verbose: u8,
) -> Result<(), Failure> {
    let img = read_image::<f64>(&input)?;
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
    )?;
    if verbose > 0 {
        eprintln!("resampling to shape {shape:?}, spacing {spacing:?}");
    }
    let out = resample(&img, &shape, &target, interp.into(), BorderPolicy::Clamp)?;
    let dt = match datatype {
        Some(d) => d.into(),
        None => inspect(input)?.datatype,
    };
    write_image(output, &out, dt)?;
    Ok(())
}

/// `tptimg segment`: seeded region growing, written as a 0/1 mask.
fn segment_cmd(
    input: &Path,
    output: &Path,
    seed: &[usize],
    lo: f64,
    hi: f64,
) -> Result<(), Failure> {
    if lo > hi {
        return Err(Failure::Usage("--lo must not exceed --hi".into()));
    }
    let img = read_image::<f64>(&input)?;
    if seed.len() != img.rank() {
        return Err(Failure::Usage(format!(
            "--seed needs {} indices for this {}-D image",
            img.rank(),
            img.rank()
        )));
    }
    let mask = process::connected_threshold(&img, seed, lo, hi)?;
    write_image(output, &mask, DataType::U8)?;
    Ok(())
}

/// `tptimg register`: rigid or translation alignment, written on the fixed grid.
fn register_cmd(
    fixed: &Path,
    moving: &Path,
    output: &Path,
    transform: Xform,
    metric: MetricArg,
    verbose: u8,
) -> Result<(), Failure> {
    let f = read_image::<f64>(fixed)?;
    let m = read_image::<f64>(moving)?;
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
    let reg = process::register(&f, &m, &options)?;
    println!("parameters: {:?}", reg.params);
    println!("cost:       {:.6}", reg.cost);
    if verbose > 0 {
        eprintln!("metric evaluations: {}", reg.evaluations);
    }
    let aligned = process::apply_registration(
        &m,
        f.shape(),
        f.geometry(),
        &reg,
        Interpolator::Linear,
        BorderPolicy::Zero,
    )?;
    let dt = inspect(moving)?.datatype;
    write_image(output, &aligned, dt)?;
    Ok(())
}

/// Runs marching tetrahedra on `input` and writes the surface by extension.
fn extract_mesh(input: &Path, output: &Path, iso: f64, verbose: u8) -> Result<(), Failure> {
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
    let img = read_image::<f64>(input)?;
    if img.rank() != 3 {
        return Err(Failure::Usage("mesh extraction needs a 3-D image".into()));
    }
    let surface = mesh::marching_tetrahedra(&img, iso)?;
    if verbose > 0 {
        eprintln!(
            "{} vertices, {} faces at iso {iso}",
            surface.vertices.len(),
            surface.faces.len()
        );
    }
    let mut w = BufWriter::new(File::create(output).map_err(|e| Failure::Runtime(e.to_string()))?);
    let io_err = |e: std::io::Error| Failure::Runtime(e.to_string());
    let written = match ext.as_str() {
        "obj" => mesh::write_obj(&surface, &mut w),
        "ply" => mesh::write_ply_ascii(&surface, &mut w),
        _ => mesh::write_stl_ascii(&surface, "tptimg", &mut w),
    };
    written?;
    std::io::Write::flush(&mut w).map_err(io_err)?;
    Ok(())
}

fn info(input: &Path) -> Result<(), Failure> {
    let info = inspect(input)?;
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

/// Anything that stops a command, with its exit code.
enum Failure {
    Usage(String),
    Runtime(String),
}

impl From<tpt_imaging_io::Error> for Failure {
    fn from(e: tpt_imaging_io::Error) -> Self {
        Failure::Runtime(e.to_string())
    }
}

impl From<tpt_imaging_core::Error> for Failure {
    fn from(e: tpt_imaging_core::Error) -> Self {
        Failure::Runtime(e.to_string())
    }
}

impl From<mesh::Error> for Failure {
    fn from(e: mesh::Error) -> Self {
        Failure::Runtime(e.to_string())
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failure::Usage(msg)) => {
            eprintln!("tptimg: {msg}");
            ExitCode::from(EXIT_USAGE)
        }
        Err(Failure::Runtime(msg)) => {
            eprintln!("tptimg: error: {msg}");
            ExitCode::from(EXIT_FAILURE)
        }
    }
}
