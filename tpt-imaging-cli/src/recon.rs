//! `tptimg recon`: a basic cortical surface pipeline from one T1-like image.
//!
//! Steps: read the input (NIfTI, NRRD, Analyze, or a DICOM file or series), find the
//! brain, classify CSF, grey matter and white matter with the EM classifier, keep the
//! largest white and grey-plus-white component, correct the topology of both masks
//! under a voxel budget, extract the white and pial surfaces, and measure thickness
//! and the convex-hull proxies. The results are written to a folder.
//!
//! This is a research pipeline with default settings that have not been validated
//! against FreeSurfer. See the crate README for the limits.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use tpt_imaging_core::{BorderPolicy, Image};
use tpt_imaging_io::{is_dicom_file, read_dicom_file, read_dicom_series, read_image, DicomOptions};
use tpt_imaging_mesh::{self as mesh, TriMesh};
use tpt_imaging_process as process;

use crate::error::{on_compute, on_read, on_write, Failure};
use crate::output::{say, Progress, Ui};

/// Settings from the command line.
pub struct ReconOptions {
    /// Skip the N4 bias-field correction before classification.
    pub no_bias: bool,
    /// Voxels the topology correction may change in each mask. `None` uses 5 per cent
    /// of the white-matter voxels, with a floor of 1000.
    pub topology_budget: Option<usize>,
}

/// Runs the pipeline and writes `white.obj`, `pial.obj` and `recon_report.txt` to `outdir`.
pub fn run(input: &Path, outdir: &Path, options: &ReconOptions, ui: Ui) -> Result<(), Failure> {
    let mut progress = ui.progress(6);
    progress.phase("reading input");
    let img = read_input(input, ui, &mut progress)?;
    if img.rank() != 3 {
        return Err(Failure::Usage("recon needs a 3-D image".into()));
    }
    let result = measure(&img, options, ui, &mut progress)?;

    progress.phase("writing results");
    fs::create_dir_all(outdir)
        .map_err(|e| Failure::Output(format!("cannot create {}: {e}", outdir.display())))?;
    write_mesh(&outdir.join("white.obj"), &result.white_surface)?;
    write_mesh(&outdir.join("pial.obj"), &result.pial_surface)?;
    let report = result.report(input, &img);
    fs::write(outdir.join("recon_report.txt"), &report)
        .map_err(|e| Failure::Output(format!("cannot write the report: {e}")))?;
    say!("{}", report.trim_end());
    ui.info(format!("wrote results to {}", outdir.display()));
    Ok(())
}

/// Everything the pipeline measures, before it is written out.
struct Measured {
    converged: bool,
    budget: usize,
    white_mask: process::CorrectedMask,
    pial_mask: process::CorrectedMask,
    white_surface: TriMesh,
    pial_surface: TriMesh,
    thickness: mesh::Thickness,
    gyrification: f64,
    max_sulcal_depth: f64,
}

impl Measured {
    /// The plain-text report: one `key: value` line per measurement.
    fn report(&self, input: &Path, img: &Image<f64>) -> String {
        let mut report = String::new();
        push(&mut report, "input", &input.display().to_string());
        push(&mut report, "shape", &format!("{:?}", img.shape()));
        push(
            &mut report,
            "spacing",
            &format!("{:?}", img.geometry().spacing()),
        );
        push(&mut report, "em_converged", &self.converged.to_string());
        push(&mut report, "topology_budget", &self.budget.to_string());
        push(
            &mut report,
            "white_filled",
            &self.white_mask.voxels_filled.to_string(),
        );
        push(
            &mut report,
            "white_removed",
            &self.white_mask.voxels_removed.to_string(),
        );
        push(
            &mut report,
            "pial_filled",
            &self.pial_mask.voxels_filled.to_string(),
        );
        push(
            &mut report,
            "pial_removed",
            &self.pial_mask.voxels_removed.to_string(),
        );
        describe(&mut report, "white", &self.white_surface);
        describe(&mut report, "pial", &self.pial_surface);
        push(
            &mut report,
            "thickness_mean_mm",
            &format!("{:.3}", self.thickness.mean),
        );
        push(
            &mut report,
            "thickness_min_mm",
            &format!("{:.3}", self.thickness.min),
        );
        push(
            &mut report,
            "thickness_max_mm",
            &format!("{:.3}", self.thickness.max),
        );
        push(
            &mut report,
            "thickness_invalid_vertices",
            &self.thickness.invalid.to_string(),
        );
        push(
            &mut report,
            "pial_gyrification_index",
            &format!("{:.4}", self.gyrification),
        );
        push(
            &mut report,
            "pial_max_sulcal_depth_mm",
            &format!("{:.3}", self.max_sulcal_depth),
        );
        push(
            &mut report,
            "note",
            "research pipeline with default settings; not validated against FreeSurfer",
        );
        report
    }
}

/// Segments the image and measures the surfaces. Writes nothing.
fn measure(
    img: &Image<f64>,
    options: &ReconOptions,
    ui: Ui,
    progress: &mut Progress,
) -> Result<Measured, Failure> {
    progress.phase("finding the brain and classifying tissue");
    let mask =
        process::brain_mask(img, &process::BrainMaskOptions::default()).map_err(on_compute)?;
    let mut tissue_options = process::TissueOptions::default();
    if options.no_bias {
        tissue_options.bias_correction = None;
    }
    let tissue = process::classify_tissue(img, &mask, &tissue_options).map_err(on_compute)?;
    ui.info(format!(
        "EM classifier: {} iterations, converged {}, class means {:.1?}",
        tissue.iterations, tissue.converged, tissue.means
    ));
    let labels = &tissue.labels;
    let white = largest_component(&labels.map(|l| u8::from(l == 3)))?;
    let white_and_grey = largest_component(&labels.map(|l| u8::from(l == 2 || l == 3)))?;
    let white_voxels = white.data().iter().filter(|&&v| v != 0).count();
    let budget = options
        .topology_budget
        .unwrap_or_else(|| (white_voxels / 20).max(1000));

    progress.phase("correcting mask topology");
    let white_mask = correct(&white, budget, "white matter")?;
    let pial_mask = correct(&white_and_grey, budget, "white plus grey matter")?;
    ui.info(format!(
        "topology: white matter filled {} and removed {}; pial mask filled {} and removed {}",
        white_mask.voxels_filled,
        white_mask.voxels_removed,
        pial_mask.voxels_filled,
        pial_mask.voxels_removed
    ));

    progress.phase("extracting surfaces");
    let white_surface = surface_of(&white_mask.mask)?;
    let pial_surface = surface_of(&pial_mask.mask)?;

    progress.phase("measuring thickness");
    let thickness = mesh::cortical_thickness(
        &white_surface,
        &pial_surface,
        mesh::ThicknessMode::WhiteToPial,
    )
    .map_err(on_compute)?;
    let gyrification = mesh::gyrification_index(&pial_surface).map_err(on_compute)?;
    let depth = mesh::sulcal_depth(&pial_surface).map_err(on_compute)?;
    let max_sulcal_depth = depth.iter().copied().fold(0.0_f64, f64::max);

    Ok(Measured {
        converged: tissue.converged,
        budget,
        white_mask,
        pial_mask,
        white_surface,
        pial_surface,
        thickness,
        gyrification,
        max_sulcal_depth,
    })
}

/// Reads the input as physical values. DICOM warnings are shown on stderr.
fn read_input(input: &Path, ui: Ui, progress: &mut Progress) -> Result<Image<f64>, Failure> {
    if input.is_dir() {
        let series =
            read_dicom_series::<f64>(input, None, &DicomOptions::default()).map_err(on_read)?;
        emit(ui, progress, &series.warnings);
        Ok(series.image)
    } else if is_dicom_file(input) {
        let series = read_dicom_file::<f64>(input, &DicomOptions::default()).map_err(on_read)?;
        emit(ui, progress, &series.warnings);
        Ok(series.image)
    } else {
        read_image::<f64>(input).map_err(on_read)
    }
}

fn emit(ui: Ui, progress: &mut Progress, warnings: &[impl std::fmt::Display]) {
    if !warnings.is_empty() {
        progress.clear();
    }
    for w in warnings {
        ui.warn(w);
    }
}

/// Keeps the largest 26-connected component of a binary mask. An empty mask stays empty.
fn largest_component(mask: &Image<u8>) -> Result<Image<u8>, Failure> {
    let (labels, count) = process::label_components(mask, |v| v > 0.0).map_err(on_compute)?;
    if count == 0 {
        return Ok(mask.clone());
    }
    let mut sizes = vec![0usize; count as usize + 1];
    for &l in labels.data() {
        sizes[l as usize] += 1;
    }
    sizes[0] = 0;
    let keep = (1..=count).max_by_key(|&l| sizes[l as usize]).unwrap_or(1);
    Ok(labels.map(|l| u8::from(l == keep)))
}

fn correct(mask: &Image<u8>, budget: usize, what: &str) -> Result<process::CorrectedMask, Failure> {
    process::correct_mask_topology(mask, budget).map_err(|e| match e {
        process::TopologyError::Empty => Failure::Numeric(format!(
            "the {what} mask is empty; the input may not be a brain image"
        )),
        other => Failure::Numeric(format!(
            "{what} mask topology: {other}; raise --topology-budget if the mask needs more changes"
        )),
    })
}

/// Marching cubes on a lightly smoothed binary mask, at the half-way level.
fn surface_of(mask: &Image<u8>) -> Result<TriMesh, Failure> {
    let as_float = mask.map(f64::from);
    let smooth = process::gaussian_smooth(&as_float, &[1.0, 1.0, 1.0], BorderPolicy::Zero)
        .map_err(on_compute)?;
    mesh::marching_cubes(&smooth, 0.5).map_err(on_compute)
}

fn write_mesh(path: &Path, surface: &TriMesh) -> Result<(), Failure> {
    let file = File::create(path)
        .map_err(|e| Failure::Output(format!("cannot create {}: {e}", path.display())))?;
    let mut w = BufWriter::new(file);
    mesh::write_obj(surface, &mut w).map_err(on_write)?;
    w.flush()
        .map_err(|e| Failure::Output(format!("cannot write {}: {e}", path.display())))
}

fn push(report: &mut String, key: &str, value: &str) {
    use std::fmt::Write as _;
    // Writing to a String cannot fail.
    let _ = writeln!(report, "{key}: {value}");
}

/// Vertex and face counts, closedness and genus of a surface, as report lines.
fn describe(report: &mut String, name: &str, surface: &TriMesh) {
    let t = mesh::analyze(surface);
    let closed = t.boundary_edges == 0;
    let manifold = mesh::find_defects(surface).is_manifold();
    push(report, &format!("{name}_vertices"), &t.vertices.to_string());
    push(report, &format!("{name}_faces"), &t.faces.to_string());
    push(
        report,
        &format!("{name}_components"),
        &t.components.to_string(),
    );
    push(report, &format!("{name}_closed"), &closed.to_string());
    push(report, &format!("{name}_manifold"), &manifold.to_string());
    let genus = if closed && manifold {
        let twice = 2 * t.components as i64 - t.euler;
        if twice >= 0 && twice % 2 == 0 {
            (twice / 2).to_string()
        } else {
            "n/a".into()
        }
    } else {
        "n/a".into()
    };
    push(report, &format!("{name}_genus"), &genus);
}
