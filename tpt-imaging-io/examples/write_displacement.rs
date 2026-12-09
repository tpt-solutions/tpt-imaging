//! Writes two known displacement fields for checking with an external reader.
//!
//! Usage: `cargo run -p tpt-imaging-io --example write_displacement -- <dir>`
//!
//! The directory receives `constant.nii` (a constant field) and `ramp.nii`
//! (a linear ramp in voxel units). Both use the same non-identity direction
//! (a 90-degree rotation about z), non-unit spacing and a non-zero origin. The
//! expected values in millimetres, RAS+ as the io crate writes them, are printed.

use std::error::Error;
use std::path::PathBuf;

use tpt_imaging_core::{DisplacementField, Geometry};
use tpt_imaging_io::write_displacement;

const SHAPE: [usize; 3] = [4, 3, 2];

/// Constant displacement in voxel units.
const CONSTANT: [f64; 3] = [1.0, 0.5, -1.0];

fn main() -> Result<(), Box<dyn Error>> {
    let dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("usage: write_displacement <output directory>")?,
    );
    std::fs::create_dir_all(&dir)?;

    let geometry = Geometry::new(
        vec![0.8, 1.2, 2.5],
        vec![-30.0, 12.0, 5.0],
        vec![0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    )?;
    println!("geometry: spacing {:?}", geometry.spacing());
    println!("          origin {:?}", geometry.origin());
    println!("          direction {:?}", geometry.direction());
    println!(
        "          voxel_to_physical matrix {:?}",
        geometry.voxel_to_physical().matrix()
    );

    // Constant field: voxel units [1.0, 0.5, -1.0] -> mm = D diag(s) u.
    let n: usize = SHAPE.iter().product();
    let constant = DisplacementField::from_components(
        &SHAPE,
        &CONSTANT.iter().map(|&c| vec![c; n]).collect::<Vec<_>>(),
    )?;
    let constant_path = dir.join("constant.nii");
    write_displacement(&constant_path, &constant, &geometry)?;
    println!(
        "constant.nii: voxel units {CONSTANT:?} everywhere, expected mm {:?}",
        to_mm(&geometry, &CONSTANT)
    );

    // Ramp field in voxel units: u = (0.1 i, 0.2 j, 0.3 k) for voxel (i, j, k).
    let mut comps = vec![vec![0.0; n]; 3];
    for k in 0..SHAPE[2] {
        for j in 0..SHAPE[1] {
            for i in 0..SHAPE[0] {
                let lin = i + SHAPE[0] * (j + SHAPE[1] * k);
                let u = [0.1 * i as f64, 0.2 * j as f64, 0.3 * k as f64];
                for (c, comp) in comps.iter_mut().enumerate() {
                    comp[lin] = u[c];
                }
            }
        }
    }
    let ramp = DisplacementField::from_components(&SHAPE, &comps)?;
    let ramp_path = dir.join("ramp.nii");
    write_displacement(&ramp_path, &ramp, &geometry)?;
    for voxel in [[0usize, 0, 0], [3, 2, 1]] {
        let [i, j, k] = voxel;
        let u = [0.1 * i as f64, 0.2 * j as f64, 0.3 * k as f64];
        println!(
            "ramp.nii voxel {voxel:?}: voxel units {u:?}, expected mm {:?}",
            to_mm(&geometry, &u)
        );
    }

    println!(
        "wrote {} and {}",
        constant_path.display(),
        ramp_path.display()
    );
    Ok(())
}

/// `mm = D diag(spacing) u` with the row-major direction matrix of `geometry`.
fn to_mm(geometry: &Geometry, u: &[f64; 3]) -> [f64; 3] {
    let d = geometry.direction();
    let s = geometry.spacing();
    let mut mm = [0.0; 3];
    for (r, out) in mm.iter_mut().enumerate() {
        *out = (0..3).map(|c| d[r * 3 + c] * s[c] * u[c]).sum();
    }
    mm
}
