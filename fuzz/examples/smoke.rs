//! Stable-toolchain smoke run of the fuzz entry points.
//!
//! Feeds hand-picked and pseudo-random byte strings through the same calls as
//! the `fuzz_targets/` binaries, and reports any panic. It does not replace
//! coverage-guided fuzzing, which needs nightly:
//!
//! ```text
//! cargo run --manifest-path fuzz/Cargo.toml --example smoke --release
//! ```

use std::panic::{self, AssertUnwindSafe};

use tpt_imaging_core::Image;
use tpt_imaging_io::{read_dicom_bytes, read_image_bytes, DicomOptions};
use tpt_imaging_mesh::{read_obj, read_ply, read_stl};

const ITERATIONS: u64 = 2_000;
const NRRD_MAGIC: &[u8] = b"NRRD0004\n";

/// Each entry is one fuzz body, applied to a byte string.
type Target = (&'static str, fn(&[u8]));

fn nifti(data: &[u8]) {
    let _ = read_image_bytes::<f32>(data).map(|img: Image<f32>| img.len());
}

fn nrrd(data: &[u8]) {
    let mut input = NRRD_MAGIC.to_vec();
    input.extend_from_slice(data);
    let _ = read_image_bytes::<f32>(&input).map(|img: Image<f32>| img.len());
}

fn dicom(data: &[u8]) {
    let _ = read_dicom_bytes::<f32>(data, &DicomOptions::default());
}

fn stl(data: &[u8]) {
    let _ = read_stl(data);
}

fn obj(data: &[u8]) {
    let _ = read_obj(data);
}

fn ply(data: &[u8]) {
    let _ = read_ply(data);
}

const TARGETS: [Target; 6] = [
    ("nifti_read", nifti),
    ("nrrd_parse", nrrd),
    ("dicom_parse", dicom),
    ("mesh_stl", stl),
    ("mesh_obj", obj),
    ("mesh_ply", ply),
];

/// Inputs that start from real format magic or a plausible header, then get cut short.
fn seeds() -> Vec<Vec<u8>> {
    let mut nifti_header = vec![0u8; 352];
    nifti_header[..4].copy_from_slice(&348i32.to_le_bytes());
    nifti_header[344..348].copy_from_slice(b"n+1\0");
    let mut seeds = vec![
        Vec::new(),
        b"NRRD0004\n".to_vec(),
        vec![0x1f, 0x8b, 0x08, 0x00],
        nifti_header,
        b"solid s\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\n".to_vec(),
        b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n".to_vec(),
        b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nend_header\n0 0 0\n".to_vec(),
        b"DICM".to_vec(),
    ];
    let base = seeds.clone();
    for s in base {
        for cut in [1, 4, 16, 100, 348] {
            if s.len() > cut {
                seeds.push(s[..cut].to_vec());
            }
        }
    }
    seeds
}

/// Small deterministic generator (xorshift64) so runs are repeatable.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn bytes(&mut self, max_len: usize) -> Vec<u8> {
        let len = (self.next() % (max_len as u64 + 1)) as usize;
        (0..len).map(|_| self.next() as u8).collect()
    }
}

fn main() {
    // Panics are the failures we are looking for; keep the default hook quiet
    // and report them ourselves, with the input size.
    panic::set_hook(Box::new(|_| {}));

    let mut inputs = seeds();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for _ in 0..ITERATIONS {
        inputs.push(rng.bytes(2048));
    }

    let mut panics = 0usize;
    let mut runs = 0usize;
    for (name, body) in TARGETS {
        for input in &inputs {
            runs += 1;
            if panic::catch_unwind(AssertUnwindSafe(|| body(input))).is_err() {
                panics += 1;
                println!(
                    "PANIC in {name} on {} byte input: {:02x?}",
                    input.len(),
                    &input[..input.len().min(64)]
                );
            }
        }
    }

    let _ = panic::take_hook();
    println!(
        "smoke: {runs} runs over {} inputs, {panics} panics",
        inputs.len()
    );
    if panics > 0 {
        std::process::exit(1);
    }
}
