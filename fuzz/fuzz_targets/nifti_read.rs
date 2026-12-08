#![no_main]

use libfuzzer_sys::fuzz_target;
use tpt_imaging_core::Image;
use tpt_imaging_io::read_image_bytes;

fuzz_target!(|data: &[u8]| {
    // Parses the NIfTI-1/2 header and decodes the voxel payload.
    let _ = read_image_bytes::<f32>(data).map(|img: Image<f32>| img.len());
});
