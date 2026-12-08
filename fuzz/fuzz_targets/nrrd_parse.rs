#![no_main]

use libfuzzer_sys::fuzz_target;
use tpt_imaging_core::Image;
use tpt_imaging_io::read_image_bytes;

/// Magic line that routes `read_image_bytes` to the attached-NRRD parser.
const NRRD_MAGIC: &[u8] = b"NRRD0004\n";

fuzz_target!(|data: &[u8]| {
    let mut input = Vec::with_capacity(NRRD_MAGIC.len() + data.len());
    input.extend_from_slice(NRRD_MAGIC);
    input.extend_from_slice(data);
    let _ = read_image_bytes::<f32>(&input).map(|img: Image<f32>| img.len());
});
