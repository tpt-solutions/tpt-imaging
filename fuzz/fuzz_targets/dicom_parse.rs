#![no_main]

use libfuzzer_sys::fuzz_target;
use tpt_imaging_io::{read_dicom_bytes, DicomOptions};

fuzz_target!(|data: &[u8]| {
    let _ = read_dicom_bytes::<f32>(data, &DicomOptions::default());
});
