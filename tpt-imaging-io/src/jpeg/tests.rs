//! Tests for the JPEG decoders.
//!
//! Baseline fixtures in `tests/data` were written by Pillow 12.0.0 with
//! libjpeg-turbo 3.1.2 (see `tests/data/README.md`). Each progressive fixture
//! has a baseline twin of the same image, so the two decodes must agree exactly. Lossless streams come from
//! the test-only encoder below, because no lossless encoder is available here.

use super::{decode, Decoded, Process};

/// Minimum PSNR for grayscale baseline output against the source gradient.
/// Measured: 52.8 to 55.1 dB at quality 95.
const PSNR_GRAY: f64 = 45.0;
/// Minimum PSNR for 4:4:4 RGB baseline output against the source image.
/// Measured: 46.9 dB at quality 95.
const PSNR_RGB_444: f64 = 42.0;
/// Minimum PSNR for 4:2:0 RGB baseline output (nearest-neighbour chroma).
/// Measured: 33.4 dB; libjpeg's triangle upsampling gives 42.0 dB on the same file.
const PSNR_RGB_420: f64 = 30.0;

const GRAY16: &[u8] = include_bytes!("../../tests/data/gray16.jpg");
const GRAY13X11: &[u8] = include_bytes!("../../tests/data/gray13x11.jpg");
const GRAY16_RESTART: &[u8] = include_bytes!("../../tests/data/gray16_restart.jpg");
const RGB16_444: &[u8] = include_bytes!("../../tests/data/rgb16_444.jpg");
const RGB19X13_420: &[u8] = include_bytes!("../../tests/data/rgb19x13_420.jpg");
const GRAY37_BASELINE: &[u8] = include_bytes!("../../tests/data/gray37x29_baseline.jpg");
const GRAY37_PROGRESSIVE: &[u8] = include_bytes!("../../tests/data/gray37x29_progressive.jpg");
const RGB45_420_BASELINE: &[u8] = include_bytes!("../../tests/data/rgb45x31_420_baseline.jpg");
const RGB45_420_PROGRESSIVE: &[u8] =
    include_bytes!("../../tests/data/rgb45x31_420_progressive.jpg");

/// Gray source used for the fixtures: `((x + y) * 255 + 15) / (w + h - 2)`.
fn gray_ref(w: usize, h: usize) -> Vec<u8> {
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (((x + y) * 255 + 15) / (w + h - 2)) as u8))
        .collect()
}

/// RGB source used for the fixtures.
fn rgb_ref(w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            out.push(((x * 255) / (w - 1)) as u8);
            out.push(((y * 255) / (h - 1)) as u8);
            out.push((((x + y) * 255) / (w + h - 2)) as u8);
        }
    }
    out
}

/// Peak signal-to-noise ratio for 8-bit data, in dB.
fn psnr(reference: &[u8], got: &[u16]) -> f64 {
    assert_eq!(reference.len(), got.len());
    let mse = reference
        .iter()
        .zip(got)
        .map(|(&a, &b)| {
            let d = f64::from(a) - f64::from(b);
            d * d
        })
        .sum::<f64>()
        / reference.len() as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0f64 * 255.0 / mse).log10()
    }
}

fn baseline(data: &[u8]) -> crate::error::Result<Decoded> {
    decode(data, Process::Baseline)
}

#[test]
fn baseline_grayscale_gradient_meets_psnr() {
    let img = baseline(GRAY16).unwrap();
    assert_eq!(
        (img.width, img.height, img.components, img.precision),
        (16, 16, 1, 8)
    );
    let p = psnr(&gray_ref(16, 16), &img.samples);
    assert!(p >= PSNR_GRAY, "PSNR {p:.2} dB is below {PSNR_GRAY}");
}

#[test]
fn baseline_partial_blocks_are_cropped() {
    // 13 x 11 leaves partial blocks and a partial minimum coded unit.
    let img = baseline(GRAY13X11).unwrap();
    assert_eq!((img.width, img.height, img.samples.len()), (13, 11, 143));
    let p = psnr(&gray_ref(13, 11), &img.samples);
    assert!(p >= PSNR_GRAY, "PSNR {p:.2} dB is below {PSNR_GRAY}");
}

#[test]
fn baseline_restart_markers_decode_to_the_same_samples() {
    assert!(GRAY16_RESTART.windows(2).any(|w| w == [0xFF, 0xD0]));
    let plain = baseline(GRAY16).unwrap();
    let restarted = baseline(GRAY16_RESTART).unwrap();
    assert_eq!(plain.samples, restarted.samples);
}

#[test]
fn baseline_ycbcr_444_meets_psnr() {
    let img = baseline(RGB16_444).unwrap();
    assert_eq!((img.width, img.height, img.components), (16, 16, 3));
    let p = psnr(&rgb_ref(16, 16), &img.samples);
    assert!(p >= PSNR_RGB_444, "PSNR {p:.2} dB is below {PSNR_RGB_444}");
}

#[test]
fn baseline_ycbcr_420_with_partial_mcus_meets_psnr() {
    let img = baseline(RGB19X13_420).unwrap();
    assert_eq!((img.width, img.height, img.components), (19, 13, 3));
    let p = psnr(&rgb_ref(19, 13), &img.samples);
    assert!(p >= PSNR_RGB_420, "PSNR {p:.2} dB is below {PSNR_RGB_420}");
}

#[test]
fn process_mismatch_is_rejected() {
    let err = decode(GRAY16, Process::Lossless).unwrap_err();
    assert!(matches!(err, crate::error::Error::Invalid(_)), "{err}");
}

/// Replaces the first occurrence of `from` with `to` in a copy of `data`.
fn patch(data: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
    let at = data
        .windows(from.len())
        .position(|w| w == from)
        .expect("pattern present");
    let mut out = data.to_vec();
    out.splice(at..at + from.len(), to.iter().copied());
    out
}

#[test]
fn progressive_and_extended_precision_are_unsupported() {
    let progressive = patch(GRAY16, &[0xFF, 0xC0], &[0xFF, 0xC2]);
    let err = baseline(&progressive).unwrap_err();
    assert!(matches!(err, crate::error::Error::Unsupported(_)), "{err}");

    // SOF0 payload: precision is the byte after the segment length.
    let sof = GRAY16.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    let mut twelve = GRAY16.to_vec();
    twelve[sof + 4] = 12;
    let err = baseline(&twelve).unwrap_err();
    assert!(matches!(err, crate::error::Error::Unsupported(_)), "{err}");
}

#[test]
fn absurd_dimensions_are_rejected_without_allocating() {
    // SOF0 claiming 65535 x 65535: over the pixel limit.
    let mut huge = GRAY16.to_vec();
    let sof = huge.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    huge[sof + 5..sof + 9].copy_from_slice(&[0xFF; 4]);
    let err = baseline(&huge).unwrap_err();
    assert!(matches!(err, crate::error::Error::Unsupported(_)), "{err}");

    // 4000 x 4000 with the scan data of a 16 x 16 image: too many blocks for the stream.
    let mut big = GRAY16.to_vec();
    big[sof + 5..sof + 9].copy_from_slice(&[0x0F, 0xA0, 0x0F, 0xA0]);
    let err = baseline(&big).unwrap_err();
    assert!(matches!(err, crate::error::Error::Invalid(_)), "{err}");
}

#[test]
fn stream_without_soi_is_rejected() {
    assert!(baseline(&GRAY16[1..]).is_err());
    assert!(baseline(&[]).is_err());
}

// ---------------------------------------------------------------------------
// Lossless: test-only encoder and round trips
// ---------------------------------------------------------------------------

/// Packs bits MSB first, stuffs 0x00 after each 0xFF, and pads with 1-bits.
struct BitWriter {
    bytes: Vec<u8>,
    acc: u32,
    n: u32,
}

impl BitWriter {
    fn put(&mut self, v: u32, len: u32) {
        for i in (0..len).rev() {
            self.acc = (self.acc << 1) | ((v >> i) & 1);
            self.n += 1;
            if self.n == 8 {
                let byte = self.acc as u8;
                self.bytes.push(byte);
                if byte == 0xFF {
                    self.bytes.push(0);
                }
                self.acc = 0;
                self.n = 0;
            }
        }
    }

    fn align(&mut self) {
        while self.n != 0 {
            self.put(1, 1);
        }
    }
}

fn marker_segment(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(payload);
}

/// Predictor selection values 1 to 7 (T.81 Table H.1, arithmetic shifts).
fn predict(ss: u8, ra: i32, rb: i32, rc: i32) -> i32 {
    match ss {
        1 => ra,
        2 => rb,
        3 => rc,
        4 => ra + rb - rc,
        5 => ra + ((rb - rc) >> 1),
        6 => rb + ((ra - rc) >> 1),
        _ => (ra + rb) >> 1,
    }
}

/// Lossless JPEG encoder for one grayscale component (test support only).
///
/// Uses one DC table whose symbols 0 to 16 all have 5-bit codes. Samples are
/// point-transformed by `pt`, predicted with `ss`, and the differences are
/// coded modulo 2^16 as T.81 requires.
pub(crate) fn encode_lossless(
    samples: &[u16],
    w: usize,
    h: usize,
    precision: u8,
    ss: u8,
    pt: u8,
    restart: usize,
) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8];
    let mut dht = vec![0x00];
    let mut counts = [0u8; 16];
    counts[4] = 17;
    dht.extend_from_slice(&counts);
    dht.extend(0u8..=16);
    marker_segment(&mut out, 0xC4, &dht);
    let (hh, ww) = (h as u16, w as u16);
    let sof = [
        precision,
        (hh >> 8) as u8,
        hh as u8,
        (ww >> 8) as u8,
        ww as u8,
        1,
        1,
        0x11,
        0,
    ];
    marker_segment(&mut out, 0xC3, &sof);
    if restart > 0 {
        marker_segment(&mut out, 0xDD, &(restart as u16).to_be_bytes());
    }
    marker_segment(&mut out, 0xDA, &[1, 1, 0x00, ss, 0, pt]);

    let p = i32::from(precision);
    let pt_i = i32::from(pt);
    let init = 1i32 << (p - pt_i - 1);
    let r: Vec<i32> = samples.iter().map(|&s| i32::from(s >> pt)).collect();
    let mut bw = BitWriter {
        bytes: Vec::new(),
        acc: 0,
        n: 0,
    };
    let mut rst = 0u8;
    for n in 0..w * h {
        let restart_start = n == 0 || (restart > 0 && n.is_multiple_of(restart));
        if restart > 0 && n > 0 && n.is_multiple_of(restart) {
            bw.align();
            bw.bytes.extend_from_slice(&[0xFF, 0xD0 + rst]);
            rst = (rst + 1) % 8;
        }
        let (x, y) = (n % w, n / w);
        let pred = if restart_start {
            init
        } else if y == 0 {
            r[n - 1]
        } else if x == 0 {
            r[n - w]
        } else {
            predict(ss, r[n - 1], r[n - w], r[n - w - 1])
        };
        let d = (r[n] - pred) & 0xFFFF;
        let s = if d > 32768 { d - 65536 } else { d };
        if s == 32768 {
            bw.put(16, 5);
        } else {
            let t = 32 - s.unsigned_abs().leading_zeros();
            bw.put(t, 5);
            if t > 0 {
                let extra = if s > 0 { s } else { s + (1 << t) - 1 };
                bw.put(extra as u32, t);
            }
        }
    }
    bw.align();
    out.extend_from_slice(&bw.bytes);
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn lossless(data: &[u8]) -> crate::error::Result<Decoded> {
    decode(data, Process::Lossless)
}

/// Pseudo-random samples below `2^precision`, with the first sample forced to 0
/// so that the first difference takes the category-16 path.
fn samples(n: usize, precision: u8, seed: u64) -> Vec<u16> {
    let mut state = seed;
    let mask = (1u64 << precision) - 1;
    (0..n)
        .map(|i| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            if i == 0 {
                0
            } else {
                ((state >> 33) & mask) as u16
            }
        })
        .collect()
}

#[test]
fn lossless_round_trip_is_bit_exact_for_every_predictor() {
    for ss in 1..=7 {
        for (w, h, precision) in [(16, 16, 8u8), (7, 3, 12), (9, 5, 16)] {
            let data = samples(w * h, precision, 0x1234 + u64::from(ss));
            let enc = encode_lossless(&data, w, h, precision, ss, 0, 0);
            let img = lossless(&enc).unwrap();
            assert_eq!(
                (img.width, img.height, img.components, img.precision),
                (w, h, 1, precision)
            );
            assert_eq!(
                img.samples, data,
                "predictor {ss}, {w}x{h}, {precision} bits"
            );
        }
    }
}

#[test]
fn lossless_point_transform_restores_shifted_samples() {
    let (w, h) = (12, 10);
    // Samples whose low three bits are clear survive a point transform of 3.
    let data: Vec<u16> = samples(w * h, 12, 99).iter().map(|v| v & !7).collect();
    let enc = encode_lossless(&data, w, h, 12, 4, 3, 0);
    assert_eq!(lossless(&enc).unwrap().samples, data);
}

#[test]
fn lossless_restart_intervals_are_bit_exact() {
    let (w, h) = (5, 9);
    let data = samples(w * h, 10, 7);
    for restart in [1, 4, 7, 45] {
        let enc = encode_lossless(&data, w, h, 10, 6, 0, restart);
        assert_eq!(lossless(&enc).unwrap().samples, data, "restart {restart}");
    }
}

#[test]
fn lossless_full_range_samples_round_trip() {
    let (w, h) = (4, 4);
    let mut data = vec![0u16, 65535, 0, 32768, 1, 65534, 32767, 32768];
    data.extend(samples(w * h - data.len(), 16, 5));
    let enc = encode_lossless(&data, w, h, 16, 1, 0, 0);
    assert_eq!(lossless(&enc).unwrap().samples, data);
}

#[test]
fn lossless_rejects_bad_headers() {
    let data = samples(16, 8, 3);
    let enc = encode_lossless(&data, 4, 4, 8, 1, 0, 0);
    // Predictor selection 0 is not lossless.
    let bad_pred = patch(
        &enc,
        &[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x01],
        &[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00],
    );
    assert!(matches!(
        lossless(&bad_pred),
        Err(crate::error::Error::Invalid(_))
    ));
    // Baseline expectation for a lossless stream.
    assert!(decode(&enc, Process::Baseline).is_err());
}

// ---------------------------------------------------------------------------
// Robustness: truncations and mutations must error, never panic
// ---------------------------------------------------------------------------

fn corpus() -> Vec<(Vec<u8>, Process)> {
    let lossless_stream = encode_lossless(&samples(64, 12, 11), 8, 8, 12, 5, 0, 3);
    vec![
        (GRAY16.to_vec(), Process::Baseline),
        (GRAY13X11.to_vec(), Process::Baseline),
        (GRAY16_RESTART.to_vec(), Process::Baseline),
        (RGB16_444.to_vec(), Process::Baseline),
        (RGB19X13_420.to_vec(), Process::Baseline),
        (lossless_stream, Process::Lossless),
        (GRAY37_PROGRESSIVE.to_vec(), Process::Progressive),
        (RGB45_420_PROGRESSIVE.to_vec(), Process::Progressive),
    ]
}

#[test]
fn truncated_streams_return_errors_without_panicking() {
    for (full, expect) in corpus() {
        for len in 0..full.len() {
            let result = decode(&full[..len], expect);
            if len < full.len() / 2 {
                assert!(
                    result.is_err(),
                    "truncation to {len} of {} decoded",
                    full.len()
                );
            }
        }
    }
}

#[test]
fn mutated_streams_never_panic() {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for (full, expect) in corpus() {
        for _ in 0..1500 {
            let mut buf = full.clone();
            let flips = 1 + (next() % 4) as usize;
            for _ in 0..flips {
                let at = (next() as usize) % buf.len();
                buf[at] = next() as u8;
            }
            // Either outcome is acceptable. The decoder must not panic.
            let _ = decode(&buf, expect);
        }
    }
}

/// Bit writer for the test encoder. Adds a stuffed zero byte after each 0xFF.
#[derive(Default)]
struct BitOut {
    out: Vec<u8>,
    acc: u32,
    n: u32,
}

impl BitOut {
    fn put(&mut self, v: u32, len: u32) {
        for i in (0..len).rev() {
            self.acc = (self.acc << 1) | ((v >> i) & 1);
            self.n += 1;
            if self.n == 8 {
                self.push_byte();
            }
        }
    }

    fn push_byte(&mut self) {
        let b = self.acc as u8;
        self.out.push(b);
        if b == 0xFF {
            self.out.push(0);
        }
        self.acc = 0;
        self.n = 0;
    }

    /// Pads the last byte with one bits, as T.81 requires.
    fn finish(mut self) -> Vec<u8> {
        while self.n != 0 {
            self.acc = (self.acc << 1) | 1;
            self.n += 1;
            if self.n == 8 {
                self.push_byte();
            }
        }
        self.out
    }
}

/// Test-only sequential Huffman encoder for grayscale images made of constant
/// 8x8 blocks. `blocks` holds one value per block in raster order, and `marker`
/// is SOF0 (`0xC0`) or SOF1 (`0xC1`). The DC table has sixteen 4-bit codes and
/// the AC table has only EOB, so each block carries its DC difference alone.
/// With unit quantisers, the decoded block is exactly its constant. This gives
/// an exact 12-bit fixture, because no encoder here writes 12-bit JPEG.
pub(crate) fn encode_constant_blocks(
    blocks: &[u16],
    w: usize,
    h: usize,
    precision: u8,
    marker: u8,
) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8];
    // DQT: table 0, all ones.
    out.extend([0xFF, 0xDB, 0, 67, 0]);
    out.extend([1u8; 64]);
    // SOF: one component, sampling 1x1, quantisation table 0.
    out.extend([
        0xFF,
        marker,
        0,
        11,
        precision,
        (h >> 8) as u8,
        h as u8,
        (w >> 8) as u8,
        w as u8,
        1,
        1,
        0x11,
        0,
    ]);
    // DC table 0: all sixteen symbols get 4-bit codes equal to their values.
    let mut dc_counts = [0u8; 16];
    dc_counts[3] = 16;
    out.extend([0xFF, 0xC4, 0, 35, 0x00]);
    out.extend(dc_counts);
    out.extend(0u8..16);
    // AC table 0: EOB alone, with the one-bit code 0.
    let mut ac_counts = [0u8; 16];
    ac_counts[0] = 1;
    out.extend([0xFF, 0xC4, 0, 20, 0x10]);
    out.extend(ac_counts);
    out.push(0x00);
    // SOS: one component, DC table 0 and AC table 0, full spectral range.
    out.extend([0xFF, 0xDA, 0, 8, 1, 1, 0x00, 0, 63, 0]);

    let mut bits = BitOut::default();
    let mut prev = 0i32;
    let half = 1i32 << (precision - 1);
    for &v in blocks {
        // A constant block of value v has DC coefficient 8 * (v - half).
        let dc = (i32::from(v) - half) * 8;
        let diff = dc - prev;
        prev = dc;
        let t = 32 - diff.unsigned_abs().leading_zeros();
        bits.put(t, 4);
        if t > 0 {
            let value = if diff >= 0 { diff } else { diff + (1 << t) - 1 };
            bits.put(value as u32, t);
        }
        bits.put(0, 1);
    }
    out.extend(bits.finish());
    out.extend([0xFF, 0xD9]);
    out
}

#[test]
fn extended_process_decodes_eight_and_twelve_bit_streams() {
    // An 8-bit SOF0 stream is also a valid extended stream.
    assert_eq!(
        decode(GRAY16, Process::Extended).unwrap(),
        baseline(GRAY16).unwrap()
    );
    // Constant blocks at 12-bit levels, including the extremes.
    let blocks = [4095u16, 1, 3000, 2048];
    let stream = encode_constant_blocks(&blocks, 16, 16, 12, 0xC1);
    let img = decode(&stream, Process::Extended).unwrap();
    assert_eq!(
        (img.width, img.height, img.components, img.precision),
        (16, 16, 1, 12)
    );
    for (i, &v) in img.samples.iter().enumerate() {
        let block = (i / 16 / 8) * 2 + (i % 16) / 8;
        assert_eq!(v, blocks[block], "sample {i}");
    }
    // The baseline syntax is 8-bit only.
    let err = decode(&stream, Process::Baseline).unwrap_err();
    assert!(matches!(err, crate::error::Error::Unsupported(_)), "{err}");
}

// ---------------------------------------------------------------------------
// Progressive (SOF2)
// ---------------------------------------------------------------------------

#[test]
fn progressive_grayscale_matches_baseline_exactly() {
    let progressive = decode(GRAY37_PROGRESSIVE, Process::Progressive).unwrap();
    let baseline = decode(GRAY37_BASELINE, Process::Baseline).unwrap();
    assert_eq!((progressive.width, progressive.height), (37, 29));
    assert_eq!(progressive.components, 1);
    assert_eq!(progressive, baseline);
}

#[test]
fn progressive_rgb_420_matches_baseline_exactly() {
    let progressive = decode(RGB45_420_PROGRESSIVE, Process::Progressive).unwrap();
    let baseline = decode(RGB45_420_BASELINE, Process::Baseline).unwrap();
    assert_eq!((progressive.width, progressive.height), (45, 31));
    assert_eq!(progressive.components, 3);
    assert_eq!(progressive, baseline);
}

#[test]
fn progressive_fixtures_use_several_scans() {
    // Pillow's default script has DC and AC bands, a DC refinement and AC
    // refinements. A single-scan fixture would not exercise those paths.
    for data in [GRAY37_PROGRESSIVE, RGB45_420_PROGRESSIVE] {
        let scans = data.windows(2).filter(|w| *w == [0xFF, 0xDA]).count();
        assert!(scans >= 6, "only {scans} scans");
        assert!(data.windows(2).any(|w| w == [0xFF, 0xC2]), "no SOF2 marker");
    }
}

#[test]
fn baseline_stream_is_rejected_when_progressive_is_expected() {
    let err = decode(GRAY37_BASELINE, Process::Progressive).unwrap_err();
    assert!(matches!(err, crate::error::Error::Invalid(_)), "{err}");
}
