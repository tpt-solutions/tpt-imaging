//! Lossless Huffman decoding (T.81 process 14, SOF3): DPCM prediction with
//! selection values 1 to 7, the point transform, and restart intervals.
//!
//! Prediction rules (T.81 H.1.2.1):
//!
//! - The first sample of the image, and the first sample of each restart
//!   interval, is predicted as `2^(P - Pt - 1)`.
//! - Other samples of the first line are predicted from the left neighbour.
//! - Other samples of the first column are predicted from the sample above.
//! - Everything else uses the selected predictor on (Ra, Rb, Rc).
//!
//! Differences are taken modulo 2^16, so a reconstructed sample is
//! `(prediction + difference) mod 2^16`, masked to `P - Pt` bits.

use super::{BitReader, Frame, Huffman, Scan, Tables};
use crate::error::{invalid, Error, Result};

/// Decodes the single lossless scan into `out`, which holds `width * height`
/// samples. Returns the position after the entropy-coded data.
pub(super) fn decode_scan(
    frame: &Frame,
    scan: &Scan,
    tables: &Tables,
    restart: usize,
    out: &mut [u16],
    data: &[u8],
    pos: usize,
) -> Result<usize> {
    let dc: &Huffman = tables.dc[scan.comps[0].dc]
        .as_ref()
        .ok_or_else(|| Error::Invalid("JPEG scan uses a missing Huffman table".into()))?;
    let precision = u32::from(frame.precision);
    let pt = u32::from(scan.al);
    let w = frame.width;
    let init = 1i32 << (precision - pt - 1);
    let mask = (1i32 << (precision - pt)) - 1;
    let mut bits = BitReader::new(data, pos);

    for n in 0..w * frame.height {
        let restart_start = n == 0 || (restart > 0 && n.is_multiple_of(restart));
        if restart > 0 && n > 0 && n.is_multiple_of(restart) {
            bits.restart()?;
        }
        let (x, y) = (n % w, n / w);

        let t = bits.decode(dc)?;
        if t > 16 {
            return invalid("JPEG lossless difference category is out of range");
        }
        let diff = if t == 16 {
            32768
        } else {
            bits.receive_extend(u32::from(t))?
        };

        let pred = if restart_start {
            init
        } else if y == 0 {
            i32::from(out[n - 1])
        } else if x == 0 {
            i32::from(out[n - w])
        } else {
            let ra = i32::from(out[n - 1]);
            let rb = i32::from(out[n - w]);
            let rc = i32::from(out[n - w - 1]);
            predict(scan.ss, ra, rb, rc)
        };
        out[n] = ((pred + diff) & 0xFFFF & mask) as u16;
    }

    // The buffer holds reduced samples so that prediction works on them.
    // Shifting them back gives the output values.
    if pt > 0 {
        for v in out.iter_mut() {
            *v <<= pt;
        }
    }
    Ok(bits.pos())
}

/// Predictor `ss` from the left (`ra`), above (`rb`) and above-left (`rc`) samples.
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
