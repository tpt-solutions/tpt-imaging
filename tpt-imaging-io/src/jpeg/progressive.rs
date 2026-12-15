//! Progressive Huffman decoding (T.81 Annex G, process 10 and 12).
//!
//! A progressive image is sent as several scans. Each scan carries a band of
//! coefficients (spectral selection, `Ss..=Se`) at a bit position (successive
//! approximation, `Ah` and `Al`). The decoder therefore keeps the coefficients
//! of every block until the last scan, then dequantises and transforms them
//! once. The entropy-decoding rules follow the procedures of Annex G.1.2 and
//! G.1.3; the bit-level handling of the AC refinement scans matches the
//! standard decoding procedure.

use super::baseline::idct;
use super::{BitReader, Component, Frame, Huffman, Plane, Scan, Tables, ZIGZAG};
use crate::error::{invalid, Error, Result};

/// Quantised coefficients of one component in natural order, for every block of
/// its padded grid (whole MCUs), so that interleaved scans can address any block.
#[derive(Debug, Clone)]
pub(super) struct Coefs {
    /// Blocks per row of the padded grid.
    bw: usize,
    /// Blocks per column of the padded grid.
    bh: usize,
    data: Vec<i32>,
}

impl Coefs {
    /// Allocates zeroed coefficients for a component of `frame`.
    pub(super) fn new(frame: &Frame, c: &Component) -> Self {
        let (mx, my) = frame.mcus();
        let (bw, bh) = (mx * c.h, my * c.v);
        Coefs {
            bw,
            bh,
            data: vec![0; bw * bh * 64],
        }
    }

    fn block_mut(&mut self, (bx, by): (usize, usize)) -> &mut [i32] {
        let at = (by * self.bw + bx) * 64;
        &mut self.data[at..at + 64]
    }
}

/// Per-component state for one scan: its tables and DC predictor.
struct Job<'a> {
    dc: Option<&'a Huffman>,
    ac: Option<&'a Huffman>,
    index: usize,
    pred: i32,
}

/// Decodes one progressive scan into the coefficient store. Returns the
/// position after the scan's entropy-coded data.
pub(super) fn decode_scan(
    frame: &Frame,
    scan: &Scan,
    tables: &Tables,
    restart: usize,
    coefs: &mut [Coefs],
    data: &[u8],
    pos: usize,
) -> Result<usize> {
    let mut jobs: Vec<Job<'_>> = scan
        .comps
        .iter()
        .map(|sc| Job {
            dc: tables.dc[sc.dc].as_ref(),
            ac: tables.ac[sc.ac].as_ref(),
            index: sc.index,
            pred: 0,
        })
        .collect();
    let precision = u32::from(frame.precision);
    let mut bits = BitReader::new(data, pos);
    let mut eobrun = 0u32;

    // Units: one block for a non-interleaved scan, one MCU otherwise.
    let single = jobs.len() == 1;
    let (units_x, units_y) = if single {
        frame.comp_blocks(&frame.comps[jobs[0].index])
    } else {
        frame.mcus()
    };
    for n in 0..units_x * units_y {
        if restart > 0 && n > 0 && n.is_multiple_of(restart) {
            bits.restart()?;
            for j in &mut jobs {
                j.pred = 0;
            }
            eobrun = 0;
        }
        let (ux, uy) = (n % units_x, n / units_x);
        if single {
            let job = &mut jobs[0];
            let block = coefs[job.index].block_mut((ux, uy));
            decode_block(&mut bits, scan, job, block, precision, &mut eobrun)?;
        } else {
            for job in &mut jobs {
                let comp = &frame.comps[job.index];
                for v in 0..comp.v {
                    for h in 0..comp.h {
                        let at = (ux * comp.h + h, uy * comp.v + v);
                        let block = coefs[job.index].block_mut(at);
                        decode_block(&mut bits, scan, job, block, precision, &mut eobrun)?;
                    }
                }
            }
        }
    }
    Ok(bits.pos())
}

/// Applies the scan's band and bit position to one block.
fn decode_block(
    bits: &mut BitReader<'_>,
    scan: &Scan,
    job: &mut Job<'_>,
    block: &mut [i32],
    precision: u32,
    eobrun: &mut u32,
) -> Result<()> {
    let (ss, se, ah, al) = (scan.ss, scan.se, scan.ah, scan.al);
    match (ss, ah) {
        (0, 0) => dc_first(bits, job, block, precision, al),
        (0, _) => {
            if bits.bit()? == 1 {
                block[0] |= 1 << al;
            }
            Ok(())
        }
        (_, 0) => ac_first(bits, table(job.ac)?, block, ss, se, al, eobrun),
        _ => ac_refine(bits, table(job.ac)?, block, ss, se, al, eobrun),
    }
}

fn table(h: Option<&Huffman>) -> Result<&Huffman> {
    h.ok_or_else(|| Error::Invalid("JPEG scan uses a missing Huffman table".into()))
}

/// DC first scan (G.1.2.1): the DC difference is for the value shifted by `Al`.
fn dc_first(
    bits: &mut BitReader<'_>,
    job: &mut Job<'_>,
    block: &mut [i32],
    precision: u32,
    al: u8,
) -> Result<()> {
    let t = bits.decode(table(job.dc)?)?;
    // T.81 F.1.2.1.1: the DC difference has at most precision + 3 bits.
    if u32::from(t) > precision + 3 {
        return invalid("JPEG DC difference is out of range");
    }
    job.pred = job.pred.wrapping_add(bits.receive_extend(u32::from(t))?);
    block[0] = job.pred << al;
    Ok(())
}

/// AC first scan (G.1.2.2): coefficients in the band, shifted by `Al`. A run of
/// blocks with no coefficients is coded as one end-of-band run (EOBRUN).
fn ac_first(
    bits: &mut BitReader<'_>,
    ac: &Huffman,
    block: &mut [i32],
    ss: u8,
    se: u8,
    al: u8,
    eobrun: &mut u32,
) -> Result<()> {
    if *eobrun > 0 {
        *eobrun -= 1;
        return Ok(());
    }
    let mut k = usize::from(ss);
    let se = usize::from(se);
    while k <= se {
        let rs = bits.decode(ac)?;
        let (r, s) = (usize::from(rs >> 4), u32::from(rs & 15));
        if s == 0 {
            if r < 15 {
                // EOBRUN = 2^r + extra bits; this block is the first of the run.
                let mut run = 1u32 << r;
                if r > 0 {
                    run += bits.bits(r as u32)?;
                }
                *eobrun = run - 1;
                return Ok(());
            }
            // ZRL: sixteen zero coefficients.
            k += 16;
            continue;
        }
        k += r;
        if k > se {
            return invalid("JPEG AC run passes the end of the spectral band");
        }
        block[ZIGZAG[k]] = bits.receive_extend(s)? << al;
        k += 1;
    }
    Ok(())
}

/// AC refinement scan (G.1.2.3): adds one bit of precision to every coefficient
/// in the band. Coefficients that were already non-zero take a correction bit,
/// and new coefficients (value `+1` or `-1` at this bit) are placed after the
/// run of zero-history coefficients that precedes them.
fn ac_refine(
    bits: &mut BitReader<'_>,
    ac: &Huffman,
    block: &mut [i32],
    ss: u8,
    se: u8,
    al: u8,
    eobrun: &mut u32,
) -> Result<()> {
    let p1 = 1i32 << al;
    let m1 = -1i32 << al;
    let se = usize::from(se);
    let mut k = usize::from(ss);
    if *eobrun == 0 {
        while k <= se {
            let rs = bits.decode(ac)?;
            let mut r = usize::from(rs >> 4);
            let s = rs & 15;
            let mut value = 0i32;
            if s != 0 {
                if s != 1 {
                    return invalid("JPEG AC refinement coefficient is not 1 bit");
                }
                value = if bits.bit()? == 1 { p1 } else { m1 };
            } else if r != 15 {
                let mut run = 1u32 << r;
                if r > 0 {
                    run += bits.bits(r as u32)?;
                }
                *eobrun = run;
                break;
            }
            // Pass over r zero-history coefficients, refining the non-zero ones on the way.
            while k <= se {
                let z = ZIGZAG[k];
                if block[z] != 0 {
                    refine(bits, &mut block[z], p1, m1)?;
                } else {
                    if r == 0 {
                        break;
                    }
                    r -= 1;
                }
                k += 1;
            }
            if value != 0 {
                if k > se {
                    return invalid("JPEG AC refinement passes the end of the spectral band");
                }
                block[ZIGZAG[k]] = value;
            }
            k += 1;
        }
    }
    if *eobrun > 0 {
        // The rest of the band in this block only gets correction bits.
        while k <= se {
            let z = ZIGZAG[k];
            if block[z] != 0 {
                refine(bits, &mut block[z], p1, m1)?;
            }
            k += 1;
        }
        *eobrun -= 1;
    }
    Ok(())
}

/// Reads a correction bit for a coefficient that is already non-zero. The bit
/// moves it away from zero by `p1` when it is not yet set at this position.
fn refine(bits: &mut BitReader<'_>, coef: &mut i32, p1: i32, m1: i32) -> Result<()> {
    if bits.bit()? == 1 && (*coef & p1) == 0 {
        *coef += if *coef >= 0 { p1 } else { m1 };
    }
    Ok(())
}

/// Dequantises every block, runs the inverse DCT, and returns the padded sample
/// planes for [`super::baseline::assemble`].
pub(super) fn planes(frame: &Frame, coefs: &[Coefs], tables: &Tables) -> Result<Vec<Plane>> {
    let precision = u32::from(frame.precision);
    let mut out = Vec::with_capacity(frame.comps.len());
    for (c, store) in frame.comps.iter().zip(coefs) {
        let q = tables.quant[c.tq]
            .as_ref()
            .ok_or_else(|| Error::Invalid("JPEG frame uses a missing quantisation table".into()))?;
        let (stride, rows) = frame.plane_dims(c);
        let mut plane = Plane::new(stride, rows);
        for by in 0..store.bh {
            for bx in 0..store.bw {
                let at = (by * store.bw + bx) * 64;
                let block = &store.data[at..at + 64];
                let mut deq = [0f32; 64];
                for ((d, &v), &qv) in deq.iter_mut().zip(block).zip(q) {
                    *d = v as f32 * f32::from(qv);
                }
                let px = idct(&deq, precision);
                for (row, src) in px.as_chunks::<8>().0.iter().enumerate() {
                    let start = (by * 8 + row) * stride + bx * 8;
                    plane.data[start..start + 8].copy_from_slice(src);
                }
            }
        }
        out.push(plane);
    }
    Ok(out)
}
