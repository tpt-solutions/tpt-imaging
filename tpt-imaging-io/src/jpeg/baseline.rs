//! Sequential Huffman decoding (T.81 processes 1 and 2): block decoding,
//! dequantisation, the inverse DCT, and assembly of the output with chroma
//! upsampling. The sample precision (8 or 12 bits) comes from the frame header.
//!
//! The IDCT is a separable floating-point transform that evaluates the T.81
//! Annex A.3.3 definition directly in `f32`. It is not bit-identical to the
//! integer transforms in common libraries. Each output sample is rounded to the
//! nearest integer, so the result differs from those transforms by at most a
//! small number of levels (measured in the tests).

use std::sync::OnceLock;

use super::{BitReader, Decoded, Frame, Huffman, Plane, Scan, Tables, ZIGZAG};
use crate::error::{invalid, Error, Result};

/// One scan component: its tables and where its blocks land in the frame.
struct Job<'a> {
    dc: &'a Huffman,
    ac: &'a Huffman,
    q: &'a [u16; 64],
    index: usize,
    pred: i32,
}

/// Decodes one scan into the component planes. Returns the position after its
/// entropy-coded data.
pub(super) fn decode_scan(
    frame: &Frame,
    scan: &Scan,
    tables: &Tables,
    restart: usize,
    planes: &mut [Plane],
    data: &[u8],
    pos: usize,
) -> Result<usize> {
    let mut jobs = Vec::with_capacity(scan.comps.len());
    for sc in &scan.comps {
        let comp = &frame.comps[sc.index];
        jobs.push(Job {
            dc: tables.dc[sc.dc]
                .as_ref()
                .ok_or_else(|| Error::Invalid("JPEG scan uses a missing DC table".into()))?,
            ac: tables.ac[sc.ac]
                .as_ref()
                .ok_or_else(|| Error::Invalid("JPEG scan uses a missing AC table".into()))?,
            q: tables.quant[comp.tq].as_ref().ok_or_else(|| {
                Error::Invalid("JPEG scan uses a missing quantisation table".into())
            })?,
            index: sc.index,
            pred: 0,
        });
    }
    let precision = u32::from(frame.precision);
    let mut bits = BitReader::new(data, pos);

    // Restart markers fall between coded units. Before unit n (n > 0) that is
    // a multiple of the interval, the marker is consumed and predictors reset.
    let restart_at = |bits: &mut BitReader<'_>, jobs: &mut [Job<'_>], n: usize| -> Result<()> {
        if restart > 0 && n > 0 && n.is_multiple_of(restart) {
            bits.restart()?;
            for j in jobs.iter_mut() {
                j.pred = 0;
            }
        }
        Ok(())
    };

    if let [job] = jobs.as_mut_slice() {
        // Non-interleaved scan: one block per unit, in raster order over the
        // component's own block grid.
        let (bw, bh) = frame.comp_blocks(&frame.comps[job.index]);
        for n in 0..bw * bh {
            restart_at(&mut bits, std::slice::from_mut(job), n)?;
            let plane = &mut planes[job.index];
            place(&mut bits, job, plane, (n % bw, n / bw), precision)?;
        }
    } else {
        // Interleaved scan: each minimum coded unit holds h x v blocks per component.
        let (mx, my) = frame.mcus();
        for n in 0..mx * my {
            restart_at(&mut bits, &mut jobs, n)?;
            let (ux, uy) = (n % mx, n / mx);
            for job in &mut jobs {
                let comp = &frame.comps[job.index];
                let plane = &mut planes[job.index];
                for v in 0..comp.v {
                    for h in 0..comp.h {
                        let at = (ux * comp.h + h, uy * comp.v + v);
                        place(&mut bits, job, plane, at, precision)?;
                    }
                }
            }
        }
    }
    Ok(bits.pos())
}

/// Decodes one block and writes its samples into the plane.
fn place(
    bits: &mut BitReader<'_>,
    job: &mut Job<'_>,
    plane: &mut Plane,
    (bx, by): (usize, usize),
    precision: u32,
) -> Result<()> {
    let coef = decode_block(bits, job, precision)?;
    let px = idct(&coef, precision);
    for (row, src) in px.as_chunks::<8>().0.iter().enumerate() {
        let start = (by * 8 + row) * plane.stride + bx * 8;
        let dst = plane
            .data
            .get_mut(start..start + 8)
            .ok_or_else(|| Error::Invalid("JPEG block lies outside its plane".into()))?;
        dst.copy_from_slice(src);
    }
    Ok(())
}

/// Entropy-decodes one block and dequantises it. Returns coefficients in
/// natural order (T.81 F.1.1.2, A.2.2).
fn decode_block(bits: &mut BitReader<'_>, job: &mut Job<'_>, precision: u32) -> Result<[f32; 64]> {
    let mut coef = [0i32; 64];
    let t = bits.decode(job.dc)?;
    // T.81 F.1.2.1.1: the DC difference has at most precision + 3 bits.
    if u32::from(t) > precision + 3 {
        return invalid("JPEG DC difference is out of range");
    }
    job.pred = job.pred.wrapping_add(bits.receive_extend(u32::from(t))?);
    coef[0] = job.pred;
    let mut k = 1usize;
    while k < 64 {
        let rs = bits.decode(job.ac)?;
        let (run, size) = (usize::from(rs >> 4), u32::from(rs & 15));
        if size == 0 {
            if run != 15 {
                break;
            }
            // ZRL: sixteen zero coefficients.
            k += 16;
            continue;
        }
        k += run;
        if k > 63 {
            return invalid("JPEG AC run passes the end of the block");
        }
        coef[ZIGZAG[k]] = bits.receive_extend(size)?;
        k += 1;
    }
    let mut out = [0f32; 64];
    for ((o, &c), &q) in out.iter_mut().zip(&coef).zip(job.q) {
        *o = c as f32 * f32::from(q);
    }
    Ok(out)
}

/// Basis of the 8-point inverse DCT: `t[x][u] = C(u)/2 * cos((2x+1)uπ/16)`,
/// with `C(0) = 1/√2` and `C(u) = 1` otherwise.
fn basis() -> &'static [[f32; 8]; 8] {
    static BASIS: OnceLock<[[f32; 8]; 8]> = OnceLock::new();
    BASIS.get_or_init(|| {
        let mut t = [[0f32; 8]; 8];
        for (x, row) in t.iter_mut().enumerate() {
            for (u, v) in row.iter_mut().enumerate() {
                let cu = if u == 0 { 1.0 / 2f64.sqrt() } else { 1.0 };
                let angle = (2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0;
                *v = (cu / 2.0 * libm::cos(angle)) as f32;
            }
        }
        t
    })
}

/// Two-dimensional inverse DCT of one block, level shifted by `2^(P-1)` and
/// clamped to `0..2^P - 1`, where `P` is `precision`.
pub(super) fn idct(coef: &[f32; 64], precision: u32) -> [u16; 64] {
    let shift = (1u32 << (precision - 1)) as f32;
    let max = ((1u32 << precision) - 1) as f32;
    let t = basis();
    let mut tmp = [0f32; 64];
    for v in 0..8 {
        for x in 0..8 {
            let mut s = 0f32;
            for u in 0..8 {
                s += t[x][u] * coef[v * 8 + u];
            }
            tmp[v * 8 + x] = s;
        }
    }
    let mut out = [0u16; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut s = 0f32;
            for v in 0..8 {
                s += t[y][v] * tmp[v * 8 + x];
            }
            out[y * 8 + x] = (s + shift).round().clamp(0.0, max) as u16;
        }
    }
    out
}

/// Builds the output image from the planes. Chroma is upsampled by nearest
/// neighbour. With `ycc` set, three-component output is converted to RGB.
/// Callers set `ycc` only for 8-bit frames.
pub(super) fn assemble(frame: &Frame, planes: &[Plane], ycc: bool) -> Decoded {
    let nc = frame.comps.len();
    let (w, h) = (frame.width, frame.height);
    let mut samples = Vec::with_capacity(w * h * nc);
    for y in 0..h {
        for x in 0..w {
            for (c, plane) in frame.comps.iter().zip(planes) {
                let sx = x * c.h / frame.hmax;
                let sy = y * c.v / frame.vmax;
                samples.push(plane.data[sy * plane.stride + sx]);
            }
        }
    }
    if ycc {
        for px in samples.as_chunks_mut::<3>().0 {
            *px = ycc_to_rgb(f32::from(px[0]), f32::from(px[1]), f32::from(px[2]));
        }
    }
    Decoded {
        width: w,
        height: h,
        components: nc,
        precision: frame.precision,
        samples,
    }
}

/// JFIF full-range YCbCr to RGB.
fn ycc_to_rgb(y: f32, cb: f32, cr: f32) -> [u16; 3] {
    let (cb, cr) = (cb - 128.0, cr - 128.0);
    let r = y + 1.402 * cr;
    let g = y - 0.344_136 * cb - 0.714_136 * cr;
    let b = y + 1.772 * cb;
    [r, g, b].map(|v| v.round().clamp(0.0, 255.0) as u16)
}
