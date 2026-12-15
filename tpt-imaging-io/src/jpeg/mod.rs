//! In-house JPEG decoders for DICOM encapsulated pixel data.
//!
//! Two processes are implemented:
//!
//! - Sequential Huffman baseline (ITU-T T.81 process 1): SOF0, or SOF1 with
//!   8-bit precision. One or three components, any sampling factors. Chroma is
//!   upsampled by nearest neighbour. Restart markers are supported.
//! - Sequential Huffman extended (T.81 process 2 and 4): SOF0 or SOF1 with 8-bit
//!   or 12-bit precision, one component only for 12-bit. Used for DICOM
//!   JPEG Extended (1.2.840.10008.1.2.4.51). The decoder is the same as the
//!   baseline one, with the precision taken from the frame header.
//! - Lossless, non-hierarchical Huffman (T.81 process 14): SOF3, one component,
//!   2 to 16 bits, predictors 1 to 7 and the point transform.
//! - Progressive, non-hierarchical Huffman (T.81 processes 10 and 12): SOF2 with
//!   8 or 12-bit precision, with spectral selection and successive approximation.
//!   The coefficients of all scans are kept until the last one has been read.
//!
//! Hierarchical, arithmetic-coded and DNL-based streams return
//! [`Error::Unsupported`]. A stream that ends early is an error, and no partial
//! image is returned.

mod baseline;
mod lossless;
mod progressive;
#[cfg(test)]
pub(crate) mod tests;

use crate::error::{invalid, unsupported, Error, Result};

/// Largest image accepted, in pixels. Bounds allocation on hostile headers.
const MAX_PIXELS: usize = 1 << 28;

/// Natural (row-major) index of the k-th coefficient in zigzag order.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// The JPEG process a stream must use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Process {
    /// Sequential Huffman, 8-bit (SOF0 or SOF1).
    Baseline,
    /// Sequential Huffman, 8 or 12-bit (SOF0 or SOF1).
    Extended,
    /// Lossless non-hierarchical Huffman (SOF3).
    Lossless,
    /// Progressive non-hierarchical Huffman, 8 or 12 bit (SOF2).
    // Not yet selected by a DICOM transfer syntax; the decoder tests use it directly.
    #[allow(dead_code)]
    Progressive,
}

/// A decoded image. Samples are interleaved and row-major, with `precision`
/// significant bits each. 8-bit YCbCr streams with three components are
/// returned as RGB.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Decoded {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) components: usize,
    pub(crate) precision: u8,
    pub(crate) samples: Vec<u16>,
}

/// Decodes one JPEG stream. The stream must use the `expect` process.
pub(crate) fn decode(data: &[u8], expect: Process) -> Result<Decoded> {
    if data.get(..2) != Some(&[0xFF, 0xD8][..]) {
        return invalid("JPEG stream does not start with an SOI marker");
    }
    let mut st = State::default();
    let mut pos = 2;
    loop {
        let (marker, after) = next_marker(data, pos)?;
        pos = match marker {
            0xD9 => break,
            0xD8 => return invalid("JPEG stream has a second SOI marker"),
            0xC4 => {
                let (p, next) = segment(data, after)?;
                parse_dht(p, &mut st.tables)?;
                next
            }
            0xDB => {
                let (p, next) = segment(data, after)?;
                parse_dqt(p, &mut st.tables)?;
                next
            }
            0xDD => {
                let (p, next) = segment(data, after)?;
                if p.len() != 2 {
                    return invalid("JPEG restart interval segment has the wrong length");
                }
                st.restart = usize::from(u16::from_be_bytes([p[0], p[1]]));
                next
            }
            0xEE => {
                let (p, next) = segment(data, after)?;
                // Adobe APP14: the transform flag is the twelfth payload byte.
                if p.starts_with(b"Adobe") && p.len() >= 12 {
                    st.adobe = Some(p[11]);
                }
                next
            }
            0xE0..=0xEF | 0xFE => segment(data, after)?.1,
            0xC0..=0xC3 => {
                let process = match (marker, expect) {
                    (0xC3, Process::Lossless) => Process::Lossless,
                    (0xC2, Process::Progressive) => Process::Progressive,
                    (0xC0 | 0xC1, Process::Baseline | Process::Extended) => expect,
                    (0xC2, _) => {
                        return unsupported("progressive JPEG (SOF2) for this transfer syntax")
                    }
                    _ => return invalid("JPEG process does not match the DICOM transfer syntax"),
                };
                if st.frame.is_some() {
                    return unsupported("JPEG with more than one frame");
                }
                let (p, next) = segment(data, after)?;
                start_frame(&mut st, parse_frame(p, process)?, data.len())?;
                next
            }
            0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return unsupported("hierarchical or arithmetic-coded JPEG");
            }
            0xDC => return unsupported("JPEG DNL marker (image height in a later marker)"),
            0xDA => {
                let (p, next) = segment(data, after)?;
                scan_segment(&mut st, p, data, next)?
            }
            0xD0..=0xD7 | 0x01 => after,
            _ => return invalid("unknown JPEG marker"),
        };
    }
    finish(st)
}

/// Parses one SOS segment and decodes its entropy-coded data. Returns the
/// position after the data.
fn scan_segment(st: &mut State, p: &[u8], data: &[u8], next: usize) -> Result<usize> {
    let frame = st
        .frame
        .as_ref()
        .ok_or_else(|| Error::Invalid("JPEG scan appears before the frame".into()))?;
    let scan = parse_scan(p, frame)?;
    st.scans += 1;
    for sc in &scan.comps {
        st.covered[sc.index] = true;
    }
    Ok(match frame.process {
        Process::Baseline | Process::Extended => baseline::decode_scan(
            frame,
            &scan,
            &st.tables,
            st.restart,
            &mut st.planes,
            data,
            next,
        )?,
        Process::Lossless => lossless::decode_scan(
            frame,
            &scan,
            &st.tables,
            st.restart,
            &mut st.lossless,
            data,
            next,
        )?,
        Process::Progressive => progressive::decode_scan(
            frame,
            &scan,
            &st.tables,
            st.restart,
            &mut st.coefs,
            data,
            next,
        )?,
    })
}

/// Decoder state accumulated while walking the marker segments.
#[derive(Debug, Default)]
struct State {
    tables: Tables,
    restart: usize,
    adobe: Option<u8>,
    frame: Option<Frame>,
    planes: Vec<Plane>,
    coefs: Vec<progressive::Coefs>,
    lossless: Vec<u16>,
    covered: Vec<bool>,
    scans: usize,
}

#[derive(Debug, Default)]
struct Tables {
    dc: [Option<Huffman>; 4],
    ac: [Option<Huffman>; 4],
    quant: [Option<[u16; 64]>; 4],
}

#[derive(Debug, Clone)]
struct Component {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
}

#[derive(Debug)]
struct Frame {
    process: Process,
    precision: u8,
    width: usize,
    height: usize,
    comps: Vec<Component>,
    hmax: usize,
    vmax: usize,
}

impl Frame {
    /// Number of minimum coded units across and down the image.
    fn mcus(&self) -> (usize, usize) {
        (
            self.width.div_ceil(8 * self.hmax),
            self.height.div_ceil(8 * self.vmax),
        )
    }

    /// Blocks per row and per column that cover a component's samples (T.81 A.2.3).
    fn comp_blocks(&self, c: &Component) -> (usize, usize) {
        let cw = (self.width * c.h).div_ceil(self.hmax);
        let ch = (self.height * c.v).div_ceil(self.vmax);
        (cw.div_ceil(8), ch.div_ceil(8))
    }

    /// Stride and row count of a component's padded sample plane.
    fn plane_dims(&self, c: &Component) -> (usize, usize) {
        let (mx, my) = self.mcus();
        (mx * c.h * 8, my * c.v * 8)
    }
}

/// Padded sample plane of one component, written block by block. Samples
/// are held as `u16` so that 12-bit streams fit.
#[derive(Debug, Clone)]
struct Plane {
    stride: usize,
    data: Vec<u16>,
}

impl Plane {
    fn new(stride: usize, rows: usize) -> Self {
        Plane {
            stride,
            data: vec![0; stride * rows],
        }
    }
}

#[derive(Debug)]
struct ScanComp {
    index: usize,
    dc: usize,
    ac: usize,
}

#[derive(Debug)]
struct Scan {
    comps: Vec<ScanComp>,
    /// Start of spectral selection, which is the predictor for lossless scans.
    ss: u8,
    /// End of spectral selection (progressive scans only).
    se: u8,
    /// Previous bit position (Ah) for progressive refinement scans.
    ah: u8,
    /// Point transform (Al) for lossless scans, bit position for progressive ones.
    al: u8,
}

/// Canonical Huffman table in the form used by the decoding procedure of T.81 F.2.2.3.
#[derive(Debug, Clone)]
struct Huffman {
    maxcode: [i32; 16],
    valptr: [i32; 16],
    mincode: [i32; 16],
    vals: Vec<u8>,
}

impl Huffman {
    fn build(counts: &[u8], vals: Vec<u8>) -> Result<Self> {
        let mut h = Huffman {
            maxcode: [-1; 16],
            valptr: [0; 16],
            mincode: [0; 16],
            vals,
        };
        let mut code = 0i32;
        let mut k = 0i32;
        for l in 0..16 {
            let n = i32::from(counts[l]);
            h.valptr[l] = k;
            h.mincode[l] = code;
            code += n;
            k += n;
            if code > 1 << (l + 1) {
                return invalid("JPEG Huffman table has too many codes");
            }
            if n > 0 {
                h.maxcode[l] = code - 1;
            }
            code <<= 1;
        }
        Ok(h)
    }
}

/// Bit reader over entropy-coded data. Handles byte stuffing and stops at
/// markers, which end a scan or a restart interval.
#[derive(Debug)]
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u32,
    left: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        BitReader {
            data,
            pos,
            acc: 0,
            left: 0,
        }
    }

    /// Position of the first byte after the bits consumed so far.
    fn pos(&self) -> usize {
        self.pos
    }

    fn load(&mut self) -> Result<()> {
        let b = *self.data.get(self.pos).ok_or_else(truncated)?;
        if b == 0xFF {
            if self.data.get(self.pos + 1) != Some(&0) {
                return invalid("JPEG scan ends before its last coded unit");
            }
            self.pos += 2;
        } else {
            self.pos += 1;
        }
        self.acc = u32::from(b);
        self.left = 8;
        Ok(())
    }

    fn bit(&mut self) -> Result<u32> {
        if self.left == 0 {
            self.load()?;
        }
        self.left -= 1;
        Ok((self.acc >> self.left) & 1)
    }

    fn bits(&mut self, n: u32) -> Result<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.bit()?;
        }
        Ok(v)
    }

    /// Reads `s` bits and sign-extends them (T.81 F.2.2.1).
    fn receive_extend(&mut self, s: u32) -> Result<i32> {
        if s == 0 {
            return Ok(0);
        }
        let v = self.bits(s)? as i32;
        Ok(if v < (1 << (s - 1)) {
            v - (1 << s) + 1
        } else {
            v
        })
    }

    fn decode(&mut self, h: &Huffman) -> Result<u8> {
        let mut code = 0i32;
        for l in 0..16 {
            code = (code << 1) | (self.bit()? as i32);
            if code <= h.maxcode[l] {
                let idx = h.valptr[l] + code - h.mincode[l];
                return usize::try_from(idx)
                    .ok()
                    .and_then(|i| h.vals.get(i))
                    .copied()
                    .ok_or_else(|| Error::Invalid("invalid JPEG Huffman code".into()));
            }
        }
        invalid("invalid JPEG Huffman code")
    }

    /// Discards the padding bits and consumes an RSTn marker.
    fn restart(&mut self) -> Result<()> {
        self.left = 0;
        self.acc = 0;
        match (self.data.get(self.pos), self.data.get(self.pos + 1)) {
            (Some(&0xFF), Some(&m)) if (0xD0..=0xD7).contains(&m) => {
                self.pos += 2;
                Ok(())
            }
            _ => invalid("JPEG restart marker is missing"),
        }
    }
}

fn truncated() -> Error {
    Error::Invalid("JPEG data ends early".into())
}

fn read_u16(data: &[u8], at: usize) -> Result<u16> {
    match data.get(at..at + 2) {
        Some(&[a, b]) => Ok(u16::from_be_bytes([a, b])),
        _ => Err(truncated()),
    }
}

/// Finds the next marker at or after `pos`. Returns its code and the position
/// after it. Fill bytes and stray bytes are skipped.
fn next_marker(data: &[u8], mut pos: usize) -> Result<(u8, usize)> {
    loop {
        let &b = data.get(pos).ok_or_else(truncated)?;
        if b != 0xFF {
            pos += 1;
            continue;
        }
        let mut q = pos + 1;
        while data.get(q) == Some(&0xFF) {
            q += 1;
        }
        match data.get(q) {
            None => return Err(truncated()),
            Some(&m) if m != 0 && !(0xD0..=0xD7).contains(&m) => return Ok((m, q + 1)),
            Some(_) => pos = q + 1,
        }
    }
}

/// Reads a segment whose length field is at `at`. Returns the payload and the
/// position after the segment.
fn segment(data: &[u8], at: usize) -> Result<(&[u8], usize)> {
    let len = usize::from(read_u16(data, at)?);
    if len < 2 {
        return invalid("JPEG segment length is below 2");
    }
    let end = at.checked_add(len).ok_or_else(truncated)?;
    let payload = data.get(at + 2..end).ok_or_else(truncated)?;
    Ok((payload, end))
}

fn parse_dht(mut p: &[u8], t: &mut Tables) -> Result<()> {
    while !p.is_empty() {
        if p.len() < 17 {
            return invalid("JPEG Huffman table is truncated");
        }
        let class = p[0] >> 4;
        let id = usize::from(p[0] & 15);
        if id > 3 || class > 1 {
            return invalid("JPEG Huffman table selector is out of range");
        }
        let counts = &p[1..17];
        let total: usize = counts.iter().map(|&c| usize::from(c)).sum();
        if total > 256 || p.len() < 17 + total {
            return invalid("JPEG Huffman table is truncated");
        }
        let h = Huffman::build(counts, p[17..17 + total].to_vec())?;
        if class == 0 {
            t.dc[id] = Some(h);
        } else {
            t.ac[id] = Some(h);
        }
        p = &p[17 + total..];
    }
    Ok(())
}

fn parse_dqt(mut p: &[u8], t: &mut Tables) -> Result<()> {
    while !p.is_empty() {
        let precision = p[0] >> 4;
        let id = usize::from(p[0] & 15);
        if id > 3 || precision > 1 {
            return invalid("JPEG quantisation table selector is out of range");
        }
        let size = if precision == 0 { 64 } else { 128 };
        let body = p.get(1..1 + size).ok_or_else(truncated)?;
        let mut q = [0u16; 64];
        for (k, &natural) in ZIGZAG.iter().enumerate() {
            q[natural] = if precision == 0 {
                u16::from(body[k])
            } else {
                u16::from_be_bytes([body[2 * k], body[2 * k + 1]])
            };
        }
        t.quant[id] = Some(q);
        p = &p[1 + size..];
    }
    Ok(())
}

fn parse_frame(p: &[u8], process: Process) -> Result<Frame> {
    if p.len() < 6 {
        return Err(truncated());
    }
    let precision = p[0];
    let height = usize::from(u16::from_be_bytes([p[1], p[2]]));
    let width = usize::from(u16::from_be_bytes([p[3], p[4]]));
    let nc = usize::from(p[5]);
    if height == 0 {
        return unsupported("JPEG with a zero height (DNL is not supported)");
    }
    if width == 0 || nc == 0 || nc > 4 || p.len() < 6 + 3 * nc {
        return invalid("JPEG frame header is malformed");
    }
    match process {
        Process::Baseline if precision != 8 => {
            return unsupported(format!("JPEG precision {precision} (only 8-bit baseline)"));
        }
        Process::Extended | Process::Progressive if precision != 8 && precision != 12 => {
            return unsupported(format!("JPEG precision {precision} (only 8 and 12 bit)"));
        }
        Process::Lossless if !(2..=16).contains(&precision) => {
            return invalid("JPEG lossless precision must be 2 to 16 bits");
        }
        Process::Lossless if nc != 1 => {
            return unsupported(format!("lossless JPEG with {nc} components"));
        }
        _ => {}
    }
    let mut comps = Vec::with_capacity(nc);
    for c in p[6..6 + 3 * nc].as_chunks::<3>().0 {
        let h = usize::from(c[1] >> 4);
        let v = usize::from(c[1] & 15);
        if !(1..=4).contains(&h) || !(1..=4).contains(&v) || c[2] > 3 {
            return invalid("JPEG component sampling or quantisation table is out of range");
        }
        comps.push(Component {
            id: c[0],
            h,
            v,
            tq: usize::from(c[2]),
        });
    }
    if width.checked_mul(height).is_none_or(|n| n > MAX_PIXELS) {
        return unsupported("JPEG image is too large");
    }
    let hmax = comps.iter().map(|c| c.h).max().unwrap_or(1);
    let vmax = comps.iter().map(|c| c.v).max().unwrap_or(1);
    Ok(Frame {
        process,
        precision,
        width,
        height,
        comps,
        hmax,
        vmax,
    })
}

/// Sizes the output buffers for a frame. Every coded block and every lossless
/// sample takes at least one bit of entropy data, so a header that claims more
/// units than the stream can hold is rejected before anything large is allocated.
fn start_frame(st: &mut State, frame: Frame, stream_len: usize) -> Result<()> {
    let (mx, my) = frame.mcus();
    let min_bits = match frame.process {
        // Each block decodes a DC symbol and an AC symbol, at least two bits.
        Process::Baseline | Process::Extended => {
            2 * frame.comps.iter().map(|c| c.h * c.v).sum::<usize>() * mx * my
        }
        // Every block takes at least one bit, the EOB or DC symbol of its first scan.
        Process::Progressive => frame.comps.iter().map(|c| c.h * c.v).sum::<usize>() * mx * my,
        Process::Lossless => frame.width * frame.height,
    };
    if min_bits > 8 * stream_len {
        return invalid("JPEG header declares more data than the stream holds");
    }
    st.covered = vec![false; frame.comps.len()];
    match frame.process {
        Process::Baseline | Process::Extended => {
            st.planes = frame
                .comps
                .iter()
                .map(|c| {
                    let (stride, rows) = frame.plane_dims(c);
                    Plane::new(stride, rows)
                })
                .collect();
        }
        Process::Progressive => {
            st.coefs = frame
                .comps
                .iter()
                .map(|c| progressive::Coefs::new(&frame, c))
                .collect();
        }
        Process::Lossless => st.lossless = vec![0; frame.width * frame.height],
    }
    st.frame = Some(frame);
    Ok(())
}

fn parse_scan(p: &[u8], frame: &Frame) -> Result<Scan> {
    let ns = usize::from(*p.first().ok_or_else(truncated)?);
    if ns == 0 || ns > 4 || p.len() < 1 + 2 * ns + 3 {
        return invalid("JPEG scan header is malformed");
    }
    let mut comps = Vec::with_capacity(ns);
    for pair in p[1..=2 * ns].as_chunks::<2>().0 {
        let index = frame
            .comps
            .iter()
            .position(|c| c.id == pair[0])
            .ok_or_else(|| Error::Invalid("JPEG scan names an unknown component".into()))?;
        let (dc, ac) = (usize::from(pair[1] >> 4), usize::from(pair[1] & 15));
        if dc > 3 || ac > 3 {
            return invalid("JPEG Huffman table selector is out of range");
        }
        comps.push(ScanComp { index, dc, ac });
    }
    let ss = p[1 + 2 * ns];
    let se = p[2 + 2 * ns];
    let (ah, al) = (p[3 + 2 * ns] >> 4, p[3 + 2 * ns] & 15);
    match frame.process {
        Process::Baseline | Process::Extended => {
            if ss != 0 {
                return invalid("baseline JPEG scan has a spectral selection");
            }
        }
        Process::Progressive => {
            if se > 63 || ss > se {
                return invalid("progressive JPEG spectral selection is out of range");
            }
            if ss == 0 && se != 0 {
                return invalid("progressive JPEG DC scan must have Se = 0");
            }
            if ss > 0 && ns != 1 {
                return invalid("progressive JPEG AC scan has several components");
            }
            if ah > 13 || al > 13 {
                return invalid("progressive JPEG bit position is above 13");
            }
        }
        Process::Lossless => {
            if ns != 1 {
                return unsupported("lossless JPEG scan with several components");
            }
            if !(1..=7).contains(&ss) {
                return invalid("lossless JPEG predictor must be 1 to 7");
            }
            if u32::from(al) >= u32::from(frame.precision) {
                return invalid("lossless JPEG point transform is not below the precision");
            }
        }
    }
    Ok(Scan {
        comps,
        ss,
        se,
        ah,
        al,
    })
}

fn finish(st: State) -> Result<Decoded> {
    let frame = st
        .frame
        .as_ref()
        .ok_or_else(|| Error::Invalid("JPEG has no frame header".into()))?;
    if st.scans == 0 {
        return invalid("JPEG has no scan");
    }
    if st.covered.iter().any(|c| !c) {
        return invalid("a JPEG component has no scan data");
    }
    match frame.process {
        Process::Baseline | Process::Extended => {
            let nc = frame.comps.len();
            if nc != 1 && nc != 3 {
                return unsupported(format!("JPEG with {nc} components"));
            }
            if nc == 3 && frame.precision != 8 {
                return unsupported(format!("{}-bit JPEG with colour", frame.precision));
            }
            let ycc = is_ycc(frame, st.adobe);
            Ok(baseline::assemble(frame, &st.planes, ycc))
        }
        Process::Progressive => {
            let nc = frame.comps.len();
            if nc != 1 && nc != 3 {
                return unsupported(format!("JPEG with {nc} components"));
            }
            if nc == 3 && frame.precision != 8 {
                return unsupported(format!("{}-bit JPEG with colour", frame.precision));
            }
            let planes = progressive::planes(frame, &st.coefs, &st.tables)?;
            let ycc = is_ycc(frame, st.adobe);
            Ok(baseline::assemble(frame, &planes, ycc))
        }
        Process::Lossless => Ok(Decoded {
            width: frame.width,
            height: frame.height,
            components: 1,
            precision: frame.precision,
            samples: st.lossless,
        }),
    }
}

/// Whether a three-component image holds YCbCr rather than RGB. An Adobe
/// marker decides when present. Otherwise the component ids `R`, `G`, `B`
/// mark RGB, and anything else is YCbCr (the JFIF convention).
fn is_ycc(frame: &Frame, adobe: Option<u8>) -> bool {
    if frame.comps.len() != 3 {
        return false;
    }
    match adobe {
        Some(transform) => transform != 0,
        None => !frame.comps.iter().map(|c| c.id).eq(*b"RGB"),
    }
}
