//! GIFTI surface files (`.gii`, XML): one POINTSET and one TRIANGLE data array.
//!
//! - Intents: `NIFTI_INTENT_POINTSET` (1008) for coordinates and
//!   `NIFTI_INTENT_TRIANGLE` (1009) for faces.
//! - Encodings: `ASCII` and `Base64Binary`. Base64 coordinates are little-endian
//!   float32 and faces are little-endian int32, both `RowMajorOrder`. Reading also
//!   accepts big-endian data when `Endian="BigEndian"`.
//! - Not supported (rejected with an error): `GZipBase64Binary`,
//!   `ExternalFileBinary`, `ColumnMajorOrder`, and non-2-D arrays.
//!
//! The XML parser is written in-house and covers the subset GIFTI uses: elements,
//! attributes, text, comments, processing instructions, and a DOCTYPE. It has no
//! namespaces or internal DTD subset. Base64 is also in-house.

use std::fmt::Write as _;
use std::io::{Read, Write};

use crate::{Error, Point, Result, TriMesh};

const POINTSET: &str = "NIFTI_INTENT_POINTSET";
const TRIANGLE: &str = "NIFTI_INTENT_TRIANGLE";

/// Data encoding used when writing a GIFTI file.
///
/// ```
/// use tpt_imaging_mesh::{read_gifti, write_gifti, GiftiEncoding, TriMesh};
/// let tetra = TriMesh::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
///     vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
/// )
/// .unwrap();
/// let mut buf = Vec::new();
/// write_gifti(&tetra, GiftiEncoding::Ascii, &mut buf).unwrap();
/// let back = read_gifti(&buf[..]).unwrap();
/// assert_eq!(back.faces, tetra.faces);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GiftiEncoding {
    /// Whitespace-separated decimal text. Coordinates are written as float64, so the round trip is exact.
    Ascii,
    /// Base64 of little-endian binary. Coordinates are float32, so they round to about 7 significant digits.
    Base64Binary,
}

/// Writes `mesh` as a GIFTI surface with one POINTSET and one TRIANGLE array.
pub fn write_gifti(mesh: &TriMesh, encoding: GiftiEncoding, mut w: impl Write) -> Result<()> {
    let (point_type, point_data, tri_data, enc_name) = match encoding {
        GiftiEncoding::Ascii => {
            let mut pts = String::new();
            for v in &mesh.vertices {
                let _ = writeln!(pts, "{} {} {}", v[0], v[1], v[2]);
            }
            let mut tris = String::new();
            for t in &mesh.faces {
                let _ = writeln!(tris, "{} {} {}", t[0], t[1], t[2]);
            }
            ("NIFTI_TYPE_FLOAT64", pts, tris, "ASCII")
        }
        GiftiEncoding::Base64Binary => {
            let mut pts = Vec::with_capacity(12 * mesh.vertices.len());
            for v in &mesh.vertices {
                for c in v {
                    pts.extend_from_slice(&(*c as f32).to_le_bytes());
                }
            }
            let mut tris = Vec::with_capacity(12 * mesh.faces.len());
            for t in &mesh.faces {
                for &i in t {
                    tris.extend_from_slice(&(i as i32).to_le_bytes());
                }
            }
            (
                "NIFTI_TYPE_FLOAT32",
                base64_encode(&pts),
                base64_encode(&tris),
                "Base64Binary",
            )
        }
    };
    let tri_type = "NIFTI_TYPE_INT32";
    let n = mesh.vertices.len();
    let m = mesh.faces.len();
    writeln!(w, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")?;
    writeln!(
        w,
        "<!DOCTYPE GIFTI SYSTEM \"http://www.nitrc.org/frs/download.php/115/gifti.dtd\">"
    )?;
    writeln!(w, "<GIFTI Version=\"1.0\" NumberOfDataArrays=\"2\">")?;
    write_array_open(&mut w, POINTSET, point_type, n, 3, enc_name)?;
    writeln!(w, "<Data>{point_data}</Data>")?;
    writeln!(w, "</DataArray>")?;
    write_array_open(&mut w, TRIANGLE, tri_type, m, 3, enc_name)?;
    writeln!(w, "<Data>{tri_data}</Data>")?;
    writeln!(w, "</DataArray>")?;
    writeln!(w, "</GIFTI>")?;
    Ok(())
}

fn write_array_open(
    w: &mut impl Write,
    intent: &str,
    datatype: &str,
    rows: usize,
    cols: usize,
    encoding: &str,
) -> Result<()> {
    writeln!(
        w,
        "<DataArray Intent=\"{intent}\" DataType=\"{datatype}\" \
         ArrayIndexingOrder=\"RowMajorOrder\" Dimensionality=\"2\" \
         Dim0=\"{rows}\" Dim1=\"{cols}\" Encoding=\"{encoding}\" \
         Endian=\"LittleEndian\" ExternalFileName=\"\" ExternalFileOffset=\"\">"
    )?;
    Ok(())
}

/// Reads a GIFTI surface: the first POINTSET array and the first TRIANGLE array.
///
/// Fails with [`Error::Parse`] for malformed XML, a missing array, an unsupported
/// encoding or ordering, or data whose size does not match the declared
/// dimensions. Faces are validated like [`TriMesh::new`].
pub fn read_gifti(mut r: impl Read) -> Result<TriMesh> {
    let mut text = String::new();
    r.read_to_string(&mut text)?;
    let root = parse_xml(&text)?;
    if root.name != "GIFTI" {
        return Err(bad(format!(
            "root element is <{}>, expected <GIFTI>",
            root.name
        )));
    }
    let points = find_array(&root, POINTSET)?;
    let faces = find_array(&root, TRIANGLE)?;
    let coords = decode_array(points, 3)?;
    let tris = decode_array(faces, 3)?;

    let (coord_rows, _) = coords.as_chunks::<3>();
    let vertices: Vec<Point> = coord_rows.iter().map(|c| [c[0], c[1], c[2]]).collect();
    let (tri_rows, _) = tris.as_chunks::<3>();
    let mut faces = Vec::with_capacity(tri_rows.len());
    for c in tri_rows {
        let mut tri = [0u32; 3];
        for (k, &v) in c.iter().enumerate() {
            if v < 0.0 || v.fract() != 0.0 || v > f64::from(u32::MAX) {
                return Err(bad(format!(
                    "triangle index {v} is not a valid vertex number"
                )));
            }
            tri[k] = v as u32;
        }
        faces.push(tri);
    }
    TriMesh::new(vertices, faces)
}

fn bad(msg: impl Into<String>) -> Error {
    Error::Parse(format!("GIFTI: {}", msg.into()))
}

/// First `DataArray` element with the given intent.
fn find_array<'a>(root: &'a Element, intent: &str) -> Result<&'a Element> {
    root.children
        .iter()
        .find(|e| e.name == "DataArray" && e.attr("Intent") == Some(intent))
        .ok_or_else(|| bad(format!("no DataArray with intent {intent}")))
}

/// Decodes a 2-D numeric `DataArray` whose second dimension must be `cols`.
/// Returns the values in row-major order.
fn decode_array(el: &Element, cols: usize) -> Result<Vec<f64>> {
    let attr = |name: &str| {
        el.attr(name)
            .ok_or_else(|| bad(format!("DataArray is missing attribute {name}")))
    };
    if attr("Dimensionality")? != "2" {
        return Err(bad("only 2-dimensional DataArrays are supported"));
    }
    let rows: usize = attr("Dim0")?
        .parse()
        .map_err(|_| bad("Dim0 is not a number"))?;
    let dim1: usize = attr("Dim1")?
        .parse()
        .map_err(|_| bad("Dim1 is not a number"))?;
    if dim1 != cols {
        return Err(bad(format!("Dim1 is {dim1}, expected {cols}")));
    }
    if attr("ArrayIndexingOrder")? != "RowMajorOrder" {
        return Err(bad("only RowMajorOrder is supported"));
    }
    let datatype = attr("DataType")?;
    let elem = match datatype {
        "NIFTI_TYPE_FLOAT32" => Scalar::F32,
        "NIFTI_TYPE_FLOAT64" => Scalar::F64,
        "NIFTI_TYPE_INT32" => Scalar::I32,
        "NIFTI_TYPE_UINT32" => Scalar::U32,
        other => return Err(bad(format!("unsupported DataType {other}"))),
    };
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| bad("array dimensions overflow"))?;
    let data = el
        .children
        .iter()
        .find(|c| c.name == "Data")
        .ok_or_else(|| bad("DataArray has no <Data> element"))?;

    let values = match attr("Encoding")? {
        "ASCII" => {
            let vals: Vec<f64> = data
                .text
                .split_whitespace()
                .map(|s| {
                    s.parse::<f64>()
                        .map_err(|_| bad(format!("bad number '{s}'")))
                })
                .collect::<Result<_>>()?;
            vals
        }
        "Base64Binary" => {
            let big = match attr("Endian")? {
                "LittleEndian" => false,
                "BigEndian" => true,
                other => return Err(bad(format!("unsupported Endian {other}"))),
            };
            let bytes = base64_decode(&data.text)?;
            decode_binary(&bytes, elem, big)?
        }
        other => return Err(bad(format!("unsupported Encoding {other}"))),
    };
    if values.len() != expected {
        return Err(bad(format!(
            "array holds {} values, but Dim0 x Dim1 is {expected}",
            values.len()
        )));
    }
    Ok(values)
}

#[derive(Clone, Copy)]
enum Scalar {
    F32,
    F64,
    I32,
    U32,
}

fn decode_binary(bytes: &[u8], kind: Scalar, big_endian: bool) -> Result<Vec<f64>> {
    let size = match kind {
        Scalar::F32 | Scalar::I32 | Scalar::U32 => 4,
        Scalar::F64 => 8,
    };
    if !bytes.len().is_multiple_of(size) {
        return Err(bad(
            "binary data length is not a multiple of the element size",
        ));
    }
    let out = bytes
        .chunks_exact(size)
        .map(|c| match (kind, big_endian) {
            (Scalar::F32, false) => f64::from(f32::from_le_bytes(c.try_into().unwrap())),
            (Scalar::F32, true) => f64::from(f32::from_be_bytes(c.try_into().unwrap())),
            (Scalar::F64, false) => f64::from_le_bytes(c.try_into().unwrap()),
            (Scalar::F64, true) => f64::from_be_bytes(c.try_into().unwrap()),
            (Scalar::I32, false) => f64::from(i32::from_le_bytes(c.try_into().unwrap())),
            (Scalar::I32, true) => f64::from(i32::from_be_bytes(c.try_into().unwrap())),
            (Scalar::U32, false) => f64::from(u32::from_le_bytes(c.try_into().unwrap())),
            (Scalar::U32, true) => f64::from(u32::from_be_bytes(c.try_into().unwrap())),
        })
        .collect();
    Ok(out)
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard base64 with `=` padding, on one line.
pub(crate) fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for k in 0..4 {
            if k <= chunk.len() {
                out.push(B64[((n >> (18 - 6 * k)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Decodes standard base64. ASCII whitespace is ignored. Padding is optional only
/// when the data is not padded; a length of one character modulo four is invalid.
pub(crate) fn base64_decode(text: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let mut acc: u32 = 0;
    let mut bits = 0u32;
    let mut chars = 0usize;
    let mut padded = false;
    for c in text.bytes() {
        if c.is_ascii_whitespace() {
            continue;
        }
        chars += 1;
        if c == b'=' {
            padded = true;
            continue;
        }
        if padded {
            return Err(bad("base64 data continues after padding"));
        }
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(bad(format!("invalid base64 character {:?}", c as char))),
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    if chars % 4 == 1 || (padded && !chars.is_multiple_of(4)) {
        return Err(bad("base64 length is not a multiple of four"));
    }
    Ok(out)
}

/// A parsed XML element. Text is the concatenated character data directly inside it.
#[derive(Debug, Clone, Default)]
struct Element {
    name: String,
    attrs: Vec<(String, String)>,
    children: Vec<Element>,
    text: String,
}

impl Element {
    fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

/// Replaces the five predefined XML entities and numeric character references.
fn unescape(s: &str) -> Result<String> {
    if !s.contains('&') {
        return Ok(s.to_string());
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp..];
        let semi = after
            .find(';')
            .ok_or_else(|| bad("unterminated entity reference"))?;
        let name = &after[1..semi];
        let ch = match name {
            "lt" => '<',
            "gt" => '>',
            "amp" => '&',
            "quot" => '"',
            "apos" => '\'',
            _ => {
                let code = if let Some(hex) = name.strip_prefix("#x") {
                    u32::from_str_radix(hex, 16).ok()
                } else if let Some(dec) = name.strip_prefix('#') {
                    dec.parse::<u32>().ok()
                } else {
                    None
                };
                code.and_then(char::from_u32)
                    .ok_or_else(|| bad(format!("unknown entity &{name};")))?
            }
        };
        out.push(ch);
        rest = &after[semi + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

fn find_from(bytes: &[u8], from: usize, pat: &str) -> Result<usize> {
    let p = pat.as_bytes();
    bytes[from..]
        .windows(p.len())
        .position(|w| w == p)
        .map(|k| from + k + p.len())
        .ok_or_else(|| bad(format!("missing '{pat}'")))
}

/// Index of the `>` that closes the tag starting at `start`, skipping quoted values.
fn tag_end(bytes: &[u8], start: usize) -> Result<usize> {
    let mut quote: Option<u8> = None;
    for (k, &c) in bytes.iter().enumerate().skip(start) {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None => match c {
                b'"' | b'\'' => quote = Some(c),
                b'>' => return Ok(k),
                _ => {}
            },
        }
    }
    Err(bad("unterminated tag"))
}

/// Parses the inside of a start tag (`name attr="v" ...`), without `<`, `>` or a trailing `/`.
fn parse_tag(inner: &str) -> Result<(String, Vec<(String, String)>)> {
    let inner = inner.trim();
    let name_end = inner.find(char::is_whitespace).unwrap_or(inner.len());
    let name = inner[..name_end].to_string();
    if name.is_empty() {
        return Err(bad("empty tag name"));
    }
    let mut attrs = Vec::new();
    let mut rest = inner[name_end..].trim_start();
    while !rest.is_empty() {
        let eq = rest.find('=').ok_or_else(|| bad("attribute without '='"))?;
        let key = rest[..eq].trim().to_string();
        let after = rest[eq + 1..].trim_start();
        let quote = after
            .chars()
            .next()
            .filter(|&c| c == '"' || c == '\'')
            .ok_or_else(|| bad(format!("attribute {key} is not quoted")))?;
        let body = &after[1..];
        let close = body
            .find(quote)
            .ok_or_else(|| bad(format!("unterminated value for attribute {key}")))?;
        attrs.push((key, unescape(&body[..close])?));
        rest = body[close + 1..].trim_start();
    }
    Ok((name, attrs))
}

/// Parses an XML document into its root element.
fn parse_xml(src: &str) -> Result<Element> {
    let bytes = src.as_bytes();
    let mut stack: Vec<Element> = Vec::new();
    let mut root: Option<Element> = None;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if bytes[i..].starts_with(b"<?") {
                i = find_from(bytes, i, "?>")?;
            } else if bytes[i..].starts_with(b"<!--") {
                i = find_from(bytes, i, "-->")?;
            } else if bytes[i..].starts_with(b"<!") {
                i = find_from(bytes, i, ">")?;
            } else if bytes[i..].starts_with(b"</") {
                let end = tag_end(bytes, i)?;
                let name = src[i + 2..end].trim();
                let el = stack
                    .pop()
                    .ok_or_else(|| bad(format!("closing tag </{name}> has no open element")))?;
                if el.name != name {
                    return Err(bad(format!("<{}> closed by </{name}>", el.name)));
                }
                attach(el, &mut stack, &mut root)?;
                i = end + 1;
            } else {
                let end = tag_end(bytes, i)?;
                let self_closing = bytes[end - 1] == b'/';
                let body_end = if self_closing { end - 1 } else { end };
                let (name, attrs) = parse_tag(&src[i + 1..body_end])?;
                let el = Element {
                    name,
                    attrs,
                    ..Element::default()
                };
                if self_closing {
                    attach(el, &mut stack, &mut root)?;
                } else {
                    stack.push(el);
                }
                i = end + 1;
            }
        } else {
            let end = bytes[i..]
                .iter()
                .position(|&c| c == b'<')
                .map_or(bytes.len(), |k| i + k);
            let text = unescape(&src[i..end])?;
            match stack.last_mut() {
                Some(top) => top.text.push_str(&text),
                None if text.trim().is_empty() => {}
                None => return Err(bad("text outside the root element")),
            }
            i = end;
        }
    }
    if let Some(open) = stack.last() {
        return Err(bad(format!("element <{}> is never closed", open.name)));
    }
    root.ok_or_else(|| bad("document has no root element"))
}

fn attach(el: Element, stack: &mut [Element], root: &mut Option<Element>) -> Result<()> {
    if let Some(parent) = stack.last_mut() {
        parent.children.push(el);
    } else if root.is_some() {
        return Err(bad("document has more than one root element"));
    } else {
        *root = Some(el);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tetra() -> TriMesh {
        TriMesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        )
        .unwrap()
    }

    fn write(m: &TriMesh, enc: GiftiEncoding) -> String {
        let mut buf = Vec::new();
        write_gifti(m, enc, &mut buf).unwrap();
        String::from_utf8(buf).unwrap()
    }

    #[test]
    fn base64_matches_rfc4648_vectors() {
        let cases = [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ];
        for (plain, enc) in cases {
            assert_eq!(base64_encode(plain.as_bytes()), enc);
            assert_eq!(base64_decode(enc).unwrap(), plain.as_bytes());
        }
        // Whitespace inside the payload is ignored, as GIFTI writers may wrap lines.
        assert_eq!(base64_decode("Zm9v\n YmFy").unwrap(), b"foobar");
        // One-float check: 1.0f32 little-endian is 00 00 80 3f.
        assert_eq!(base64_encode(&1.0f32.to_le_bytes()), "AACAPw==");
    }

    #[test]
    fn ascii_round_trip_is_exact() {
        let m = tetra();
        let text = write(&m, GiftiEncoding::Ascii);
        assert!(text.contains("Intent=\"NIFTI_INTENT_POINTSET\""));
        assert!(text.contains("Intent=\"NIFTI_INTENT_TRIANGLE\""));
        let back = read_gifti(text.as_bytes()).unwrap();
        assert_eq!(back, m);
    }

    #[test]
    fn base64_round_trip_keeps_faces_and_float32_coordinates() {
        let m = TriMesh::new(
            vec![[0.1, -2.5, 3.25], [1e3 + 0.5, 0.0, -0.125], [0.3, 0.7, 1.9]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let text = write(&m, GiftiEncoding::Base64Binary);
        assert!(text.contains("Encoding=\"Base64Binary\""));
        let back = read_gifti(text.as_bytes()).unwrap();
        assert_eq!(back.faces, m.faces);
        for (a, b) in back.vertices.iter().zip(&m.vertices) {
            for k in 0..3 {
                // Float32 keeps about seven significant digits.
                assert!((a[k] - b[k]).abs() <= 1e-6 * b[k].abs().max(1.0));
            }
        }
    }

    #[test]
    fn big_endian_base64_is_read() {
        let mut pts = Vec::new();
        for c in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            pts.extend_from_slice(&c.to_be_bytes());
        }
        let mut tris = Vec::new();
        for c in [0i32, 1, 2] {
            tris.extend_from_slice(&c.to_be_bytes());
        }
        let xml = format!(
            "<GIFTI><DataArray Intent=\"NIFTI_INTENT_POINTSET\" DataType=\"NIFTI_TYPE_FLOAT32\" \
             ArrayIndexingOrder=\"RowMajorOrder\" Dimensionality=\"2\" Dim0=\"3\" Dim1=\"3\" \
             Encoding=\"Base64Binary\" Endian=\"BigEndian\"><Data>{}</Data></DataArray>\
             <DataArray Intent=\"NIFTI_INTENT_TRIANGLE\" DataType=\"NIFTI_TYPE_INT32\" \
             ArrayIndexingOrder=\"RowMajorOrder\" Dimensionality=\"2\" Dim0=\"1\" Dim1=\"3\" \
             Encoding=\"Base64Binary\" Endian=\"BigEndian\"><Data>{}</Data></DataArray></GIFTI>",
            base64_encode(&pts),
            base64_encode(&tris)
        );
        let m = read_gifti(xml.as_bytes()).unwrap();
        assert_eq!(m.vertices[1], [1.0, 0.0, 0.0]);
        assert_eq!(m.faces, vec![[0, 1, 2]]);
    }

    /// Builds a GIFTI document from raw parts, for the rejection tests.
    fn doc(points: &str, faces: &str) -> String {
        format!(
            "<?xml version=\"1.0\"?>\n<!-- test -->\n<GIFTI Version=\"1.0\">\
             <DataArray Intent=\"NIFTI_INTENT_POINTSET\" DataType=\"NIFTI_TYPE_FLOAT64\" \
             ArrayIndexingOrder=\"RowMajorOrder\" Dimensionality=\"2\" Dim0=\"3\" Dim1=\"3\" \
             Encoding=\"ASCII\"><Data>{points}</Data></DataArray>\
             <DataArray Intent=\"NIFTI_INTENT_TRIANGLE\" DataType=\"NIFTI_TYPE_INT32\" \
             ArrayIndexingOrder=\"RowMajorOrder\" Dimensionality=\"2\" Dim0=\"1\" Dim1=\"3\" \
             Encoding=\"ASCII\"><Data>{faces}</Data></DataArray></GIFTI>"
        )
    }

    const GOOD_POINTS: &str = "0 0 0  1 0 0  0 1 0";
    const GOOD_FACES: &str = "0 1 2";

    #[test]
    fn well_formed_ascii_document_is_accepted() {
        let m = read_gifti(doc(GOOD_POINTS, GOOD_FACES).as_bytes()).unwrap();
        assert_eq!(m.vertices.len(), 3);
        assert_eq!(m.faces, vec![[0, 1, 2]]);
    }

    #[test]
    fn truncated_and_mismatched_xml_is_rejected() {
        let good = doc(GOOD_POINTS, GOOD_FACES);
        assert!(matches!(
            read_gifti(&good.as_bytes()[..good.len() - 10]),
            Err(Error::Parse(_))
        ));
        let mismatched = good.replace("</DataArray></GIFTI>", "</Data></GIFTI>");
        assert!(matches!(
            read_gifti(mismatched.as_bytes()),
            Err(Error::Parse(_))
        ));
        assert!(read_gifti("<GIFTI><Data>".as_bytes()).is_err());
    }

    #[test]
    fn wrong_root_and_missing_triangle_array_are_rejected() {
        let wrong_root = doc(GOOD_POINTS, GOOD_FACES).replace("<GIFTI ", "<OTHER ");
        assert!(read_gifti(wrong_root.as_bytes()).is_err());
        let no_tris =
            "<GIFTI><DataArray Intent=\"NIFTI_INTENT_POINTSET\" DataType=\"NIFTI_TYPE_FLOAT64\" \
             ArrayIndexingOrder=\"RowMajorOrder\" Dimensionality=\"2\" Dim0=\"3\" Dim1=\"3\" \
             Encoding=\"ASCII\"><Data>0 0 0 1 0 0 0 1 0</Data></DataArray></GIFTI>";
        assert!(matches!(
            read_gifti(no_tris.as_bytes()),
            Err(Error::Parse(msg)) if msg.contains("TRIANGLE")
        ));
    }

    #[test]
    fn size_mismatch_and_bad_numbers_are_rejected() {
        // Too few coordinates for Dim0 x Dim1.
        assert!(read_gifti(doc("0 0 0 1 0 0", GOOD_FACES).as_bytes()).is_err());
        assert!(read_gifti(doc("0 0 0 1 0 0 0 x 0", GOOD_FACES).as_bytes()).is_err());
        // Dim1 must be 3 for points.
        let wrong_dim = doc(GOOD_POINTS, GOOD_FACES).replacen("Dim1=\"3\"", "Dim1=\"2\"", 1);
        assert!(read_gifti(wrong_dim.as_bytes()).is_err());
    }

    #[test]
    fn unsupported_encodings_and_orders_are_rejected() {
        let gz = doc(GOOD_POINTS, GOOD_FACES).replacen(
            "Encoding=\"ASCII\"",
            "Encoding=\"GZipBase64Binary\"",
            1,
        );
        assert!(read_gifti(gz.as_bytes()).is_err());
        let col = doc(GOOD_POINTS, GOOD_FACES).replacen("RowMajorOrder", "ColumnMajorOrder", 1);
        assert!(read_gifti(col.as_bytes()).is_err());
    }

    #[test]
    fn bad_base64_is_rejected() {
        let make = |payload: &str| {
            format!(
                "<GIFTI><DataArray Intent=\"NIFTI_INTENT_POINTSET\" DataType=\"NIFTI_TYPE_FLOAT32\" \
                 ArrayIndexingOrder=\"RowMajorOrder\" Dimensionality=\"2\" Dim0=\"1\" Dim1=\"3\" \
                 Encoding=\"Base64Binary\" Endian=\"LittleEndian\"><Data>{payload}</Data></DataArray>\
                 <DataArray Intent=\"NIFTI_INTENT_TRIANGLE\" DataType=\"NIFTI_TYPE_INT32\" \
                 ArrayIndexingOrder=\"RowMajorOrder\" Dimensionality=\"2\" Dim0=\"1\" Dim1=\"3\" \
                 Encoding=\"ASCII\"><Data>0 0 0</Data></DataArray></GIFTI>"
            )
        };
        // Invalid character.
        assert!(read_gifti(make("AAC!Pw==").as_bytes()).is_err());
        // Length one modulo four.
        assert!(read_gifti(make("AACAP").as_bytes()).is_err());
        // Eight bytes decode cleanly, but a 1 x 3 float32 array needs twelve.
        assert!(read_gifti(make("AAAAAAAAAA==").as_bytes()).is_err());
    }

    #[test]
    fn out_of_range_face_index_is_rejected() {
        let bad_face = doc(GOOD_POINTS, "0 1 7");
        assert!(matches!(
            read_gifti(bad_face.as_bytes()),
            Err(Error::IndexOutOfRange { .. })
        ));
        let fractional = doc(GOOD_POINTS, "0 1 2.5");
        assert!(read_gifti(fractional.as_bytes()).is_err());
    }
}
