//! Mesh file formats: OBJ (read and write), PLY (read ASCII or binary; write
//! ASCII or little-endian binary), STL (read ASCII or binary; write ASCII or
//! binary).
//!
//! FreeSurfer binary triangle surfaces (read and write). GIFTI surfaces are in
//! [`read_gifti`](crate::read_gifti) and [`write_gifti`](crate::write_gifti).

use std::collections::BTreeMap;
use std::io::{BufRead, Read, Write};

use crate::{Error, Point, Result, TriMesh};

fn bad(msg: impl Into<String>) -> Error {
    Error::Parse(msg.into())
}

/// Writes the mesh as Wavefront OBJ (1-based indices).
pub fn write_obj(mesh: &TriMesh, mut w: impl Write) -> Result<()> {
    for v in &mesh.vertices {
        writeln!(w, "v {} {} {}", v[0], v[1], v[2])?;
    }
    for f in &mesh.faces {
        writeln!(w, "f {} {} {}", f[0] + 1, f[1] + 1, f[2] + 1)?;
    }
    Ok(())
}

/// Reads a Wavefront OBJ file. Only `v` and `f` records are used.
///
/// Face entries may carry texture or normal indices (`1/2/3`). Polygons with
/// more than three vertices are fan-triangulated. Negative indices count back
/// from the end, as the OBJ format specifies.
pub fn read_obj(r: impl BufRead) -> Result<TriMesh> {
    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    for (line_no, line) in r.lines().enumerate() {
        let line = line?;
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("v") => {
                let coords: Vec<f64> = parts
                    .take(3)
                    .map(str::parse::<f64>)
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|_| Error::Parse(format!("line {}: bad vertex", line_no + 1)))?;
                if coords.len() != 3 {
                    return Err(Error::Parse(format!(
                        "line {}: vertex needs 3 values",
                        line_no + 1
                    )));
                }
                vertices.push([coords[0], coords[1], coords[2]]);
            }
            Some("f") => {
                let mut idx: Vec<u32> = Vec::new();
                for token in parts {
                    let first = token.split('/').next().unwrap_or("");
                    let i: i64 = first.parse().map_err(|_| {
                        Error::Parse(format!("line {}: bad face index", line_no + 1))
                    })?;
                    let n = vertices.len() as i64;
                    let zero_based = if i > 0 { i - 1 } else { n + i };
                    if zero_based < 0 || zero_based >= n {
                        return Err(Error::Parse(format!(
                            "line {}: face index out of range",
                            line_no + 1
                        )));
                    }
                    idx.push(zero_based as u32);
                }
                if idx.len() < 3 {
                    return Err(Error::Parse(format!(
                        "line {}: face needs 3 vertices",
                        line_no + 1
                    )));
                }
                for k in 1..idx.len() - 1 {
                    faces.push([idx[0], idx[k], idx[k + 1]]);
                }
            }
            _ => {}
        }
    }
    TriMesh::new(vertices, faces)
}

/// Writes the mesh as an ASCII PLY file with `vertex` and `face` elements.
pub fn write_ply_ascii(mesh: &TriMesh, mut w: impl Write) -> Result<()> {
    writeln!(w, "ply")?;
    writeln!(w, "format ascii 1.0")?;
    writeln!(w, "comment written by tpt-imaging")?;
    writeln!(w, "element vertex {}", mesh.vertices.len())?;
    writeln!(w, "property double x")?;
    writeln!(w, "property double y")?;
    writeln!(w, "property double z")?;
    writeln!(w, "element face {}", mesh.faces.len())?;
    writeln!(w, "property list uchar int vertex_indices")?;
    writeln!(w, "end_header")?;
    for v in &mesh.vertices {
        writeln!(w, "{} {} {}", v[0], v[1], v[2])?;
    }
    for f in &mesh.faces {
        writeln!(w, "3 {} {} {}", f[0], f[1], f[2])?;
    }
    Ok(())
}

/// Writes the mesh as ASCII STL with per-face normals.
pub fn write_stl_ascii(mesh: &TriMesh, name: &str, mut w: impl Write) -> Result<()> {
    writeln!(w, "solid {name}")?;
    let normals = mesh.face_normals();
    for (f, n) in mesh.faces.iter().zip(normals) {
        writeln!(w, "  facet normal {} {} {}", n[0], n[1], n[2])?;
        writeln!(w, "    outer loop")?;
        for &i in f {
            let v = mesh.vertices[i as usize];
            writeln!(w, "      vertex {} {} {}", v[0], v[1], v[2])?;
        }
        writeln!(w, "    endloop")?;
        writeln!(w, "  endfacet")?;
    }
    writeln!(w, "endsolid {name}")?;
    Ok(())
}

/// Writes the mesh as binary STL: an 80-byte header, the face count, then 50 bytes per face.
///
/// The format stores 32-bit floats, so coordinates are rounded to `f32`.
pub fn write_stl_binary(mesh: &TriMesh, name: &str, mut w: impl Write) -> Result<()> {
    let mut header = [0u8; 80];
    let text = format!("binary STL {name}");
    let n = text.len().min(80);
    header[..n].copy_from_slice(&text.as_bytes()[..n]);
    w.write_all(&header)?;
    let count = u32::try_from(mesh.faces.len()).map_err(|_| bad("too many faces for STL"))?;
    w.write_all(&count.to_le_bytes())?;
    for (f, normal) in mesh.faces.iter().zip(mesh.face_normals()) {
        for c in normal {
            w.write_all(&(c as f32).to_le_bytes())?;
        }
        for &i in f {
            for c in mesh.vertices[i as usize] {
                w.write_all(&(c as f32).to_le_bytes())?;
            }
        }
        w.write_all(&[0u8, 0])?;
    }
    Ok(())
}

/// Reads an STL file, either ASCII or binary, and welds shared vertices.
///
/// STL stores each triangle's corners separately. Corners with identical
/// coordinates become one vertex. A file is binary when its length is exactly
/// `84 + 50 * n` bytes, where `n` is the face count in its header; otherwise it
/// is parsed as ASCII.
pub fn read_stl(mut r: impl Read) -> Result<TriMesh> {
    let mut bytes = Vec::new();
    r.read_to_end(&mut bytes)?;
    let triangles = if is_binary_stl(&bytes) {
        parse_binary_stl(&bytes)
    } else {
        parse_ascii_stl(&bytes)?
    };
    weld(triangles)
}

fn is_binary_stl(bytes: &[u8]) -> bool {
    if bytes.len() < 84 {
        return false;
    }
    let n = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    bytes.len() == 84 + 50 * n
}

fn parse_binary_stl(bytes: &[u8]) -> Vec<[Point; 3]> {
    let f = |o: usize| {
        f64::from(f32::from_le_bytes([
            bytes[o],
            bytes[o + 1],
            bytes[o + 2],
            bytes[o + 3],
        ]))
    };
    let point = |o: usize| [f(o), f(o + 4), f(o + 8)];
    let n = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    (0..n)
        .map(|k| {
            let base = 84 + 50 * k + 12; // skip the stored normal
            [point(base), point(base + 12), point(base + 24)]
        })
        .collect()
}

fn parse_ascii_stl(bytes: &[u8]) -> Result<Vec<[Point; 3]>> {
    let text =
        std::str::from_utf8(bytes).map_err(|_| bad("STL is neither binary nor UTF-8 text"))?;
    let mut triangles = Vec::new();
    let mut pending: Vec<Point> = Vec::with_capacity(3);
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        if parts.next() != Some("vertex") {
            continue;
        }
        let coords: Vec<f64> = parts
            .map(str::parse::<f64>)
            .collect::<std::result::Result<_, _>>()
            .map_err(|_| bad("bad STL vertex"))?;
        if coords.len() != 3 {
            return Err(bad("STL vertex needs 3 values"));
        }
        pending.push([coords[0], coords[1], coords[2]]);
        if pending.len() == 3 {
            triangles.push([pending[0], pending[1], pending[2]]);
            pending.clear();
        }
    }
    if !pending.is_empty() {
        return Err(bad("STL ends in the middle of a facet"));
    }
    Ok(triangles)
}

/// Builds an indexed mesh from triangle corners, merging identical points.
fn weld(triangles: Vec<[Point; 3]>) -> Result<TriMesh> {
    let mut index: BTreeMap<[u64; 3], u32> = BTreeMap::new();
    let mut vertices: Vec<Point> = Vec::new();
    let mut faces = Vec::with_capacity(triangles.len());
    for tri in triangles {
        let mut face = [0u32; 3];
        for (k, p) in tri.iter().enumerate() {
            // Adding 0.0 turns -0.0 into 0.0 so both map to one key.
            let key = [
                (p[0] + 0.0).to_bits(),
                (p[1] + 0.0).to_bits(),
                (p[2] + 0.0).to_bits(),
            ];
            face[k] = *index.entry(key).or_insert_with(|| {
                vertices.push(*p);
                (vertices.len() - 1) as u32
            });
        }
        faces.push(face);
    }
    TriMesh::new(vertices, faces)
}

/// Writes the mesh as a little-endian binary PLY file with `double` vertex
/// coordinates and `uchar`/`int` face index lists.
pub fn write_ply_binary(mesh: &TriMesh, mut w: impl Write) -> Result<()> {
    let count = |n: usize| u32::try_from(n).map_err(|_| bad("too many elements for PLY"));
    writeln!(w, "ply")?;
    writeln!(w, "format binary_little_endian 1.0")?;
    writeln!(w, "comment written by tpt-imaging")?;
    writeln!(w, "element vertex {}", count(mesh.vertices.len())?)?;
    writeln!(w, "property double x")?;
    writeln!(w, "property double y")?;
    writeln!(w, "property double z")?;
    writeln!(w, "element face {}", count(mesh.faces.len())?)?;
    writeln!(w, "property list uchar int vertex_indices")?;
    writeln!(w, "end_header")?;
    for v in &mesh.vertices {
        for c in v {
            w.write_all(&c.to_le_bytes())?;
        }
    }
    for f in &mesh.faces {
        w.write_all(&[3u8])?;
        for &i in f {
            w.write_all(&(i as i32).to_le_bytes())?;
        }
    }
    Ok(())
}

/// Scalar type of a PLY property.
#[derive(Clone, Copy)]
enum PlyType {
    Int8,
    Uint8,
    Int16,
    Uint16,
    Int32,
    Uint32,
    Float32,
    Float64,
}

impl PlyType {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "char" | "int8" => PlyType::Int8,
            "uchar" | "uint8" => PlyType::Uint8,
            "short" | "int16" => PlyType::Int16,
            "ushort" | "uint16" => PlyType::Uint16,
            "int" | "int32" => PlyType::Int32,
            "uint" | "uint32" => PlyType::Uint32,
            "float" | "float32" => PlyType::Float32,
            "double" | "float64" => PlyType::Float64,
            other => return Err(bad(format!("unknown PLY type {other}"))),
        })
    }

    fn size(self) -> usize {
        match self {
            PlyType::Int8 | PlyType::Uint8 => 1,
            PlyType::Int16 | PlyType::Uint16 => 2,
            PlyType::Int32 | PlyType::Uint32 | PlyType::Float32 => 4,
            PlyType::Float64 => 8,
        }
    }
}

/// One PLY property: a scalar, or a list with a count type and an item type.
enum PlyProperty {
    Scalar {
        name: String,
        ty: PlyType,
    },
    List {
        name: String,
        count: PlyType,
        item: PlyType,
    },
}

impl PlyProperty {
    fn name(&self) -> &str {
        match self {
            PlyProperty::Scalar { name, .. } | PlyProperty::List { name, .. } => name,
        }
    }
}

/// One PLY element: name, row count and its properties.
struct PlyElement {
    name: String,
    count: usize,
    props: Vec<PlyProperty>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlyFormat {
    Ascii,
    BinaryLittle,
    BinaryBig,
}

/// Source of PLY values: whitespace-separated text or packed binary.
enum PlyBody<'a> {
    Ascii(std::str::SplitAsciiWhitespace<'a>),
    Binary {
        data: &'a [u8],
        pos: usize,
        big_endian: bool,
    },
}

impl PlyBody<'_> {
    fn value(&mut self, ty: PlyType) -> Result<f64> {
        match self {
            PlyBody::Ascii(tokens) => {
                let t = tokens.next().ok_or_else(|| bad("PLY body ends early"))?;
                t.parse::<f64>().map_err(|_| bad("bad PLY value"))
            }
            PlyBody::Binary {
                data,
                pos,
                big_endian,
            } => {
                let end = *pos + ty.size();
                let s = data
                    .get(*pos..end)
                    .ok_or_else(|| bad("PLY body ends early"))?;
                *pos = end;
                // Gather the bytes little-endian so `from_le_bytes` applies.
                let mut b = [0u8; 8];
                b[..s.len()].copy_from_slice(s);
                if *big_endian {
                    b[..s.len()].reverse();
                }
                Ok(match ty {
                    PlyType::Int8 => f64::from(b[0] as i8),
                    PlyType::Uint8 => f64::from(b[0]),
                    PlyType::Int16 => f64::from(i16::from_le_bytes([b[0], b[1]])),
                    PlyType::Uint16 => f64::from(u16::from_le_bytes([b[0], b[1]])),
                    PlyType::Int32 => f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                    PlyType::Uint32 => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                    PlyType::Float32 => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                    PlyType::Float64 => f64::from_le_bytes(b),
                })
            }
        }
    }
}

/// Parses the PLY header. Returns the format, the elements, and the byte
/// offset where the body starts.
fn parse_ply_header(bytes: &[u8]) -> Result<(PlyFormat, Vec<PlyElement>, usize)> {
    let mut pos = 0;
    let mut lines: Vec<String> = Vec::new();
    loop {
        let rest = &bytes[pos..];
        let nl = rest
            .iter()
            .position(|&b| b == b'\n')
            .ok_or_else(|| bad("PLY header has no end_header"))?;
        let line = std::str::from_utf8(&rest[..nl])
            .map_err(|_| bad("PLY header is not text"))?
            .trim()
            .to_string();
        pos += nl + 1;
        let done = line == "end_header";
        lines.push(line);
        if done {
            break;
        }
    }
    if lines.first().map(String::as_str) != Some("ply") {
        return Err(bad("not a PLY file"));
    }

    let mut format = None;
    let mut elements: Vec<PlyElement> = Vec::new();
    for line in &lines[1..] {
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["format", "ascii", ..] => format = Some(PlyFormat::Ascii),
            ["format", "binary_little_endian", ..] => format = Some(PlyFormat::BinaryLittle),
            ["format", "binary_big_endian", ..] => format = Some(PlyFormat::BinaryBig),
            ["element", name, count] => {
                let count = count.parse().map_err(|_| bad("bad PLY element count"))?;
                elements.push(PlyElement {
                    name: (*name).to_string(),
                    count,
                    props: Vec::new(),
                });
            }
            ["property", "list", ct, it, name] => {
                let el = elements
                    .last_mut()
                    .ok_or_else(|| bad("PLY property before element"))?;
                el.props.push(PlyProperty::List {
                    name: (*name).to_string(),
                    count: PlyType::parse(ct)?,
                    item: PlyType::parse(it)?,
                });
            }
            ["property", ty, name] => {
                let el = elements
                    .last_mut()
                    .ok_or_else(|| bad("PLY property before element"))?;
                el.props.push(PlyProperty::Scalar {
                    name: (*name).to_string(),
                    ty: PlyType::parse(ty)?,
                });
            }
            _ => {}
        }
    }
    let format = format.ok_or_else(|| bad("PLY format line is missing or unknown"))?;
    Ok((format, elements, pos))
}

/// Reads one row of an element: one value list per property, in header order.
fn read_ply_row(body: &mut PlyBody, props: &[PlyProperty]) -> Result<Vec<Vec<f64>>> {
    props
        .iter()
        .map(|prop| match prop {
            PlyProperty::Scalar { ty, .. } => Ok(vec![body.value(*ty)?]),
            PlyProperty::List { count, item, .. } => {
                let n = body.value(*count)?;
                if !(0.0..=1e7).contains(&n) {
                    return Err(bad("bad PLY list length"));
                }
                (0..n as usize).map(|_| body.value(*item)).collect()
            }
        })
        .collect()
}

/// Position of the named property in an element, if present.
fn ply_position(props: &[PlyProperty], name: &str) -> Option<usize> {
    props.iter().position(|p| p.name() == name)
}

/// Reads an ASCII or binary PLY file (little- or big-endian) with a `vertex`
/// element holding `x`, `y`, `z` and a `face` element with a `vertex_indices`
/// list. Other properties are read and ignored. Polygons are fan-triangulated.
pub fn read_ply(mut r: impl Read) -> Result<TriMesh> {
    let mut bytes = Vec::new();
    r.read_to_end(&mut bytes)?;
    let (format, elements, body_start) = parse_ply_header(&bytes)?;
    let mut body = match format {
        PlyFormat::Ascii => {
            let text = std::str::from_utf8(&bytes[body_start..])
                .map_err(|_| bad("ASCII PLY body is not text"))?;
            PlyBody::Ascii(text.split_ascii_whitespace())
        }
        PlyFormat::BinaryLittle | PlyFormat::BinaryBig => PlyBody::Binary {
            data: &bytes[body_start..],
            pos: 0,
            big_endian: format == PlyFormat::BinaryBig,
        },
    };

    let mut vertices: Vec<Point> = Vec::new();
    let mut faces: Vec<[u32; 3]> = Vec::new();
    for el in &elements {
        for _ in 0..el.count {
            let row = read_ply_row(&mut body, &el.props)?;
            match el.name.as_str() {
                "vertex" => vertices.push(ply_vertex(&el.props, &row)?),
                "face" => ply_triangulate(&el.props, &row, &mut faces)?,
                _ => {}
            }
        }
    }
    TriMesh::new(vertices, faces)
}

/// The `x`, `y`, `z` position of one vertex row.
fn ply_vertex(props: &[PlyProperty], row: &[Vec<f64>]) -> Result<Point> {
    let axis = |name: &str| {
        ply_position(props, name)
            .map(|i| row[i][0])
            .ok_or_else(|| bad(format!("PLY vertex has no {name}")))
    };
    Ok([axis("x")?, axis("y")?, axis("z")?])
}

/// Appends the fan triangulation of one face row to `faces`.
fn ply_triangulate(
    props: &[PlyProperty],
    row: &[Vec<f64>],
    faces: &mut Vec<[u32; 3]>,
) -> Result<()> {
    let pos = ply_position(props, "vertex_indices")
        .or_else(|| ply_position(props, "vertex_index"))
        .ok_or_else(|| bad("PLY face has no vertex_indices"))?;
    let idx: Vec<u32> = row[pos]
        .iter()
        .map(|&v| {
            if v >= 0.0 && v.fract() == 0.0 && v <= f64::from(u32::MAX) {
                Ok(v as u32)
            } else {
                Err(bad("bad PLY face index"))
            }
        })
        .collect::<Result<_>>()?;
    if idx.len() < 3 {
        return Err(bad("PLY face needs at least 3 indices"));
    }
    for k in 1..idx.len() - 1 {
        faces.push([idx[0], idx[k], idx[k + 1]]);
    }
    Ok(())
}

/// Magic number that opens a FreeSurfer triangle surface file (0xFFFFFE, big-endian).
const FREESURFER_MAGIC: [u8; 3] = [0xFF, 0xFF, 0xFE];

/// Writes a FreeSurfer binary triangle surface.
///
/// The header is the magic number, a one-line `comment`, a blank line, then the
/// vertex and face counts as big-endian `i32`. Vertices follow as big-endian
/// `f32` triples and faces as big-endian `i32` triples. Coordinates are rounded
/// to single precision, as the format stores them that way.
pub fn write_freesurfer(mesh: &TriMesh, comment: &str, mut w: impl Write) -> Result<()> {
    if comment.contains('\n') {
        return Err(Error::Invalid("FreeSurfer comment must be one line".into()));
    }
    let nv = i32::try_from(mesh.vertices.len())
        .map_err(|_| Error::Invalid("too many vertices for FreeSurfer".into()))?;
    let nf = i32::try_from(mesh.faces.len())
        .map_err(|_| Error::Invalid("too many faces for FreeSurfer".into()))?;
    w.write_all(&FREESURFER_MAGIC)?;
    w.write_all(comment.as_bytes())?;
    w.write_all(b"\n\n")?;
    w.write_all(&nv.to_be_bytes())?;
    w.write_all(&nf.to_be_bytes())?;
    for v in &mesh.vertices {
        for &c in v {
            w.write_all(&(c as f32).to_be_bytes())?;
        }
    }
    for f in &mesh.faces {
        for &i in f {
            let i = i32::try_from(i).map_err(|_| Error::Invalid("face index too large".into()))?;
            w.write_all(&i.to_be_bytes())?;
        }
    }
    Ok(())
}

/// Reads a FreeSurfer binary triangle surface, as written by [`write_freesurfer`].
///
/// Returns [`Error::Parse`] for a bad magic number, a missing comment terminator,
/// negative counts, or truncated data. Face indices are checked by [`TriMesh::new`].
pub fn read_freesurfer(mut r: impl Read) -> Result<TriMesh> {
    let mut bytes = Vec::new();
    r.read_to_end(&mut bytes)?;
    if bytes.len() < 3 || bytes[..3] != FREESURFER_MAGIC {
        return Err(bad("not a FreeSurfer triangle file (bad magic number)"));
    }
    let mut pos = 3;
    let blank = bytes[pos..]
        .windows(2)
        .position(|w| w == b"\n\n")
        .ok_or_else(|| bad("FreeSurfer comment is not terminated by a blank line"))?;
    pos += blank + 2;

    let nv = i32::from_be_bytes(take(&bytes, &mut pos, 4)?.try_into().expect("4 bytes"));
    let nf = i32::from_be_bytes(take(&bytes, &mut pos, 4)?.try_into().expect("4 bytes"));
    if nv < 0 || nf < 0 {
        return Err(bad("FreeSurfer counts must be non-negative"));
    }
    let (nv, nf) = (nv as usize, nf as usize);

    let mut vertices: Vec<Point> = Vec::with_capacity(nv);
    for _ in 0..nv {
        let b = take(&bytes, &mut pos, 12)?;
        let f = |k: usize| {
            f64::from(f32::from_be_bytes(
                b[4 * k..4 * k + 4].try_into().expect("4 bytes"),
            ))
        };
        vertices.push([f(0), f(1), f(2)]);
    }
    let mut faces = Vec::with_capacity(nf);
    for _ in 0..nf {
        let b = take(&bytes, &mut pos, 12)?;
        let mut tri = [0u32; 3];
        for (k, slot) in tri.iter_mut().enumerate() {
            let i = i32::from_be_bytes(b[4 * k..4 * k + 4].try_into().expect("4 bytes"));
            *slot = u32::try_from(i).map_err(|_| bad("negative FreeSurfer face index"))?;
        }
        faces.push(tri);
    }
    TriMesh::new(vertices, faces)
}

/// Takes the next `n` bytes at `*pos`, advancing the cursor.
fn take<'a>(bytes: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8]> {
    let slice = bytes
        .get(*pos..*pos + n)
        .ok_or_else(|| bad("FreeSurfer file is truncated"))?;
    *pos += n;
    Ok(slice)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri() -> TriMesh {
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

    #[test]
    fn obj_round_trip() {
        let m = tri();
        let mut buf = Vec::new();
        write_obj(&m, &mut buf).unwrap();
        let back = read_obj(&buf[..]).unwrap();
        assert_eq!(back, m);
    }

    #[test]
    fn obj_reads_texture_indices_and_quads() {
        let text = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nf 1/1 2/1 3/1 4/1\nf -4 -3 -2\n";
        let m = read_obj(text.as_bytes()).unwrap();
        assert_eq!(m.faces.len(), 3); // quad -> 2 triangles, plus one more
        assert_eq!(m.faces[0], [0, 1, 2]);
        assert_eq!(m.faces[2], [0, 1, 2]);
    }

    #[test]
    fn ply_and_stl_have_expected_counts() {
        let m = tri();
        let mut ply = Vec::new();
        write_ply_ascii(&m, &mut ply).unwrap();
        let text = String::from_utf8(ply).unwrap();
        assert!(text.contains("element vertex 4"));
        assert!(text.contains("element face 4"));

        let mut stl = Vec::new();
        write_stl_ascii(&m, "t", &mut stl).unwrap();
        let text = String::from_utf8(stl).unwrap();
        assert_eq!(text.matches("facet normal").count(), 4);
    }

    #[test]
    fn binary_stl_round_trips_through_welding() {
        let m = tri();
        let mut buf = Vec::new();
        write_stl_binary(&m, "t", &mut buf).unwrap();
        assert_eq!(buf.len(), 84 + 50 * 4);
        let back = read_stl(&buf[..]).unwrap();
        assert_eq!(back.vertices.len(), 4);
        assert_eq!(back.faces.len(), 4);
        assert!((back.signed_volume() - m.signed_volume()).abs() < 1e-6);
    }

    #[test]
    fn ascii_stl_round_trips_through_welding() {
        let m = tri();
        let mut buf = Vec::new();
        write_stl_ascii(&m, "t", &mut buf).unwrap();
        let back = read_stl(&buf[..]).unwrap();
        assert_eq!(back.vertices.len(), 4);
        assert!((back.area() - m.area()).abs() < 1e-9);
    }

    #[test]
    fn ply_round_trip() {
        let m = tri();
        let mut buf = Vec::new();
        write_ply_ascii(&m, &mut buf).unwrap();
        let back = read_ply(&buf[..]).unwrap();
        assert_eq!(back, m);
    }

    #[test]
    fn ply_reads_extra_vertex_properties_and_quads() {
        let text = "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0 255\n1 0 0 0\n1 1 0 0\n0 1 0 0\n4 0 1 2 3\n";
        let m = read_ply(text.as_bytes()).unwrap();
        assert_eq!(m.vertices.len(), 4);
        assert_eq!(m.faces.len(), 2);
    }

    #[test]
    fn binary_ply_round_trips() {
        let m = tri();
        let mut buf = Vec::new();
        write_ply_binary(&m, &mut buf).unwrap();
        assert!(buf.starts_with(b"ply\nformat binary_little_endian 1.0\n"));
        let back = read_ply(&buf[..]).unwrap();
        assert_eq!(back, m);
    }

    #[test]
    fn big_endian_binary_ply_with_mixed_types_is_read() {
        // One vertex row per corner: x, y, z as float, plus an unused short property.
        let mut bytes = b"ply\nformat binary_big_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nproperty short tag\nelement face 1\nproperty list uchar uint vertex_indices\nend_header\n".to_vec();
        for (x, y) in [(0.0f32, 0.0f32), (1.0, 0.0), (0.0, 1.0)] {
            bytes.extend_from_slice(&x.to_be_bytes());
            bytes.extend_from_slice(&y.to_be_bytes());
            bytes.extend_from_slice(&0.0f32.to_be_bytes());
            bytes.extend_from_slice(&7i16.to_be_bytes());
        }
        bytes.push(3);
        for i in [0u32, 1, 2] {
            bytes.extend_from_slice(&i.to_be_bytes());
        }
        let m = read_ply(&bytes[..]).unwrap();
        assert_eq!(
            m.vertices,
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        );
        assert_eq!(m.faces, vec![[0, 1, 2]]);
    }

    #[test]
    fn truncated_binary_ply_is_an_error() {
        let m = tri();
        let mut buf = Vec::new();
        write_ply_binary(&m, &mut buf).unwrap();
        buf.truncate(buf.len() - 3);
        assert!(read_ply(&buf[..]).is_err());
    }
}

#[cfg(test)]
mod freesurfer_tests {
    use super::*;

    fn quad_pair() -> TriMesh {
        TriMesh::new(
            vec![
                [0.5, -3.25, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 2.5],
                [1.5, 1.5, -1.0],
            ],
            vec![[0, 1, 2], [1, 3, 2]],
        )
        .unwrap()
    }

    #[test]
    fn freesurfer_round_trip() {
        let m = quad_pair();
        let mut buf = Vec::new();
        write_freesurfer(&m, "created by test", &mut buf).unwrap();
        assert_eq!(&buf[..3], &[0xFF, 0xFF, 0xFE]);
        assert_eq!(&buf[3..3 + 16], b"created by test\n");
        let back = read_freesurfer(buf.as_slice()).unwrap();
        assert_eq!(back, m);
    }

    #[test]
    fn freesurfer_header_layout_is_big_endian() {
        let m = quad_pair();
        let mut buf = Vec::new();
        write_freesurfer(&m, "x", &mut buf).unwrap();
        // Magic (3) + "x" (1) + blank line (2) puts the counts at offset 6.
        assert_eq!(&buf[6..10], &4i32.to_be_bytes());
        assert_eq!(&buf[10..14], &2i32.to_be_bytes());
        // First vertex x = 0.5 as big-endian f32.
        assert_eq!(&buf[14..18], &0.5f32.to_be_bytes());
    }

    #[test]
    fn freesurfer_rejects_bad_magic() {
        let err = read_freesurfer(&[0u8, 1, 2, 3, 4][..]).unwrap_err();
        assert!(matches!(err, Error::Parse(_)));
    }

    #[test]
    fn freesurfer_rejects_unterminated_comment_and_truncation() {
        let err = read_freesurfer(&[0xFF, 0xFF, 0xFE, b'a', b'b'][..]).unwrap_err();
        assert!(matches!(err, Error::Parse(_)));

        let m = quad_pair();
        let mut buf = Vec::new();
        write_freesurfer(&m, "c", &mut buf).unwrap();
        buf.truncate(buf.len() - 1);
        assert!(matches!(
            read_freesurfer(buf.as_slice()),
            Err(Error::Parse(_))
        ));
    }

    #[test]
    fn freesurfer_rejects_out_of_range_face_index() {
        let mut buf = vec![0xFF, 0xFF, 0xFE];
        buf.extend_from_slice(b"c\n\n");
        buf.extend_from_slice(&1i32.to_be_bytes());
        buf.extend_from_slice(&1i32.to_be_bytes());
        buf.extend_from_slice(&[0u8; 12]);
        buf.extend_from_slice(&[0u8, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2]);
        assert!(matches!(
            read_freesurfer(buf.as_slice()),
            Err(Error::IndexOutOfRange { .. })
        ));
    }

    #[test]
    fn freesurfer_write_rejects_multiline_comment() {
        let mut buf = Vec::new();
        assert!(write_freesurfer(&quad_pair(), "a\nb", &mut buf).is_err());
    }
}
