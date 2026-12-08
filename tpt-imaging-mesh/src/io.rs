//! Mesh file formats: OBJ (read and write), ASCII PLY and ASCII STL (write).
//!
//! These are text formats for interchange and inspection. Binary STL and PLY,
//! FreeSurfer surfaces, and GIFTI are not implemented yet.

use std::io::{BufRead, Write};

use crate::{Error, Result, TriMesh};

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
}
