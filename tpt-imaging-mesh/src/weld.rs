//! Vertex welding for isosurface extraction, done one z-slab at a time.
//!
//! Each slab of cubes is welded into its own [`Slab`], in parallel when the
//! `rayon` feature is enabled. The slabs are then merged in z order by
//! [`merge`]. The merge gives each global vertex the index that a single serial
//! welder would have given it, so the output does not depend on the thread
//! layout, and it is the same with and without the feature.

use std::collections::HashMap;

use crate::Point;

/// Global identifier of a grid edge: the two corner indices, lower first.
pub(crate) type EdgeKey = (usize, usize);

/// The welded output of one slab. Vertices are in first-encounter order within the slab.
#[derive(Default)]
pub(crate) struct Slab {
    ids: HashMap<EdgeKey, u32>,
    keys: Vec<EdgeKey>,
    points: Vec<Point>,
    faces: Vec<[u32; 3]>,
}

impl Slab {
    /// Returns the local vertex for the grid edge `key`, computing its position on first use.
    pub(crate) fn vertex(&mut self, key: EdgeKey, position: impl FnOnce() -> Point) -> u32 {
        if let Some(&v) = self.ids.get(&key) {
            return v;
        }
        let index = self.points.len() as u32;
        self.points.push(position());
        self.keys.push(key);
        self.ids.insert(key, index);
        index
    }

    /// Position of a local vertex.
    pub(crate) fn point(&self, v: u32) -> Point {
        self.points[v as usize]
    }

    /// Appends a face given in local vertex indices.
    pub(crate) fn push_face(&mut self, face: [u32; 3]) {
        self.faces.push(face);
    }
}

/// Merges slabs in order into one indexed mesh, returning its vertices and faces.
///
/// A vertex keeps the index of its first appearance in slab order, which is the
/// index a serial welder would assign.
pub(crate) fn merge(slabs: Vec<Slab>) -> (Vec<Point>, Vec<[u32; 3]>) {
    let mut ids: HashMap<EdgeKey, u32> = HashMap::new();
    let mut points: Vec<Point> = Vec::new();
    let mut faces: Vec<[u32; 3]> = Vec::new();
    for slab in slabs {
        let remap: Vec<u32> = slab
            .keys
            .iter()
            .zip(slab.points)
            .map(|(&key, p)| {
                *ids.entry(key).or_insert_with(|| {
                    points.push(p);
                    (points.len() - 1) as u32
                })
            })
            .collect();
        faces.extend(slab.faces.iter().map(|f| f.map(|v| remap[v as usize])));
    }
    (points, faces)
}

/// Runs `f(0), ..., f(n - 1)` and collects the results in index order.
///
/// With `parallel` set and the `rayon` feature enabled, the calls run on the
/// thread pool. Otherwise they run in order on this thread.
#[cfg(feature = "rayon")]
pub(crate) fn map_slabs<R, F>(n: usize, parallel: bool, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync + Send,
{
    use rayon::prelude::*;
    if parallel {
        (0..n).into_par_iter().map(f).collect()
    } else {
        (0..n).map(f).collect()
    }
}

/// Serial version of [`map_slabs`] for builds without the `rayon` feature.
#[cfg(not(feature = "rayon"))]
pub(crate) fn map_slabs<R, F>(n: usize, _parallel: bool, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync + Send,
{
    (0..n).map(f).collect()
}
