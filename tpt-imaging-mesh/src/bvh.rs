//! Bounding volume hierarchy over the triangles of a mesh.
//!
//! The hierarchy is a binary tree of axis-aligned boxes, built by median splits
//! along the widest axis of the triangle centroids. It answers two queries:
//!
//! - [`Bvh::ray_closest`]: the nearest intersection of a ray with the surface.
//!   Both faces of a triangle are hit, so the result does not depend on winding.
//! - [`Bvh::nearest_point`]: the closest point on the surface to a query point.
//!
//! The hierarchy copies the triangle positions, so it does not borrow the mesh.

use crate::{add, cross, dot, scale, sub, Error, Point, Result, TriMesh};

/// Triangles per leaf before the build stops splitting.
const LEAF_SIZE: usize = 4;

/// A ray hit on the surface.
///
/// ```
/// use tpt_imaging_mesh::{Bvh, TriMesh};
/// let tri = TriMesh::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
///     vec![[0, 1, 2]],
/// )
/// .unwrap();
/// let bvh = Bvh::new(&tri).unwrap();
/// let hit = bvh.ray_closest([0.25, 0.25, 1.0], [0.0, 0.0, -1.0]).unwrap();
/// assert!((hit.t - 1.0).abs() < 1e-12);
/// assert_eq!(hit.face, 0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    /// Parameter along the ray: the hit is at `origin + t * direction`, with `t >= 0`.
    pub t: f64,
    /// Index of the hit face in the source mesh.
    pub face: usize,
    /// The hit point.
    pub point: Point,
}

/// The closest point on the surface to a query point.
///
/// ```
/// use tpt_imaging_mesh::{Bvh, TriMesh};
/// let tri = TriMesh::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
///     vec![[0, 1, 2]],
/// )
/// .unwrap();
/// let bvh = Bvh::new(&tri).unwrap();
/// let near = bvh.nearest_point([0.25, 0.25, 0.5]);
/// assert!((near.distance - 0.5).abs() < 1e-12);
/// assert_eq!(near.point, [0.25, 0.25, 0.0]);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NearestHit {
    /// Euclidean distance from the query point to the surface.
    pub distance: f64,
    /// Index of the face that contains the closest point.
    pub face: usize,
    /// The closest point.
    pub point: Point,
}

#[derive(Debug, Clone, Copy)]
struct Node {
    min: Point,
    max: Point,
    /// For leaves, the first triangle. Unused for internal nodes.
    start: usize,
    /// For leaves, the number of triangles (non-zero). Zero marks an internal node.
    count: usize,
    /// For internal nodes, the index of the right child. The left child is `self + 1`.
    right: usize,
}

#[derive(Debug, Clone, Copy)]
struct Item {
    face: usize,
    tri: [Point; 3],
    centroid: Point,
}

/// Axis-aligned bounding volume hierarchy over the faces of a [`TriMesh`].
///
/// # Example
/// ```
/// use tpt_imaging_mesh::{Bvh, TriMesh};
/// let mesh = TriMesh::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
///     vec![[0, 1, 2]],
/// ).unwrap();
/// let bvh = Bvh::new(&mesh).unwrap();
/// // Cast a ray straight down from above the triangle.
/// let hit = bvh.ray_closest([0.2, 0.2, 1.0], [0.0, 0.0, -1.0]).unwrap();
/// assert!((hit.t - 1.0).abs() < 1e-12);
/// assert_eq!(hit.face, 0);
/// ```
#[derive(Debug, Clone)]
pub struct Bvh {
    nodes: Vec<Node>,
    items: Vec<Item>,
}

impl Bvh {
    /// Builds the hierarchy. Fails if the mesh has no faces.
    pub fn new(mesh: &TriMesh) -> Result<Self> {
        if mesh.faces.is_empty() {
            return Err(Error::Invalid("BVH needs at least one face".into()));
        }
        let mut items: Vec<Item> = mesh
            .faces
            .iter()
            .enumerate()
            .map(|(face, t)| {
                let (a, b, c) = mesh.corners(t);
                Item {
                    face,
                    tri: [a, b, c],
                    centroid: scale(add(add(a, b), c), 1.0 / 3.0),
                }
            })
            .collect();
        let mut nodes = Vec::with_capacity(2 * items.len() / LEAF_SIZE + 1);
        build(&mut items, &mut nodes, 0);
        Ok(Bvh { nodes, items })
    }

    /// Number of triangles in the hierarchy.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Always false: construction rejects empty meshes.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Nearest intersection of the ray `origin + t * direction`, for `t >= 0`.
    ///
    /// `direction` need not be normalised; `t` is measured in its units. Returns
    /// `None` if the ray misses the surface.
    pub fn ray_closest(&self, origin: Point, direction: Point) -> Option<RayHit> {
        let inv = [1.0 / direction[0], 1.0 / direction[1], 1.0 / direction[2]];
        let mut best_t = f64::INFINITY;
        let mut best: Option<usize> = None;
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let node = &self.nodes[i];
            if !slab_hit(node, origin, inv, best_t) {
                continue;
            }
            if node.count > 0 {
                for k in node.start..node.start + node.count {
                    if let Some(t) = ray_triangle(&self.items[k].tri, origin, direction) {
                        if t < best_t {
                            best_t = t;
                            best = Some(k);
                        }
                    }
                }
            } else {
                stack.push(node.right);
                stack.push(i + 1);
            }
        }
        best.map(|k| RayHit {
            t: best_t,
            face: self.items[k].face,
            point: add(origin, scale(direction, best_t)),
        })
    }

    /// Closest point on the surface to `p`.
    pub fn nearest_point(&self, p: Point) -> NearestHit {
        let mut best = (f64::INFINITY, 0usize, p);
        self.nearest_rec(0, p, &mut best);
        NearestHit {
            distance: best.0.sqrt(),
            face: self.items[best.1].face,
            point: best.2,
        }
    }

    /// Appends to `out` the index of every face whose triangle bounding box
    /// overlaps the axis-aligned box `[min, max]`. Used as the broad phase of
    /// pairwise intersection tests.
    pub(crate) fn faces_in_box(&self, min: Point, max: Point, out: &mut Vec<usize>) {
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let node = &self.nodes[i];
            if !boxes_overlap(node.min, node.max, min, max) {
                continue;
            }
            if node.count > 0 {
                for item in &self.items[node.start..node.start + node.count] {
                    let (tmin, tmax) = tri_bounds(&item.tri);
                    if boxes_overlap(tmin, tmax, min, max) {
                        out.push(item.face);
                    }
                }
            } else {
                stack.push(node.right);
                stack.push(i + 1);
            }
        }
    }

    /// Recursive nearest search. `best` holds the squared distance, the item index and the point.
    fn nearest_rec(&self, i: usize, p: Point, best: &mut (f64, usize, Point)) {
        let node = &self.nodes[i];
        if box_distance2(node, p) >= best.0 {
            return;
        }
        if node.count > 0 {
            for k in node.start..node.start + node.count {
                let t = &self.items[k].tri;
                let q = closest_point_on_triangle(p, t[0], t[1], t[2]);
                let d2 = dot(sub(q, p), sub(q, p));
                if d2 < best.0 {
                    *best = (d2, k, q);
                }
            }
            return;
        }
        // Visit the nearer child first so that the bound prunes the other one sooner.
        let left = i + 1;
        let right = node.right;
        if box_distance2(&self.nodes[left], p) <= box_distance2(&self.nodes[right], p) {
            self.nearest_rec(left, p, best);
            self.nearest_rec(right, p, best);
        } else {
            self.nearest_rec(right, p, best);
            self.nearest_rec(left, p, best);
        }
    }
}

/// Builds the subtree for `items`, appending nodes in depth-first order. Returns the node index.
fn build(items: &mut [Item], nodes: &mut Vec<Node>, offset: usize) -> usize {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    let mut cmin = [f64::INFINITY; 3];
    let mut cmax = [f64::NEG_INFINITY; 3];
    for item in items.iter() {
        for v in &item.tri {
            for k in 0..3 {
                min[k] = min[k].min(v[k]);
                max[k] = max[k].max(v[k]);
            }
        }
        for k in 0..3 {
            cmin[k] = cmin[k].min(item.centroid[k]);
            cmax[k] = cmax[k].max(item.centroid[k]);
        }
    }
    let idx = nodes.len();
    nodes.push(Node {
        min,
        max,
        start: offset,
        count: items.len(),
        right: 0,
    });
    if items.len() <= LEAF_SIZE {
        return idx;
    }
    let axis = (0..3)
        .max_by(|&a, &b| (cmax[a] - cmin[a]).total_cmp(&(cmax[b] - cmin[b])))
        .unwrap_or(0);
    let mid = items.len() / 2;
    items.select_nth_unstable_by(mid, |a, b| a.centroid[axis].total_cmp(&b.centroid[axis]));
    let (left, right) = items.split_at_mut(mid);
    build(left, nodes, offset);
    let right_idx = build(right, nodes, offset + mid);
    nodes[idx].count = 0;
    nodes[idx].right = right_idx;
    idx
}

/// Slab test: whether the ray enters `node` before `t_max`.
fn slab_hit(node: &Node, origin: Point, inv: Point, t_max: f64) -> bool {
    let mut t0 = 0.0f64;
    let mut t1 = t_max;
    for k in 0..3 {
        let mut ta = (node.min[k] - origin[k]) * inv[k];
        let mut tb = (node.max[k] - origin[k]) * inv[k];
        if ta > tb {
            std::mem::swap(&mut ta, &mut tb);
        }
        t0 = t0.max(ta);
        t1 = t1.min(tb);
        if t0 > t1 {
            return false;
        }
    }
    true
}

/// Componentwise bounds of a triangle.
pub(crate) fn tri_bounds(tri: &[Point; 3]) -> (Point, Point) {
    let mut min = tri[0];
    let mut max = tri[0];
    for v in &tri[1..] {
        for k in 0..3 {
            min[k] = min[k].min(v[k]);
            max[k] = max[k].max(v[k]);
        }
    }
    (min, max)
}

/// Whether two axis-aligned boxes overlap (touching counts as overlapping).
fn boxes_overlap(amin: Point, amax: Point, bmin: Point, bmax: Point) -> bool {
    (0..3).all(|k| amin[k] <= bmax[k] && bmin[k] <= amax[k])
}

/// Squared distance from `p` to the box of `node` (zero inside).
fn box_distance2(node: &Node, p: Point) -> f64 {
    (0..3)
        .map(|k| {
            let d = (node.min[k] - p[k]).max(0.0).max(p[k] - node.max[k]);
            d * d
        })
        .sum()
}

/// Möller-Trumbore intersection, two-sided. Returns `t >= 0` for the hit.
fn ray_triangle(tri: &[Point; 3], origin: Point, direction: Point) -> Option<f64> {
    let e1 = sub(tri[1], tri[0]);
    let e2 = sub(tri[2], tri[0]);
    let p = cross(direction, e2);
    let det = dot(e1, p);
    if det.abs() < 1e-14 {
        return None;
    }
    let inv = 1.0 / det;
    let s = sub(origin, tri[0]);
    let u = dot(s, p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(s, e1);
    let v = dot(direction, q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot(e2, q) * inv;
    (t >= 0.0).then_some(t)
}

/// Closest point to `p` on triangle `(a, b, c)` (Ericson, Real-Time Collision Detection, 5.1.5).
pub(crate) fn closest_point_on_triangle(p: Point, a: Point, b: Point, c: Point) -> Point {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return add(a, scale(ab, v));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return add(a, scale(ac, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return add(b, scale(sub(c, b), w));
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    add(a, add(scale(ab, v), scale(ac, w)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::length;

    fn distance_to_triangle(p: Point, a: Point, b: Point, c: Point) -> f64 {
        length(sub(closest_point_on_triangle(p, a, b, c), p))
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    fn random_point(seed: &mut u64, half: f64) -> Point {
        [
            (2.0 * lcg(seed) - 1.0) * half,
            (2.0 * lcg(seed) - 1.0) * half,
            (2.0 * lcg(seed) - 1.0) * half,
        ]
    }

    /// Random small triangles scattered in a cube, as a mesh with no shared vertices.
    fn random_soup(n: usize, seed: &mut u64) -> TriMesh {
        let mut vertices = Vec::new();
        let mut faces = Vec::new();
        for _ in 0..n {
            let c = random_point(seed, 1.0);
            let base = vertices.len() as u32;
            for _ in 0..3 {
                let d = random_point(seed, 0.15);
                vertices.push(add(c, d));
            }
            faces.push([base, base + 1, base + 2]);
        }
        TriMesh::new(vertices, faces).unwrap()
    }

    fn brute_ray(mesh: &TriMesh, o: Point, d: Point) -> Option<f64> {
        mesh.faces
            .iter()
            .filter_map(|t| {
                let (a, b, c) = mesh.corners(t);
                ray_triangle(&[a, b, c], o, d)
            })
            .fold(None, |acc: Option<f64>, t| {
                Some(acc.map_or(t, |m| m.min(t)))
            })
    }

    fn brute_nearest(mesh: &TriMesh, p: Point) -> f64 {
        mesh.faces
            .iter()
            .map(|t| {
                let (a, b, c) = mesh.corners(t);
                distance_to_triangle(p, a, b, c)
            })
            .fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn empty_mesh_is_rejected() {
        let m = TriMesh::new(vec![[0.0; 3]; 3], vec![]).unwrap();
        assert!(matches!(Bvh::new(&m), Err(Error::Invalid(_))));
    }

    #[test]
    fn ray_hits_octahedron_front_face() {
        let m = TriMesh::new(
            vec![
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ],
            vec![
                [0, 2, 4],
                [2, 1, 4],
                [1, 3, 4],
                [3, 0, 4],
                [2, 0, 5],
                [1, 2, 5],
                [3, 1, 5],
                [0, 3, 5],
            ],
        )
        .unwrap();
        let bvh = Bvh::new(&m).unwrap();
        let hit = bvh.ray_closest([0.1, 0.1, 5.0], [0.0, 0.0, -2.0]).unwrap();
        // Surface point at z = (1 - x - y) on the upper faces, so the hit is near z = 0.8.
        assert!((hit.point[2] - 0.8).abs() < 1e-9, "hit {:?}", hit.point);
        assert!((hit.t - 2.1).abs() < 1e-9, "t {}", hit.t);
        // Ray pointing away from the surface misses.
        assert!(bvh.ray_closest([0.0, 0.0, 5.0], [0.0, 0.0, 1.0]).is_none());
    }

    #[test]
    fn ray_queries_match_brute_force() {
        let mut seed = 99u64;
        let mesh = random_soup(400, &mut seed);
        let bvh = Bvh::new(&mesh).unwrap();
        assert_eq!(bvh.len(), 400);
        let mut hits = 0;
        for _ in 0..500 {
            let o = random_point(&mut seed, 2.0);
            let d = random_point(&mut seed, 1.0);
            let expected = brute_ray(&mesh, o, d);
            let got = bvh.ray_closest(o, d).map(|h| h.t);
            match (expected, got) {
                (None, None) => {}
                (Some(a), Some(b)) => {
                    hits += 1;
                    assert!((a - b).abs() < 1e-9, "brute {a} bvh {b}");
                }
                other => panic!("mismatch {other:?}"),
            }
        }
        assert!(hits > 20, "test rays should hit the soup often, got {hits}");
    }

    #[test]
    fn nearest_point_matches_brute_force() {
        let mut seed = 7u64;
        let mesh = random_soup(300, &mut seed);
        let bvh = Bvh::new(&mesh).unwrap();
        for _ in 0..300 {
            let p = random_point(&mut seed, 2.5);
            let hit = bvh.nearest_point(p);
            let expected = brute_nearest(&mesh, p);
            assert!(
                (hit.distance - expected).abs() < 1e-9,
                "{} vs {expected}",
                hit.distance
            );
            let t = mesh.faces[hit.face];
            let (a, b, c) = mesh.corners(&t);
            let check = distance_to_triangle(hit.point, a, b, c);
            assert!(check < 1e-9, "reported point is not on its face");
        }
    }

    #[test]
    fn closest_point_regions() {
        let (a, b, c) = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        // Interior: projection onto the plane.
        let q = closest_point_on_triangle([0.2, 0.2, 3.0], a, b, c);
        assert!(q
            .iter()
            .zip([0.2, 0.2, 0.0])
            .all(|(x, y)| (x - y).abs() < 1e-12));
        // Vertex region.
        assert_eq!(closest_point_on_triangle([-1.0, -1.0, 0.0], a, b, c), a);
        // Edge region of ab.
        let q = closest_point_on_triangle([0.5, -1.0, 0.0], a, b, c);
        assert!((q[0] - 0.5).abs() < 1e-12 && q[1].abs() < 1e-12);
        // Far beyond the hypotenuse bc.
        let q = closest_point_on_triangle([1.0, 1.0, 0.0], a, b, c);
        assert!((q[0] - 0.5).abs() < 1e-12 && (q[1] - 0.5).abs() < 1e-12);
    }
}
