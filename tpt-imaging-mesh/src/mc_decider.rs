//! Face ambiguity resolution for marching cubes (asymptotic decider, Nielson and Hamann 1991).
//!
//! A cube face is ambiguous when its corners alternate in sign around the face.
//! The bilinear interpolant of the face then has a saddle point, and its value
//! decides which sign class joins through the face. The decision depends only on
//! the four corner values, so two cubes that share a face always agree on it.
//!
//! Corners are in cyclic order around the face: `f[0]` at `(0, 0)`, `f[1]` at
//! `(1, 0)`, `f[2]` at `(1, 1)` and `f[3]` at `(0, 1)`. Values are already shifted
//! by the iso level. A corner is positive when its value is at least zero.
//!
//! Interior ambiguity uses the critical points of the trilinear interpolant of the
//! cube ([`interior_saddles`]). These are stage 2 of the in-house implementation
//! described in ADR-007. Neither part is used by the extractor yet.

/// Trilinear interpolant of a cube, `a + bx x + by y + bz z + pxy x y + pxz x z + pyz y z + pxyz x y z`.
#[derive(Clone, Copy, Debug)]
struct Trilinear {
    a: f64,
    bx: f64,
    by: f64,
    bz: f64,
    pxy: f64,
    pxz: f64,
    pyz: f64,
    pxyz: f64,
}

impl Trilinear {
    /// Coefficients from the eight corners, where corner `i` sits at `(i & 1, (i >> 1) & 1, (i >> 2) & 1)`.
    fn new(v: [f64; 8]) -> Self {
        Self {
            a: v[0],
            bx: v[1] - v[0],
            by: v[2] - v[0],
            bz: v[4] - v[0],
            pxy: v[0] - v[1] - v[2] + v[3],
            pxz: v[0] - v[1] - v[4] + v[5],
            pyz: v[0] - v[2] - v[4] + v[6],
            pxyz: -v[0] + v[1] + v[2] - v[3] + v[4] - v[5] - v[6] + v[7],
        }
    }

    fn eval(&self, [x, y, z]: [f64; 3]) -> f64 {
        self.a
            + self.bx * x
            + self.by * y
            + self.bz * z
            + self.pxy * x * y
            + self.pxz * x * z
            + self.pyz * y * z
            + self.pxyz * x * y * z
    }
}

/// A critical point of the trilinear interpolant strictly inside the cube.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct InteriorSaddle {
    /// Position in cube coordinates, each component in `(0, 1)`.
    pub(crate) point: [f64; 3],
    /// Interpolant value at the point, with the iso level already subtracted.
    pub(crate) value: f64,
}

/// Critical points of the trilinear interpolant of a cube that lie strictly inside it.
///
/// The gradient equations for x and y are linear once z is fixed:
/// `k(z) = pxy + pxyz z`, `x = -(by + pyz z) / k`, `y = -(bx + pxz z) / k`.
/// Substituting into the z-equation and multiplying by `k²` gives a quadratic in `z`.
/// Its coefficients are recovered from three samples, which is exact for a quadratic.
/// At most two critical points are returned. Cubes where `k` vanishes at a critical point
/// are skipped, which only happens on a measure-zero set of corner values.
pub(crate) fn interior_saddles(v: [f64; 8]) -> Vec<InteriorSaddle> {
    let t = Trilinear::new(v);
    let p = |z: f64| {
        let k = t.pxy + t.pxyz * z;
        let ux = t.by + t.pyz * z;
        let uy = t.bx + t.pxz * z;
        t.bz * k * k - t.pxz * ux * k - t.pyz * uy * k + t.pxyz * ux * uy
    };
    let (p0, pp, pm) = (p(0.0), p(1.0), p(-1.0));
    let qc = p0;
    let qb = (pp - pm) / 2.0;
    let qa = f64::midpoint(pp, pm) - p0;
    let zs: Vec<f64> = if qa.abs() < 1e-14 {
        if qb == 0.0 {
            Vec::new()
        } else {
            vec![-qc / qb]
        }
    } else {
        let disc = qb * qb - 4.0 * qa * qc;
        if disc < 0.0 {
            Vec::new()
        } else {
            let r = disc.sqrt();
            vec![(-qb + r) / (2.0 * qa), (-qb - r) / (2.0 * qa)]
        }
    };
    let mut out = Vec::new();
    for z in zs {
        if !(z > 0.0 && z < 1.0) {
            continue;
        }
        let k = t.pxy + t.pxyz * z;
        if k.abs() < 1e-14 {
            continue;
        }
        let x = -(t.by + t.pyz * z) / k;
        let y = -(t.bx + t.pxz * z) / k;
        if x > 0.0 && x < 1.0 && y > 0.0 && y < 1.0 {
            let point = [x, y, z];
            out.push(InteriorSaddle {
                point,
                value: t.eval(point),
            });
        }
    }
    out
}

/// The sign class whose corners are joined through an ambiguous face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FaceJoin {
    /// The positive corners are joined through the face.
    Positive,
    /// The negative corners are joined through the face. Also used for a zero saddle value.
    Negative,
}

/// Resolves an ambiguous face. Returns `None` when the face is not ambiguous.
///
/// The saddle value of the bilinear interpolant is `(f0 f2 - f1 f3) / (f0 + f2 - f1 - f3)`.
/// It is invariant under the face's symmetries. The positive corners are joined when it is
/// strictly positive. Its denominator is never zero for an ambiguous face, because the
/// positive pair's sum is non-negative and the negative pair's sum is negative.
pub(crate) fn resolve_face(f: [f64; 4]) -> Option<FaceJoin> {
    let pos = [f[0] >= 0.0, f[1] >= 0.0, f[2] >= 0.0, f[3] >= 0.0];
    let ambiguous = pos[0] == pos[2] && pos[1] == pos[3] && pos[0] != pos[1];
    if !ambiguous {
        return None;
    }
    let denom = f[0] + f[2] - f[1] - f[3];
    let saddle = (f[0] * f[2] - f[1] * f[3]) / denom;
    Some(if saddle > 0.0 {
        FaceJoin::Positive
    } else {
        FaceJoin::Negative
    })
}

#[cfg(test)]
mod interior_tests {
    use super::*;

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn random_cube(state: &mut u64) -> [f64; 8] {
        let mut v = [0.0; 8];
        for x in &mut v {
            *x = lcg(state);
        }
        v
    }

    /// Gradient of the trilinear interpolant at `p`.
    fn grad(t: &Trilinear, [x, y, z]: [f64; 3]) -> [f64; 3] {
        [
            t.bx + t.pxy * y + t.pxz * z + t.pxyz * y * z,
            t.by + t.pxy * x + t.pyz * z + t.pxyz * x * z,
            t.bz + t.pxz * x + t.pyz * y + t.pxyz * x * y,
        ]
    }

    /// Hessian of the trilinear interpolant at `p`. Its diagonal is zero.
    fn hessian(t: &Trilinear, [x, y, z]: [f64; 3]) -> [[f64; 3]; 3] {
        [
            [0.0, t.pxy + t.pxyz * z, t.pxz + t.pxyz * y],
            [t.pxy + t.pxyz * z, 0.0, t.pyz + t.pxyz * x],
            [t.pxz + t.pxyz * y, t.pyz + t.pxyz * x, 0.0],
        ]
    }

    fn det3(m: &[[f64; 3]; 3]) -> f64 {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    /// Solves `m x = r` by Cramer's rule.
    fn solve3(m: &[[f64; 3]; 3], r: [f64; 3]) -> Option<[f64; 3]> {
        let d = det3(m);
        if d.abs() < 1e-300 {
            return None;
        }
        let mut out = [0.0; 3];
        for col in 0..3 {
            let mut mc = *m;
            for row in 0..3 {
                mc[row][col] = r[row];
            }
            out[col] = det3(&mc) / d;
        }
        Some(out)
    }

    #[test]
    fn coefficients_reproduce_the_corners() {
        let mut state = 0x1234_5678_9ABC_DEF0_u64;
        for _ in 0..200 {
            let v = random_cube(&mut state);
            let t = Trilinear::new(v);
            for (i, &vi) in v.iter().enumerate() {
                let p = [(i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64];
                assert!((t.eval(p) - vi).abs() < 1e-12, "corner {i}");
            }
        }
    }

    #[test]
    fn returned_points_are_interior_critical_points() {
        let mut state = 0x0BAD_CAFE_F00D_1234_u64;
        let mut found = 0;
        for _ in 0..5000 {
            let v = random_cube(&mut state);
            let t = Trilinear::new(v);
            for s in interior_saddles(v) {
                found += 1;
                let g = grad(&t, s.point);
                let scale = t.pxy.abs() + t.pxz.abs() + t.pyz.abs() + t.pxyz.abs() + 1.0;
                for c in g {
                    assert!(c.abs() < 1e-9 * scale, "gradient {g:?} at {:?}", s.point);
                }
                for c in s.point {
                    assert!(c > 0.0 && c < 1.0, "point {:?}", s.point);
                }
                assert!((s.value - t.eval(s.point)).abs() < 1e-12);
            }
        }
        assert!(found > 500, "only {found} interior saddles in the sample");
    }

    #[test]
    fn no_interior_saddle_is_missed_by_newton_search() {
        // Newton from a grid of starts inside the cube. Every converged interior point
        // must be one that interior_saddles returns.
        let mut state = 0x7777_1111_2222_3333_u64;
        let starts: Vec<[f64; 3]> = {
            let g = [0.1, 0.3, 0.5, 0.7, 0.9];
            let mut s = Vec::new();
            for &x in &g {
                for &y in &g {
                    for &z in &g {
                        s.push([x, y, z]);
                    }
                }
            }
            s
        };
        let mut checked = 0;
        for _ in 0..400 {
            let v = random_cube(&mut state);
            let t = Trilinear::new(v);
            let ours = interior_saddles(v);
            for s0 in &starts {
                let mut p = *s0;
                let mut converged = false;
                for _ in 0..60 {
                    let Some(step) = solve3(&hessian(&t, p), grad(&t, p)) else {
                        break;
                    };
                    for i in 0..3 {
                        p[i] -= step[i];
                    }
                    if step.iter().all(|c| c.abs() < 1e-13) {
                        converged = true;
                        break;
                    }
                    if p.iter().any(|c| !c.is_finite() || c.abs() > 1e3) {
                        break;
                    }
                }
                let inside = p.iter().all(|&c| c > 1e-9 && c < 1.0 - 1e-9);
                if converged && inside {
                    checked += 1;
                    assert!(
                        ours.iter()
                            .any(|s| (0..3).all(|i| (s.point[i] - p[i]).abs() < 1e-6)),
                        "Newton found {p:?} that interior_saddles missed; v = {v:?}"
                    );
                }
            }
        }
        assert!(
            checked > 100,
            "Newton converged on only {checked} interior points"
        );
    }
}

#[cfg(test)]
mod oracle_tests {
    use super::*;

    /// Grid resolution of the numerical oracle, per axis.
    const N: usize = 32;
    /// Random corner-value samples per sign pattern.
    const SAMPLES: usize = 60;

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Cube faces as cyclic corner loops.
    const FACES: [[usize; 4]; 6] = [
        [0, 1, 3, 2],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [0, 2, 6, 4],
        [1, 3, 7, 5],
    ];

    /// Saddle value of a face, or `None` when the face is not ambiguous.
    fn face_saddle(v: &[f64; 8], face: [usize; 4]) -> Option<f64> {
        let f = [v[face[0]], v[face[1]], v[face[2]], v[face[3]]];
        resolve_face(f)?;
        Some((f[0] * f[2] - f[1] * f[3]) / (f[0] + f[2] - f[1] - f[3]))
    }

    /// Number of 6-connected components of `value >= 0` on the `N³` grid of the cube.
    fn positive_components(t: &Trilinear) -> usize {
        let total = N * N * N;
        let value: Vec<f64> = (0..total)
            .map(|i| {
                let x = (i % N) as f64 / (N - 1) as f64;
                let y = ((i / N) % N) as f64 / (N - 1) as f64;
                let z = (i / (N * N)) as f64 / (N - 1) as f64;
                t.eval([x, y, z])
            })
            .collect();
        let mut seen = vec![false; total];
        let mut count = 0;
        let mut stack = Vec::new();
        for start in 0..total {
            if seen[start] || value[start] < 0.0 {
                continue;
            }
            count += 1;
            seen[start] = true;
            stack.push(start);
            while let Some(i) = stack.pop() {
                let (x, y, z) = (i % N, (i / N) % N, i / (N * N));
                let mut push = |j: usize| {
                    if !seen[j] && value[j] >= 0.0 {
                        seen[j] = true;
                        stack.push(j);
                    }
                };
                if x > 0 {
                    push(i - 1);
                }
                if x + 1 < N {
                    push(i + 1);
                }
                if y > 0 {
                    push(i - N);
                }
                if y + 1 < N {
                    push(i + N);
                }
                if z > 0 {
                    push(i - N * N);
                }
                if z + 1 < N {
                    push(i + N * N);
                }
            }
        }
        count
    }

    fn find(parent: &mut [usize; 8], i: usize) -> usize {
        let mut r = i;
        while parent[r] != r {
            r = parent[r];
        }
        r
    }

    /// Predicted number of positive components from face decisions alone.
    ///
    /// Positive corners start as separate classes. A non-ambiguous face joins all its positive
    /// corners. An ambiguous face joins its positive diagonal pair when its saddle value is
    /// positive. Each class is then one component.
    fn predict_from_faces(v: &[f64; 8]) -> usize {
        let mut parent = [0usize, 1, 2, 3, 4, 5, 6, 7];
        for face in FACES {
            let f = [v[face[0]], v[face[1]], v[face[2]], v[face[3]]];
            let positive: Vec<usize> = face.iter().copied().filter(|&c| v[c] >= 0.0).collect();
            match resolve_face(f) {
                None => {
                    for w in positive.windows(2) {
                        let (a, b) = (find(&mut parent, w[0]), find(&mut parent, w[1]));
                        parent[a] = b;
                    }
                }
                Some(FaceJoin::Positive) => {
                    // The positive diagonal pair is the two positive corners of this face.
                    let (a, b) = (
                        find(&mut parent, positive[0]),
                        find(&mut parent, positive[1]),
                    );
                    parent[a] = b;
                }
                Some(FaceJoin::Negative) => {}
            }
        }
        let mut roots: Vec<usize> = (0..8)
            .filter(|&c| v[c] >= 0.0)
            .map(|c| find(&mut parent, c))
            .collect();
        roots.sort_unstable();
        roots.dedup();
        roots.len()
    }

    /// Whether the trilinear interpolant stays non-negative along the straight segment from
    /// corner `p` to its opposite corner `p ^ 7`.
    fn diagonal_stays_positive(t: &Trilinear, p: usize) -> bool {
        let c = [(p & 1) as f64, ((p >> 1) & 1) as f64, ((p >> 2) & 1) as f64];
        let d = [1.0 - 2.0 * c[0], 1.0 - 2.0 * c[1], 1.0 - 2.0 * c[2]];
        (0..=400u32).all(|k| {
            let s = f64::from(k) / 400.0;
            t.eval([c[0] + s * d[0], c[1] + s * d[1], c[2] + s * d[2]]) >= 0.0
        })
    }

    /// Candidate rule: the face prediction, plus a merge of each positive body-diagonal pair
    /// whose segment stays non-negative.
    fn predict_with_diagonals(v: &[f64; 8]) -> usize {
        let t = Trilinear::new(*v);
        let mut parent = [0usize, 1, 2, 3, 4, 5, 6, 7];
        for face in FACES {
            let f = [v[face[0]], v[face[1]], v[face[2]], v[face[3]]];
            let positive: Vec<usize> = face.iter().copied().filter(|&c| v[c] >= 0.0).collect();
            match resolve_face(f) {
                None => {
                    for w in positive.windows(2) {
                        let (a, b) = (find(&mut parent, w[0]), find(&mut parent, w[1]));
                        parent[a] = b;
                    }
                }
                Some(FaceJoin::Positive) => {
                    let (a, b) = (
                        find(&mut parent, positive[0]),
                        find(&mut parent, positive[1]),
                    );
                    parent[a] = b;
                }
                Some(FaceJoin::Negative) => {}
            }
        }
        for p in 0..4 {
            let q = p ^ 7;
            if v[p] >= 0.0 && v[q] >= 0.0 {
                let (a, b) = (find(&mut parent, p), find(&mut parent, q));
                if a != b && diagonal_stays_positive(&t, p) {
                    parent[a] = b;
                }
            }
        }
        let mut roots: Vec<usize> = (0..8)
            .filter(|&c| v[c] >= 0.0)
            .map(|c| find(&mut parent, c))
            .collect();
        roots.sort_unstable();
        roots.dedup();
        roots.len()
    }

    #[test]
    fn diagonal_candidate_rule_against_oracle() {
        let mut state = 0xD1A6_0057_1CE5_u64;
        let (mut compared, mut mismatches) = (0usize, Vec::new());
        for mask in 0..256usize {
            for _ in 0..SAMPLES {
                let mut v = [0.0f64; 8];
                for (i, vi) in v.iter_mut().enumerate() {
                    let mag = 0.05 + 0.95 * lcg(&mut state);
                    *vi = if mask >> i & 1 == 1 { mag } else { -mag };
                }
                if interior_saddles(v).iter().any(|s| s.value.abs() < 0.02)
                    || FACES
                        .iter()
                        .any(|&face| face_saddle(&v, face).is_some_and(|s| s.abs() < 0.02))
                {
                    continue;
                }
                compared += 1;
                let oracle = positive_components(&Trilinear::new(v));
                let predicted = predict_with_diagonals(&v);
                if oracle != predicted {
                    mismatches.push((mask, oracle, predicted));
                }
            }
        }
        assert!(compared > 10_000, "only {compared} samples compared");
        assert!(
            mismatches.is_empty(),
            "{} of {compared} mismatches, first few (mask, oracle, predicted): {:?}",
            mismatches.len(),
            &mismatches[..mismatches.len().min(8)]
        );
    }

    #[test]
    fn face_rule_predicts_count_without_interior_saddles() {
        let mut state = 0x005E_ED0F_FACE_u64;
        let (mut compared, mut mismatches) = (0usize, Vec::new());
        for mask in 0..256usize {
            for _ in 0..SAMPLES {
                let mut v = [0.0f64; 8];
                for (i, vi) in v.iter_mut().enumerate() {
                    let mag = 0.05 + 0.95 * lcg(&mut state);
                    *vi = if mask >> i & 1 == 1 { mag } else { -mag };
                }
                if !interior_saddles(v).is_empty() {
                    continue;
                }
                if FACES
                    .iter()
                    .any(|&face| face_saddle(&v, face).is_some_and(|s| s.abs() < 0.02))
                {
                    continue;
                }
                compared += 1;
                let oracle = positive_components(&Trilinear::new(v));
                let predicted = predict_from_faces(&v);
                if oracle != predicted {
                    mismatches.push((mask, oracle, predicted));
                }
            }
        }
        assert!(compared > 10_000, "only {compared} samples compared");
        assert!(
            mismatches.is_empty(),
            "{} of {compared} mismatches, first few (mask, oracle, predicted): {:?}",
            mismatches.len(),
            &mismatches[..mismatches.len().min(8)]
        );
    }

    /// Diagnostic: how the face-only prediction fares on samples with an interior saddle,
    /// grouped by the sign of the saddle value. Run with `--ignored --nocapture`.
    #[test]
    #[ignore = "diagnostic: prints tallies, run with --ignored --nocapture"]
    fn diagnostic_interior_saddle_agreement() {
        let mut state = 0xD1A6_0057_1CE5_u64;
        // [saddle positive, saddle negative] × [agree, disagree]
        let mut tally = [[0usize; 2]; 2];
        // Rows: predicted classes (capped at 3). Columns: oracle count (capped at 3).
        let mut by_classes = [[0usize; 4]; 4];
        for mask in 0..256usize {
            for _ in 0..SAMPLES {
                let mut v = [0.0f64; 8];
                for (i, vi) in v.iter_mut().enumerate() {
                    let mag = 0.05 + 0.95 * lcg(&mut state);
                    *vi = if mask >> i & 1 == 1 { mag } else { -mag };
                }
                let saddles = interior_saddles(v);
                if saddles.is_empty()
                    || saddles.iter().any(|s| s.value.abs() < 0.02)
                    || FACES
                        .iter()
                        .any(|&face| face_saddle(&v, face).is_some_and(|s| s.abs() < 0.02))
                {
                    continue;
                }
                let oracle = positive_components(&Trilinear::new(v));
                let predicted = predict_from_faces(&v);
                let sign = usize::from(saddles[0].value < 0.0);
                tally[sign][usize::from(oracle != predicted)] += 1;
                if saddles[0].value > 0.0 {
                    // Positive saddle: group by predicted classes, record the oracle count.
                    by_classes[predicted.min(3)][oracle.min(3)] += 1;
                }
            }
        }
        eprintln!(
            "interior saddle, positive value: agree {} disagree {}",
            tally[0][0], tally[0][1]
        );
        eprintln!(
            "interior saddle, negative value: agree {} disagree {}",
            tally[1][0], tally[1][1]
        );
        for (p, row) in by_classes.iter().enumerate() {
            eprintln!("positive saddle, predicted {p}: oracle 0..3 counts {row:?}");
        }
    }

    #[test]
    fn oracle_component_counts_per_sign_pattern() {
        let mut state = 0x0F0F_1234_5678_9ABC_u64;
        let mut observed: Vec<Vec<usize>> = vec![Vec::new(); 256];
        let mut has_clean_sample = [false; 256];
        for mask in 0..256usize {
            for _ in 0..SAMPLES {
                let mut v = [0.0f64; 8];
                for (i, vi) in v.iter_mut().enumerate() {
                    let mag = 0.05 + 0.95 * lcg(&mut state);
                    *vi = if mask >> i & 1 == 1 { mag } else { -mag };
                }
                // Skip samples whose features are too close to zero for the grid to resolve.
                let saddles = interior_saddles(v);
                if saddles.iter().any(|s| s.value.abs() < 0.02) {
                    continue;
                }
                if FACES
                    .iter()
                    .any(|&face| face_saddle(&v, face).is_some_and(|s| s.abs() < 0.02))
                {
                    continue;
                }
                has_clean_sample[mask] = true;
                let ambiguous = !saddles.is_empty()
                    || FACES.iter().any(|&face| face_saddle(&v, face).is_some());
                let t = Trilinear::new(v);
                let c = positive_components(&t);
                if !ambiguous {
                    observed[mask].push(c);
                }
            }
            // Every pattern must have some clean sample.
            assert!(
                has_clean_sample[mask],
                "no clean sample for mask {mask:#010b}"
            );
            // Unambiguous samples of one pattern must agree on the count.
            let unambiguous: std::collections::BTreeSet<usize> =
                observed[mask].iter().copied().collect();
            assert!(
                unambiguous.len() <= 1,
                "mask {mask:#010b}: unambiguous counts {unambiguous:?}"
            );
        }
        // All corners negative: no positive region. All positive: one region.
        let none: std::collections::BTreeSet<usize> = observed[0].iter().copied().collect();
        let one: std::collections::BTreeSet<usize> = observed[255].iter().copied().collect();
        assert_eq!(none, [0].into_iter().collect());
        assert_eq!(one, [1].into_iter().collect());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether two grid nodes lie in one 4-connected component of the set `value >= 0`
    /// (when `positive`) or `value < 0` (otherwise), on an `n × n` sampling of the face.
    fn joined_on_grid(vals: &[f64], n: usize, positive: bool, a: usize, b: usize) -> bool {
        let inside = |i: usize| (vals[i] >= 0.0) == positive;
        if !inside(a) || !inside(b) {
            return false;
        }
        let mut seen = vec![false; n * n];
        let mut stack = vec![a];
        seen[a] = true;
        while let Some(i) = stack.pop() {
            if i == b {
                return true;
            }
            let (x, y) = (i % n, i / n);
            let mut push = |j: usize| {
                if !seen[j] && inside(j) {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if x > 0 {
                push(i - 1);
            }
            if x + 1 < n {
                push(i + 1);
            }
            if y > 0 {
                push(i - n);
            }
            if y + 1 < n {
                push(i + n);
            }
        }
        false
    }

    /// Samples the bilinear interpolant of `f` on an `n × n` grid over the unit square.
    fn sample(f: [f64; 4], n: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(n * n);
        for j in 0..n {
            for i in 0..n {
                let s = i as f64 / (n - 1) as f64;
                let t = j as f64 / (n - 1) as f64;
                out.push(
                    f[0] * (1.0 - s) * (1.0 - t)
                        + f[1] * s * (1.0 - t)
                        + f[2] * s * t
                        + f[3] * (1.0 - s) * t,
                );
            }
        }
        out
    }

    /// Grid indices of the four corners, in the order of `f`.
    fn corner_indices(n: usize) -> [usize; 4] {
        [0, n - 1, n * n - 1, n * (n - 1)]
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    #[test]
    fn non_ambiguous_faces_are_not_resolved() {
        assert_eq!(resolve_face([1.0, 1.0, 1.0, 1.0]), None);
        assert_eq!(resolve_face([1.0, 1.0, 1.0, -1.0]), None);
        assert_eq!(resolve_face([-1.0, 1.0, -1.0, -1.0]), None);
        // Adjacent positive corners are not an alternating pattern.
        assert_eq!(resolve_face([1.0, -1.0, -1.0, 1.0]), None);
    }

    #[test]
    fn explicit_saddle_cases() {
        // Positive corners at 0 and 2, saddle value 0.45 > 0: positive corners are joined.
        assert_eq!(
            resolve_face([1.0, -0.1, 1.0, -0.1]),
            Some(FaceJoin::Positive)
        );
        // Same pattern with small positive corners: the saddle is negative.
        assert_eq!(
            resolve_face([0.1, -1.0, 0.1, -1.0]),
            Some(FaceJoin::Negative)
        );
        // Positive corners at 1 and 3, saddle value 0.45 > 0.
        assert_eq!(
            resolve_face([-0.1, 1.0, -0.1, 1.0]),
            Some(FaceJoin::Positive)
        );
        // Tie: saddle value zero resolves to the negative corners.
        assert_eq!(
            resolve_face([1.0, -1.0, 1.0, -1.0]),
            Some(FaceJoin::Negative)
        );
    }

    #[test]
    fn decision_matches_flood_fill_on_random_faces() {
        let n = 129;
        let idx = corner_indices(n);
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let (mut checked, mut attempts) = (0, 0);
        while checked < 800 && attempts < 200_000 {
            attempts += 1;
            let f = [
                lcg(&mut state),
                lcg(&mut state),
                lcg(&mut state),
                lcg(&mut state),
            ];
            // Keep faces that are ambiguous and whose features the grid can resolve.
            let Some(join) = resolve_face(f) else {
                continue;
            };
            let pos = [f[0] >= 0.0, f[1] >= 0.0, f[2] >= 0.0, f[3] >= 0.0];
            let denom = f[0] + f[2] - f[1] - f[3];
            let saddle = ((f[0] * f[2] - f[1] * f[3]) / denom).abs();
            if saddle < 0.02 || f.iter().any(|v| v.abs() < 0.05) {
                continue;
            }
            checked += 1;
            let vals = sample(f, n);
            // The positive corners are the diagonal pair with the same sign as corner 0.
            let (pos_a, pos_b, neg_a, neg_b) = if pos[0] {
                (idx[0], idx[2], idx[1], idx[3])
            } else {
                (idx[1], idx[3], idx[0], idx[2])
            };
            let pos_joined = joined_on_grid(&vals, n, true, pos_a, pos_b);
            let neg_joined = joined_on_grid(&vals, n, false, neg_a, neg_b);
            match join {
                FaceJoin::Positive => {
                    assert!(pos_joined && !neg_joined, "f = {f:?}");
                }
                FaceJoin::Negative => {
                    assert!(!pos_joined && neg_joined, "f = {f:?}");
                }
            }
        }
        assert!(checked >= 400, "only {checked} usable faces");
    }

    #[test]
    fn decision_is_invariant_under_corner_rotation() {
        // Neighbouring cubes see the same face in different local frames, so the
        // decision must not depend on which corner is listed first.
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut checked = 0;
        for _ in 0..20_000 {
            let f = [
                lcg(&mut state),
                lcg(&mut state),
                lcg(&mut state),
                lcg(&mut state),
            ];
            let Some(join) = resolve_face(f) else {
                continue;
            };
            checked += 1;
            for k in 1..4 {
                let rotated = [f[k], f[(k + 1) % 4], f[(k + 2) % 4], f[(k + 3) % 4]];
                assert_eq!(resolve_face(rotated), Some(join), "f = {f:?}, k = {k}");
            }
        }
        assert!(checked > 1000, "only {checked} ambiguous faces");
    }
}
