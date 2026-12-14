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
//! This is the first stage of the in-house interior-test implementation described
//! in ADR-007. It is not yet used by the extractor.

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
