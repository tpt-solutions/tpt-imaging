//! Compressed sparse row matrices and a Jacobi-preconditioned conjugate gradient solver.
//!
//! The solver handles symmetric positive definite systems, such as the cotangent
//! stiffness matrix with Dirichlet conditions. It is written in-house so that the
//! mesh crate needs no linear-algebra dependency.

use crate::{Error, Result};

/// A square sparse matrix in compressed sparse row (CSR) form.
#[derive(Debug, Clone, PartialEq)]
pub struct Csr {
    n: usize,
    row_ptr: Vec<usize>,
    cols: Vec<usize>,
    vals: Vec<f64>,
}

impl Csr {
    /// Builds an `n x n` matrix from `(row, column, value)` triplets. Repeated
    /// positions are summed. Fails if an index is out of range.
    pub fn from_triplets(n: usize, triplets: &[(usize, usize, f64)]) -> Result<Self> {
        let mut sorted = triplets.to_vec();
        if let Some(&(r, c, _)) = sorted.iter().find(|&&(r, c, _)| r >= n || c >= n) {
            return Err(Error::Invalid(format!(
                "triplet ({r}, {c}) is outside a {n} x {n} matrix"
            )));
        }
        sorted.sort_unstable_by_key(|&(r, c, _)| (r, c));

        let mut merged: Vec<(usize, usize, f64)> = Vec::with_capacity(sorted.len());
        for (r, c, v) in sorted {
            match merged.last_mut() {
                Some(last) if last.0 == r && last.1 == c => last.2 += v,
                _ => merged.push((r, c, v)),
            }
        }

        let mut row_ptr = vec![0usize; n + 1];
        for &(r, _, _) in &merged {
            row_ptr[r + 1] += 1;
        }
        for i in 0..n {
            row_ptr[i + 1] += row_ptr[i];
        }
        let cols = merged.iter().map(|&(_, c, _)| c).collect();
        let vals = merged.iter().map(|&(_, _, v)| v).collect();
        Ok(Csr {
            n,
            row_ptr,
            cols,
            vals,
        })
    }

    /// Dimension `n` of the square matrix.
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Computes `y = A x`. Panics if the slice lengths differ from `n`.
    pub fn mul(&self, x: &[f64], y: &mut [f64]) {
        for (i, out) in y.iter_mut().enumerate().take(self.n) {
            let mut acc = 0.0;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                acc += self.vals[k] * x[self.cols[k]];
            }
            *out = acc;
        }
    }

    /// The diagonal entries, zero where the matrix has no stored diagonal.
    pub fn diagonal(&self) -> Vec<f64> {
        (0..self.n)
            .map(|i| {
                (self.row_ptr[i]..self.row_ptr[i + 1])
                    .find(|&k| self.cols[k] == i)
                    .map_or(0.0, |k| self.vals[k])
            })
            .collect()
    }
}

/// Outcome of [`pcg`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CgReport {
    /// Iterations performed.
    pub iterations: usize,
    /// Final relative residual `|b - A x| / |b|`.
    pub residual: f64,
    /// Whether the relative residual reached the tolerance.
    pub converged: bool,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Solves `A x = b` for symmetric positive definite `A` by conjugate gradients
/// with a Jacobi (diagonal) preconditioner.
///
/// `x` holds the initial guess on entry and the solution on exit. The solver
/// stops when the relative residual drops below `tol` or after `max_iter`
/// iterations; check [`CgReport::converged`]. Fails if a diagonal entry is not
/// positive, or if a search direction shows the matrix is not positive definite.
pub fn pcg(a: &Csr, b: &[f64], x: &mut [f64], tol: f64, max_iter: usize) -> Result<CgReport> {
    let n = a.dim();
    if b.len() != n || x.len() != n {
        return Err(Error::Invalid(
            "pcg: vector length does not match matrix".into(),
        ));
    }
    let diag = a.diagonal();
    if diag
        .iter()
        .any(|&d| d.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater))
    {
        return Err(Error::Invalid(
            "pcg: matrix has a non-positive diagonal entry".into(),
        ));
    }

    let bnorm = dot(b, b).sqrt().max(f64::MIN_POSITIVE);
    let mut ax = vec![0.0; n];
    a.mul(x, &mut ax);
    let mut r: Vec<f64> = b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect();
    let mut z: Vec<f64> = r.iter().zip(&diag).map(|(ri, di)| ri / di).collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let mut ap = vec![0.0; n];

    let mut residual = dot(&r, &r).sqrt() / bnorm;
    let mut iterations = 0;
    while residual > tol && iterations < max_iter {
        a.mul(&p, &mut ap);
        let pap = dot(&p, &ap);
        if pap <= 0.0 {
            return Err(Error::Invalid(
                "pcg: matrix is not positive definite".into(),
            ));
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        for i in 0..n {
            z[i] = r[i] / diag[i];
        }
        let rz_next = dot(&r, &z);
        let beta = rz_next / rz;
        rz = rz_next;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        iterations += 1;
        residual = dot(&r, &r).sqrt() / bnorm;
    }
    Ok(CgReport {
        iterations,
        residual,
        converged: residual <= tol,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic linear congruential generator returning values in [-1, 1).
    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// Gaussian elimination with partial pivoting, used as the dense reference.
    fn dense_solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
        let n = b.len();
        for k in 0..n {
            let piv = (k..n)
                .max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))
                .unwrap();
            a.swap(k, piv);
            b.swap(k, piv);
            for i in k + 1..n {
                let f = a[i][k] / a[k][k];
                for j in k..n {
                    a[i][j] -= f * a[k][j];
                }
                b[i] -= f * b[k];
            }
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let s: f64 = (i + 1..n).map(|j| a[i][j] * x[j]).sum();
            x[i] = (b[i] - s) / a[i][i];
        }
        x
    }

    #[test]
    fn pcg_matches_dense_reference_on_random_spd() {
        let n = 24;
        let mut seed = 42u64;
        // B has about 30% non-zeros; A = B^T B + I is symmetric positive definite.
        let mut b_mat = vec![vec![0.0; n]; n];
        for row in &mut b_mat {
            for v in row.iter_mut() {
                if lcg(&mut seed) > 0.4 {
                    *v = lcg(&mut seed);
                }
            }
        }
        let mut dense = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                dense[i][j] = (0..n).map(|k| b_mat[k][i] * b_mat[k][j]).sum::<f64>();
                if i == j {
                    dense[i][j] += 1.0;
                }
            }
        }
        let triplets: Vec<(usize, usize, f64)> = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .filter(|&(i, j)| dense[i][j] != 0.0)
            .map(|(i, j)| (i, j, dense[i][j]))
            .collect();
        let a = Csr::from_triplets(n, &triplets).unwrap();
        let rhs: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();

        let reference = dense_solve(dense, rhs.clone());
        let mut x = vec![0.0; n];
        let report = pcg(&a, &rhs, &mut x, 1e-12, 1000).unwrap();
        assert!(report.converged, "residual {}", report.residual);
        for (xi, ri) in x.iter().zip(&reference) {
            assert!((xi - ri).abs() < 1e-8, "{xi} vs {ri}");
        }
    }

    #[test]
    fn triplets_are_summed_and_out_of_range_rejected() {
        let a = Csr::from_triplets(2, &[(0, 0, 1.0), (0, 0, 2.0), (1, 0, -1.0)]).unwrap();
        assert_eq!(a.cols.len(), 2);
        assert_eq!(a.diagonal(), vec![3.0, 0.0]);
        assert!(Csr::from_triplets(2, &[(2, 0, 1.0)]).is_err());
    }

    #[test]
    fn non_positive_diagonal_is_rejected() {
        let a = Csr::from_triplets(2, &[(0, 0, 1.0), (1, 1, -1.0)]).unwrap();
        let mut x = vec![0.0; 2];
        assert!(pcg(&a, &[1.0, 1.0], &mut x, 1e-10, 10).is_err());
    }
}
