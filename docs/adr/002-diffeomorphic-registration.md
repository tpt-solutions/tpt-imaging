# ADR-002: Diffeomorphic registration via tpt-math

- **Status:** Accepted

## Decision

Implement non-linear registration (Demons, diffeomorphic Demons, LDDMM) natively,
using PDE solvers and optimizers from `tpt-math` and kernels from `tpt-simd`. Do
not wrap ANTs or Elastix.

## Rationale

ANTs and Elastix are large C++ codebases with complex build systems. A native
implementation gives memory safety, fearless concurrency through `rayon`, and no
C++ build dependency.
