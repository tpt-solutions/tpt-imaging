# ADR-005: Numerics for Phase 5 (in-house, not tpt-math)

- **Status:** Accepted (maintainer decision, follow the recommendations in `docs/phase5-scope.md`).

## Context

Phase 5 needs B-spline fitting (N4 bias correction), PDE-style smoothing
(diffeomorphic Demons regularisation), sparse linear solves (already in-house
PCG in `tpt-imaging-mesh`), and optimisers. The spec names `tpt-math`, which
`todo.md` records as version 0.2.0 requiring Rust 1.85 (within the 1.88 MSRV).
Its licence, API fit and maintenance are unverified for this use.

## Decision

Implement the numerics in-house, in the crate that needs them, with the same
approach already used for Nelder-Mead and PCG:

- B-spline fitting and evaluation in `tpt-imaging-process`.
- Gaussian and PDE-style smoothing reuse the existing separable convolution.
- Sparse solves reuse `tpt-imaging-mesh::sparse::pcg`; the function moves to a
  shared location only if a second crate needs it.
- No `tpt-math` dependency for Phase 5. ADR-002's wording refers to `tpt-math`;
  this ADR supersedes that part for Phase 5 only.

## Rationale

- Each routine is small and tested against known results, so the risk of
  depending on an unverified external numerics crate is avoided.
- The licence and maintenance of `tpt-math` have not been checked for this use.
- The in-house approach is consistent with the rest of the workspace.

## Revisit when

`tpt-math` has been audited (licence, MSRV, `no_std` support, API) and a
routine would be materially faster or more accurate through it.
