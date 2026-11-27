# Changelog

## 0.1.0

First release

- `Solver`: L-BFGS for one problem with a GPU objective; fused and
  cooperative two-loop recursions, Armijo backtracking, ‖∇f‖∞ convergence,
  stall net, curvature guards.
- `BatchedSolver` and `BatchObjective`: up to 64 problems of one dimension in
  lockstep, with batched objective evaluation, slot refill and compaction.
- Caller-provided device and host workspaces, so a solver can be constructed
  without allocating anything.
- Test suite: MINPACK-2 against float64 reference minima, unit tests,
  numerics pinning against the original massivora code, optional Fortran
  cross-check. Examples and a MINPACK-2 benchmark.
