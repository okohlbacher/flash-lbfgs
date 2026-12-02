# Changelog

## Unreleased

- `Options::direction = Direction::Gram` (`BatchedSolver`): the search
  direction from the inner products of the history, in two passes and three
  kernel launches per iteration.
- `Options::interpolate`: quadratic interpolation after a rejected trial step.
- `Options::restart_on_failure`: one steepest-descent search before
  `LineSearchFailed`.
- `BatchedSolver` no longer reports `Converged` for a gradient that is NaN.
- `Solver`: the objective runs with the caller's cuBLAS pointer mode; after an
  exception `x` holds the last accepted point; `minimize` always returns with
  the stream idle. `n` is limited to 2^30 in both solvers.
- `bench_plm`: massivora's plmDCA objective on real alignments.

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
