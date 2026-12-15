# Changelog

## 0.1.2

Sturdier line search, and fixes.

- `Options::interpolate` (off by default): after a rejected trial, the next
  step is the minimiser of the quadratic through f(0), f'(0) and the trial,
  clamped to [0.1, `backtrack`] times the step.
- `Options::restart_on_failure` (off by default): a line search that fails
  with correction pairs stored drops them and searches once along -g before
  the run ends `LineSearchFailed`.
- The new fields change the layout of `Options`: rebuild everything that
  includes the headers.
- Fix: `BatchedSolver` reported `Converged` for a gradient that is NaN (the
  max-norm reduction dropped the NaN). It now reports the NaN in `grad_inf`
  and goes on to `LineSearchFailed`.
- Fix: `Solver` ran the objective in device pointer mode on a shared cuBLAS
  handle; the objective now sees the mode the handle had on entry.
- Fix: when the objective throws, `Solver` leaves the last accepted point in
  `x` (it could hold the rejected trial point).
- `Solver::minimize` returns with the stream idle, also after
  `LineSearchFailed`.
- Both solvers reject n > 2^30, where the kernels' int indices could
  overflow.

## 0.1.1

Faster batched kernels for `BatchedSolver`, and the API change they need.

- **API change.** A `BatchObjective` no longer receives (slots, n) arrays.
  `Batch` carries a device pointer per entry, `x[e]` and `g[e]`, and the
  callbacks lose their array parameters:
  `initialize(batch, stream)`, `evaluate(batch, f, stream)` (f per entry,
  `f[e]`), `finalize(batch, results, stream)`. `finalize` also gets the
  gradient at each final point in `g[e]`. Port an objective by replacing
  `x + slot[e] * n` with `x[e]`, likewise for `g`, and `f[slot[e]]` with `f[e]`.
- Rows are padded with zeros to `padded_size(n)` (a multiple of 4) and
  16-byte aligned. Objectives must leave the padding zero.
- `gather_x` and `scatter_g` stack a batch's rows into one matrix and back,
  for objectives that evaluate every entry with one GEMM.
- Faster batched kernels: `float4` loads and stores; x and g in two banks
  per slot, so accepting a step flips a bit instead of copying two vectors;
  the trial point written by the last two-loop pass.
- `Options::fp16_history` (`BatchedSolver` only, off by default): store the
  correction pairs in half precision. Halves the history's memory and
  traffic. An approximation.
- Removed the numerics-pinning test (`test_reference`), the original code
  it compared against (`tests/reference/`), its generator
  (`tools/extract_reference.py`) and `bench_reference`: the test suite is
  now independent of the code the library was extracted from.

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
  numerics pinning against the code the library was extracted from (removed
  in 0.1.1), optional Fortran cross-check. Examples and a MINPACK-2
  benchmark.
