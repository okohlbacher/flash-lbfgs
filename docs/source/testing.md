```{toctree}
:maxdepth: 2

   algorithm
   api
   batched
   performance
   testing
```

# Testing

```bash
cmake -S . -B build -DFLASH_LBFGS_BUILD_TESTS=ON      # default when top level
cmake --build build -j
ctest --test-dir build --output-on-failure            # needs a GPU
build/tests/test_minpack2 256                         # one binary, cases matching "256"
```

The suite has three test programs (plus an optional fourth). Each one prints
what it measured, so a run doubles as a report.

| program | what it establishes |
|---|---|
| `test_minpack2` | `Solver` solves the five MINPACK-2 problems to the float64 reference minima |
| `test_solver` | every stopping rule, the path of the iterates against an fp64 CPU implementation, both two-loop variants, workspaces, handles, exceptions, concurrent use |
| `test_batched` | `BatchedSolver` reaches the minima `Solver` reaches, follows the same path, and keeps its bookkeeping straight through refills and compaction |
| `test_fortran` | the CUDA MINPACK-2 problems against the reference Fortran (`-DFLASH_LBFGS_FORTRAN_CHECK=ON`) |

## MINPACK-2

The test problems are the five large-scale unconstrained minimisation problems
of the MINPACK-2 collection (Averick, Carter, Moré & Xue, *The MINPACK-2 test
problem collection*, ANL/MCS-TM-150, 1992), at their reference parameters:

| | problem | Fortran | parameters |
|---|---|---|---|
| DPJB | pressure distribution in a journal bearing | `dpjbfg.f` | ecc = 0.1, b = 10 |
| DSSC | steady-state combustion | `dsscfg.f` | $\lambda = 5$ |
| DMSA | minimal surface area | `dmsafg.f`, `dmsabc.f` | |
| DODC | optimal design with composite materials | `dodcfg.f`, `dodcps.f` | $\lambda = 0.008$ |
| DEPT | elastic-plastic torsion | `deptfg.f` | c = 5 |

Each is a finite-element discretisation on an $n_x \times n_y$ interior grid ($n = n_x n_y$)
and starts from the collection's standard starting point (task `'XS'`).

**The CUDA problems** (`tests/minpack2/`) evaluate f and $\nabla f$ in float or double.
The gradient is *gathered* per node rather than scattered per element, so no
atomics are involved. f is reduced in double with a fixed-shape two-stage
tree. Both are therefore bitwise reproducible, which the determinism checks in
`test_solver` and `test_batched` rely on. `test_minpack2_starting_points_and_gradients` checks the starting
points against their closed form and every gradient against central
differences. `test_fortran` checks starting point, f and $\nabla f$, at the start and
at three pseudo-random points per problem and grid size, against the reference
Fortran: to 1e-11 in double precision (observed ~1e-15) and 2e-5 in single.

**Reference minima** (`tests/minpack2/reference_values.hpp`) were computed
independently of this library. `tools/minpack2_reference.py` compiles the
reference Fortran and minimises it in float64 with SciPy's L-BFGS-B to
$\lVert \nabla f \rVert_\infty \approx 10^{-8}$:

```bash
python3 tools/minpack2_reference.py /path/to/MINPACK-2/tprobs
```

**The test.** `Solver` runs every problem at $32^2$, $64^2$, $128^2$ and $256^2$ (and with
the Fused two-loop at $64^2$ and $256^2$), with `gtol` below the float32 floor so
that each run goes as far as single precision allows. Each run must:

- end on a rule other than the iteration cap,
- reach the float64 minimum to $\lvert f - f^* \rvert \le 10^{-5} \max(\lvert f^* \rvert, 0.1)$,
- bring $\lVert \nabla f \rVert_\infty$ down to the noise floor ($\le 10^{-4}$),
- report in `Result` the f of the point it returns (re-evaluated, bitwise).

A run on an H100 (default options, m = 8):

| problem | n | iterations | f | $f^*$ (float64) | relative error | $\lVert \nabla f \rVert_\infty$ |
|---|---:|---:|---:|---:|---:|---:|
| DPJB | 4 096 | 239 | −0.28274101 | −0.28274098 | 1.1e-7 | 1.6e-5 |
| DSSC | 4 096 | 117 | −5.6110921 | −5.6110945 | 4.3e-7 | 2.3e-5 |
| DMSA | 4 096 | 107 | 1.4212792 | 1.4212792 | 3.0e-8 | 6.1e-6 |
| DODC | 4 096 | 159 | −0.011369737 | −0.011369757 | 2.1e-7 | 5.9e-6 |
| DEPT | 4 096 | 109 | −0.43896538 | −0.43896540 | 4.4e-8 | 7.5e-6 |
| DPJB | 16 384 | 406 | −0.28286725 | −0.28286736 | 3.9e-7 | 3.6e-5 |
| DSSC | 16 384 | 227 | −5.6113863 | −5.6113894 | 5.6e-7 | 8.5e-6 |
| DMSA | 16 384 | 209 | 1.4213409 | 1.4213409 | 5.0e-8 | 3.9e-5 |
| DODC | 16 384 | 396 | −0.011379124 | −0.011379142 | 1.8e-7 | 4.5e-6 |
| DEPT | 16 384 | 206 | −0.43921730 | −0.43921736 | 1.4e-7 | 2.6e-6 |
| DPJB | 65 536 | 882 | −0.28289959 | −0.28289993 | 1.2e-6 | 3.8e-5 |
| DSSC | 65 536 | 391 | −5.6114631 | −5.6114646 | 2.7e-7 | 1.3e-5 |
| DMSA | 65 536 | 330 | 1.4213575 | 1.4213566 | 6.6e-7 | 9.7e-6 |
| DODC | 65 536 | 814 | −0.011381885 | −0.011381941 | 5.6e-7 | 6.8e-6 |
| DEPT | 65 536 | 397 | −0.43928146 | −0.43928155 | 1.9e-7 | 1.5e-6 |

Every run ended `Stalled`: f had stopped changing at float resolution. The
worst relative error over all sizes and both two-loop variants was 1.2e-6.
With the Cooperative path the iteration counts vary slightly from run to run
(see [reproducibility](algorithm.md#numerical-behaviour)).

## Unit tests (`test_solver`)

- **Stopping rules.** Each one is triggered on purpose:
  - `Converged` on a quadratic.
  - `MaxIterations`, including `max_iterations = 0`, which must evaluate once
    and return x0 untouched.
  - `LineSearchFailed`, through a gradient of the wrong sign: x must come back
    bit for bit, after exactly 1 + `max_linesearch` evaluations, or fewer when
    `min_step` cuts the search short.
  - `Stalled`, through an objective that rounds to a constant; with
    `stall_patience = 0` the same run goes to the cap instead.
  - A NaN in the gradient, in every entry or only some, never ends
    `Converged`.
- **Line-search options.** An objective whose gradient is wrong once leaves
  a pair that stretches the next direction about $10^5$-fold: with the
  defaults the run ends `LineSearchFailed` after one step; with
  `restart_on_failure` or with `interpolate` it converges to the minimiser. A
  restart happens at most once per failure, and not without stored pairs.
- **The path of the iterates.** `tests/problems.cuh` has an fp64 CPU
  implementation of [the algorithm](algorithm.md), written from its
  description rather than from the GPU code. On Rosenbrock, the first 12
  iterations' evaluated points of the GPU solver match it to 1e-4 relative,
  for both two-loop variants, with the same iteration and evaluation counts. A
  wrong two-loop, $\gamma$, guard or step rule would separate them at the first
  iteration that uses it. With `interpolate`, the same over 6 iterations, which
  include an interpolated step (further out the float32 and float64 paths
  drift apart, and an interpolated step, computed from f, amplifies the
  drift).
- **Two-loop variants.** Cooperative and Fused converge to the same point at
  n = 100, 5 000 and 200 000. Fused is bitwise reproducible.
- **Interfaces.** A caller workspace gives the same bits as an owned one, and
  one byte too few is rejected. A solver is reusable. A shared cuBLAS handle
  gets its stream and pointer mode back, the objective sees the pointer mode
  the handle had on entry, and it may use the handle in any mode. Exceptions
  from the objective propagate, leave the last accepted point in x bit for
  bit, and the solver works afterwards. Invalid `Options` and $n > 2^{30}$ are
  rejected.
- **Concurrency.** Four threads, each with its own stream and solver,
  reproduce the sequential results bit for bit.

## Batched tests (`test_batched`)

The problem set is 13 MINPACK-2 instances: all five problems with several
parameter values (ecc, $\lambda$ or $c$), at one grid size, solved through `slots`
slots.

- **Same minimum.** With 5 slots (so slots are refilled and compacted
  throughout), run to the noise floor, every problem's f matches `Solver`'s to
  $10^{-5}$ relative. Observed: $\le 1.2 \times 10^{-7}$, most identical.
- **Same path.** After one iteration the batched and single iterates are
  bitwise identical. After three (the first that use the history, $\rho$ and $\gamma$),
  they agree to 8e-8 relative. Further out they separate at a rate set by the
  conditioning, ~1e-4 after 15 steps on DPJB, which is why the test stops at
  three.
- **Bookkeeping.**
  - Every problem is finalised exactly once.
  - `BatchStats` equals the sum of the per-problem `Result`s.
  - `evaluate` always sees a dense batch (`slot[e] == e`).
  - Every row handed to a callback is 16-byte aligned, and its padding is
    still zero when the problem finishes.
  - f and $\lVert \nabla f \rVert_\infty$ in each `Result` are those of the point handed to
    `finalize`, whatever the stopping rule, and the gradient handed with it
    is the gradient at that point, bit for bit.
- **Edge cases.** 1 slot, more slots than problems, 64 slots, no problems,
  `max_iterations = 0`, dimensions that are not a multiple of 4.
  Caller-provided device and host workspaces give the same bits. An objective
  that keeps per-slot state stays consistent through `move()`. A fused
  objective kernel with a per-problem minimiser recovers every minimiser, and
  the same objective written as one matrix (`gather_x`, `scatter_g`) gives the
  same bits. Exceptions propagate. $n > 2^{30}$ is rejected.
- **Line-search options.** With `interpolate`, `restart_on_failure` or both,
  run to the noise floor, every problem's f matches `Solver`'s with the same
  options to $10^{-5}$ relative (observed: $\le 1.2 \times 10^{-7}$). On the
  once-wrong gradient above, the defaults end every problem
  `LineSearchFailed` and either option makes every problem converge.
- **NaN gradient.** An all-NaN gradient ends `LineSearchFailed`, never
  `Converged`, and `grad_inf` reports the NaN.
- **fp16 history.** Every problem reaches the float32 run's f to $10^{-4}$
  relative (observed: $4 \times 10^{-6}$), the iterates do differ (the option is in
  effect), the workspace shrinks by half the history, and `Solver` rejects
  the option.

## Fortran cross-check (`test_fortran`)

```bash
cmake -S . -B build -DFLASH_LBFGS_FORTRAN_CHECK=ON \
      -DMINPACK2_SOURCE_DIR=/path/to/MINPACK-2/tprobs     # or omit to download
```

This needs `gfortran`. Without `MINPACK2_SOURCE_DIR`, the build downloads the
Fortran from https://github.com/jacobwilliams/MINPACK-2. The sources are not
redistributed with this library.
