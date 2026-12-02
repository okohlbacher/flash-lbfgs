```{toctree}
:maxdepth: 2

   algorithm
   api
   batched
   performance
   testing
```

# Performance

## Where the time goes

For most problems an L-BFGS iteration on a GPU is **latency-bound**, not
bandwidth-bound. An iteration is a few dozen tiny vector operations: dot
products, axpys, the line search's trial point. Below a few hundred thousand
variables, each of them finishes faster than the GPU takes to launch it, and
a host round trip costs more again. flash-lbfgs is built to issue as few
launches and round trips as possible:

- **Device-resident scalars.** cuBLAS runs in `CUBLAS_POINTER_MODE_DEVICE`,
  so a dot product's result stays on the GPU and feeds the next kernel
  directly. The host reads back three scalars per iteration ($\lVert \nabla f \rVert_\infty$, $\nabla f^\top d$ and
  the objective of each trial), because those are the ones it needs to make
  decisions.
- **Fused scalar arithmetic.** In the two-loop recursion, $\alpha_i = \rho_i (s_i \cdot q)$, the
  update $q \mathrel{-}= \alpha_i y_i$, and the second loop's $(\alpha_i - \beta_i)$ coefficient are each
  computed inside the kernel that applies them. Each inner step is one dot and
  one kernel, where a straightforward implementation needs a dot, a multiply,
  a negation and an axpy.
- **One kernel for the whole recursion.** Where cooperative launch is
  available, the entire two-loop recursion is a single kernel whose dot
  products are grid-wide reductions separated by `grid.sync()`.
- **No copies on acceptance.** An accepted step swaps the x/x_trial and
  g/g_trial pointers rather than copying vectors.
- **Batched lockstep** (`BatchedSolver`). One launch covers the vector work of
  every problem in flight, the two-loop dot products are fused into the
  passes that produce their operands ($2c + 1$ passes for c pairs), and the
  objective can evaluate all problems together.

## Measurements

### Cost per iteration

NVIDIA H100 PCIe, CUDA 12.8, the GPU otherwise idle, single precision,
history m = 8. Each run takes 100 iterations from the MINPACK-2 standard
starting point with every stopping rule disabled, so the time is the
implementation's, not a stopping rule's. The table gives milliseconds per
iteration, objective included, as the geometric mean over the five problems,
each the median of 7 runs (`bench/bench_minpack2`):

| n | Cooperative two-loop | Fused two-loop | Fused / Cooperative |
|---:|---:|---:|---:|
| 4 096 | 0.122 | 0.203 | 1.67× |
| 16 384 | 0.118 | 0.205 | 1.74× |
| 65 536 | 0.130 | 0.219 | 1.69× |
| 262 144 | 0.173 | 0.279 | 1.61× |
| 1 048 576 | 0.283 | 0.410 | 1.45× |

Up to 65 536 variables the cost hardly changes with n: it is launch and
round-trip latency, which the design above minimises. At a million variables
memory bandwidth starts to dominate, and the cooperative kernel's advantage
narrows.

The cooperative kernel occupies the whole GPU while it runs, so its
advantage holds for one solver at a time. With many solvers on separate
streams sharing a GPU, the Fused path overlaps better.

### Against other GPU L-BFGS implementations

The same problems were run through three other GPU L-BFGS
implementations on the same kind of GPU (an idle H100 PCIe, CUDA 12.8,
m = 8). All four minimised the same CUDA objective. The flash-lbfgs row of
that run agrees with the table above to within 5%.

**Milliseconds per iteration** (same method, median of 5):

| implementation | n = 4 096 | 16 384 | 65 536 | 262 144 | 1 048 576 |
|---|---:|---:|---:|---:|---:|
| **flash-lbfgs** (Cooperative) | **0.126** | **0.126** | **0.135** | **0.181** | **0.294** |
| CudaLBFGS | 0.373 | 0.379 | 0.400 | 0.469 | 0.596 |
| PyTorch `LBFGS` (strong Wolfe) | 0.808 | 0.804 | 0.817 | 0.827 | 0.912 |
| PyTorch `LBFGS` (fixed step) | 0.674 | 0.675 | 0.687 | 0.695 | 0.773 |
| lbfgsb-gpu (cuLBFGSB, no bounds) | 0.479 | 0.499 | 0.546 | 0.772 | 2.497 |

**Time to a common accuracy**, a $\lVert \nabla f \rVert_\infty$ that every implementation reaches,
relative to flash-lbfgs (geometric mean over the five problems):

| n | flash-lbfgs | CudaLBFGS | PyTorch | cuLBFGSB |
|---|---:|---:|---:|---:|
| 16 384 | 1.00× | 2.83× | 5.39× | 3.28× |
| 65 536 | 1.00× | 2.82× | 5.31× | 3.50× |
| 262 144 | 1.00× | 2.49× | 4.18× | 3.53× |

The Armijo backtracking line search is cheaper but weaker than a strong-Wolfe
search. flash-lbfgs needs somewhat more iterations for the same accuracy (on
DSSC at 262 144 variables: 820, against ~700 for PyTorch and cuLBFGSB), and
wins on cost per iteration.

### On massivora's plmDCA problems

`bench/bench_plm` runs massivora's batched pseudo-likelihood objective on real
alignments: one problem per alignment column, $n = q + N q^2$ variables
($q = 21$), 96 evenly spaced columns per alignment, massivora's settings
($m = 8$, gtol $10^{-3}$). GPU time per problem on an H100, summed over the
kernels (the GPU was shared, so wall time was not usable), mean of three runs:

| sequences × columns | n | default options, massivora's slot rule | `Direction::Gram`, 48 slots | + `interpolate` |
|---|---|---|---|---|
| 785 × 1131 | 498 792 | 2.11 ms | 1.85 ms | 1.87 ms |
| 2536 × 1779 | 784 560 | 5.72 ms | 3.92 ms | 3.77 ms |
| 10729 × 1731 | 763 392 | 12.13 ms | 8.24 ms | 8.02 ms |
| 18527 × 1350 | 595 371 | 15.85 ms | 10.12 ms | 9.46 ms |

Iteration counts agree within the run-to-run spread. With the default
options the vector passes of L-BFGS are 51–75% of the GPU time and the
two GEMMs of the objective the rest. massivora's slot rule keeps the search
directions in L2 (8–13 slots for the shallower alignments); `Gram` does not
need that, and the wider batches also make the GEMMs cheaper per problem.
With the default options one column in 96 of three of these alignments ended
`LineSearchFailed` after two iterations, far from its minimum;
`restart_on_failure` brought all of them to `Converged`.

## Measuring it yourself

```bash
cmake -S . -B build -DFLASH_LBFGS_BUILD_BENCH=ON
cmake --build build -j
build/bench/bench_minpack2 --iters 100 --reps 7 --sizes 64,128,256,512,1024
```

`bench_minpack2` reports milliseconds per iteration for both two-loop variants
on every problem and size. Run it on an idle GPU. With several host
synchronisations per iteration, any other process's kernels on the same GPU
add their time slices to every iteration: next to someone else's training
job, the numbers grow 10–20×. A GPU that runs hot for minutes also throttles
its clock, so compare runs made under the same conditions.

`bench_reference`, built alongside it, is for changes to the library itself.
It times the solvers against the original code kept in `tests/reference/`,
alternating which runs first, and reports the median ratio of paired runs.
