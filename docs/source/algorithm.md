```{toctree}
:maxdepth: 2

   algorithm
   api
   batched
   performance
   testing
```

# The algorithm

Both solvers run the same limited-memory BFGS method with a backtracking
Armijo line search. This page states it exactly as the code computes it, so
that results can be interpreted and reproduced.

:::{note}
x is the current iterate, $g = \nabla f(x)$, m = `Options::history`, and
$(s_i, y_i, \rho_i)$ are the stored correction pairs, newest last. Every quantity is a
32-bit float. The constants 1e-12, 1e-30 and the first-step rule are fixed in
the code; everything else is an `Options` field.
:::

## Minimisation

The pseudocode for minimization is as below:

```
evaluate f(x0), g(x0)
for k = 0, 1, ...:
    if k == max_iterations:            stop: MaxIterations
    if ||g||_inf <= gtol:              stop: Converged

    d = -H g                           (two-loop recursion, below)
    if not (g.d < 0):                  d = -g          (not a descent direction)

    alpha = min(1, 1 / (||g||_inf + 1e-12))   if k == 0 or restarted, else 1
    repeat up to max_linesearch times:
        x_t = x + alpha d;  evaluate f(x_t), g(x_t)
        if f(x_t) <= f(x) + armijo_c1 * alpha * (g.d):  accept, leave the loop
        alpha = backtrack * alpha      (with interpolate: see below)
        if alpha < min_step:  leave the loop
    if no trial was accepted:
        if restart_on_failure and pairs are stored and not restarted:
            drop every pair; restarted = true; start iteration k again
        else:                          stop: LineSearchFailed   (x unchanged)
    restarted = false

    s = x_t - x;  y = g(x_t) - g(x)
    rho = 1/(y.s) if y.s > 1e-12, else 0            (curvature guard)
    store (s, y, rho), dropping the oldest pair once m are stored
    x, g, f = x_t, g(x_t), f(x_t)

    if |f_prev - f| <= ftol * (|f| + 1):  flat += 1  else flat = 0
    if stall_patience > 0 and flat >= stall_patience:  stop: Stalled
```

`Result::iterations` counts accepted steps. `Result::evaluations` counts
every objective call, including x0 and rejected trials. On return, x is the
last accepted point, and `Result::f` and `Result::grad_inf` are f and $\lVert \nabla f \rVert_\infty$
at that point.

### The two-loop recursion

With c stored pairs ($c \le m$), numbered $1 \dots c$ from oldest to newest:

```
q = -g
for i = c, c-1, ..., 1:        alpha_i = rho_i (s_i . q);   q = q - alpha_i y_i
gamma = (s_c.y_c)/(y_c.y_c)  if s_c.y_c > 1e-12 and y_c.y_c > 1e-30,  else 1
r = gamma q
for i = 1, 2, ..., c:          beta = rho_i (y_i . r);       r = r + (alpha_i - beta) s_i
d = r
```

Seeding the recursion with −g gives $d = -Hg$ directly. With no stored pairs
(the first iteration), $d = -g$.

**The guards.** A pair whose curvature $y \cdot s$ is not safely positive gets
$\rho = 0$, so it contributes nothing instead of corrupting the direction. For a
convex f the curvature is positive in exact arithmetic, but rounding in a
single-precision objective can make it zero or negative near the minimum.
For the same reason, $\gamma$ falls back to 1. If the resulting d is still not a
descent direction ($g \cdot d \ge 0$, or NaN), the iteration takes the steepest-descent
direction instead.

### Stopping rules

| status | rule | typical meaning |
|---|---|---|
| `Converged` | $\lVert g \rVert_\infty \le$ `gtol`, checked before each new direction | the requested accuracy was reached |
| `MaxIterations` | `max_iterations` steps accepted | the budget ran out first |
| `Stalled` | `stall_patience` consecutive steps that changed f by at most `ftol`·($\lvert f \rvert + 1$) | f stopped moving: the objective's rounding floor |
| `LineSearchFailed` | no trial in `max_linesearch` evaluations, or before $\alpha <$ `min_step`, satisfied Armijo (with `restart_on_failure`: also not in the search along $-g$ that follows) | at the noise floor, or a gradient inconsistent with f |

`gtol` measures the gradient in the infinity norm, which does not grow with
the dimension. With a float32 objective, $\lVert \nabla f \rVert_\infty$ cannot get much below
$\sim 10^{-5}$–$10^{-4}$ × (its typical scale). A `gtol` below that floor ends runs
`Stalled` or `LineSearchFailed` instead. Those runs are still at the minimum
as well as float allows: on the MINPACK-2 problems such runs agree with the
float64 minima to about 1e-6 relative (see [testing](testing.md)).
`LineSearchFailed` far from that floor, at the first iteration or with a
large $\lVert \nabla f \rVert_\infty$, usually means the gradient does not match f.

### Optional line-search rules

Both are off by default, and both solvers implement them.

**Interpolation** (`Options::interpolate`). A rejected trial at step $\alpha$
gives $f(\alpha)$ in addition to $f(0)$ and $f'(0) = g \cdot d$. The next step is
then the minimiser of the quadratic through the three,
$\alpha^2 f'(0) / \bigl(2 (f(0) + \alpha f'(0) - f(\alpha))\bigr)$, clamped to
$[0.1\alpha, \text{backtrack} \cdot \alpha]$. A NaN $f(\alpha)$ gives
$\text{backtrack} \cdot \alpha$, an infinite one $0.1\alpha$. It reaches an
acceptable step in fewer evaluations when the first trial is far too long.

**Restart** (`Options::restart_on_failure`). A line search that fails while
correction pairs are stored drops them and searches once more along $-g$,
from the scaled first step below. Only if that fails too does the run end
`LineSearchFailed`. Without it, one pair with misleading curvature (from a
noisy gradient, say) can end a run far from the minimum. A restart does not
count as an iteration; its evaluations count in `Result::evaluations`.

### The first step

On the first iteration there is no curvature information and $d = -g$, whose
length can be anything. The first trial step is therefore scaled to move no
coordinate by more than 1: $\alpha = \min(1, 1/\lVert g \rVert_\infty)$. The search along $-g$
after a restart starts the same way. Every other iteration tries the unit
step first, which is the natural step of a quasi-Newton direction.

## What runs where

`Solver`, per iteration:

| step | device | host |
|---|---|---|
| $\lVert g \rVert_\infty$ | `cublasIsamax` + 1-thread kernel | read 1 float |
| $d = -Hg$ | Cooperative: 1 kernel. Fused: 1 kernel ($d = -g$), then per pair 2 × (1 dot + 1 kernel), plus 2 dots + 1 kernel for $\gamma$ | none |
| $g \cdot d$ | `cublasSdot` | read 1 float |
| each trial | 1 kernel for $x_t$, then the objective | the objective returns f |
| accept | 2 kernels (s, y), 1 dot, 1 kernel ($\rho$) | none: x and g swap pointers |

cuBLAS runs in device-pointer mode, so dot products feed the next kernel
without a round trip, and each scalar combination ($\alpha = \rho \cdot \text{dot}$, the
coefficient $\alpha - \rho \cdot \text{dot}$, $\gamma$) is folded into the kernel that uses it. The
cooperative two-loop kernel computes each dot as a grid-wide reduction
(block sums combined with atomics, then `grid.sync()`), so the whole
recursion is a single launch. It needs a grid that is fully resident, which
the solver sizes from the occupancy API.

`BatchedSolver`, per round (all active problems together):

| step | kernels | host |
|---|---|---|
| evaluate | your objective | read f for all slots |
| bookkeeping | none | Armijo test, history ring, stall counter, per slot |
| accept | 1 kernel (s, y, $s \cdot y$, $y \cdot y$) + 1 ($\rho$, $\gamma$); x and g are committed by flipping a bank bit | none |
| new directions | $2c_{\max} + 1$ kernels, one per two-loop step; the last also writes the trial point | read $\lVert g \rVert_\infty$, $g \cdot g$, $g \cdot d$ per slot |
| next trial points | 1 kernel, only for backtracking, first-iteration and steepest-descent slots | none |

The batched two-loop fuses each element-wise update with the next dot
product: step t updates d with the coefficient from the previous dot and, in
the same pass, accumulates the next dot. The recursion for c pairs is then
$2c + 1$ passes over d. $\lVert g \rVert_\infty$, $g \cdot g$ and $g \cdot d$ come out of the first and last passes
at no extra cost. Each launch covers every slot that needs a direction, and a
slot with a shorter history simply idles in the later steps. With history the
step starts at 1, so the last pass also writes the trial point $x + d$; only a
slot whose direction then fails the descent test (and falls back to $-g$)
gets a separate trial-point kernel.

Every vector of a slot is a row padded with zeros to a multiple of 4 floats,
and all of these kernels move `float4`s. A zero pad stays zero under every
element-wise operation and adds nothing to a dot product. The current point
and the trial point (and their gradients) live in two arrays each. A bank bit
per slot says which array holds the current one, so accepting a step flips
the bit instead of copying the trial vectors over the current ones. With
`fp16_history` the $(s, y)$ rows are stored in half precision. Each pair's
$s \cdot y$ and $y \cdot y$, and so $\rho$ and $\gamma$, are computed from the rounded
values that are stored.

## The batched schedule

`BatchedSolver` runs the method above for each problem, interleaved in
rounds:

1. **Evaluate** the pending trial point of every active slot (one objective
   call). For a slot that has just been loaded, the trial point is its
   starting point.
2. For each slot: a fresh slot records f(x0). Otherwise apply the Armijo test.
   If the trial is accepted, update the history and check the stall net and
   the iteration cap. If it is rejected, shrink $\alpha$ and check `max_linesearch`
   and `min_step`.
3. Slots that need a new direction (fresh, or just accepted) run the two-loop
   recursion. The convergence test $\lVert g \rVert_\infty \le$ `gtol` happens here, as in `Solver`.
4. Every slot still running gets its next trial point $x + \alpha d$.
5. Finished problems are handed to `finalize()`. Their slots take the next
   problems from the queue, and the active slots are compacted to the front
   (the last active slot moves into a hole) so they stay `0 … size−1`.

So within each problem the sequence of evaluations, decisions and updates is
exactly that of `Solver`. Only the summation order inside the reductions
differs: `Solver` uses cuBLAS or the cooperative kernel, `BatchedSolver` its
fused passes. Their iterates agree to rounding over the first steps and drift
apart afterwards at a rate set by the conditioning of the problem. Both reach
the same minimum (checked in `tests/test_batched.cu`).

## Numerical behaviour

- **Precision.** Iterates, gradients, history and every reduction are float32
  (except the history with `fp16_history`, an opt-in approximation).
  The library adds no extra precision and expects none from the objective,
  which may accumulate f in double if it wants (the MINPACK-2 test problems
  do).
- **Reproducibility.** The order in which partial sums are combined is fixed
  for cuBLAS dots (the Fused path) and for any reduction done by a single
  block. Where blocks combine with atomics (the Cooperative path for n > 256,
  the batched solver for padded n > 1024), the last bits of a dot product can change
  from run to run, and over many iterations so can the iterates. They do not
  change where they converge. Runs that must be bitwise reproducible should
  use `TwoLoop::Fused` (or small n) and a deterministic objective.
- **Host arithmetic.** The host-side decisions (Armijo, stall) are compiled
  with `-ffp-contract=off`, so they round identically whatever `-march` the
  library is built with.
