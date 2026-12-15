```{toctree}
:maxdepth: 2

   algorithm
   api
   batched
   performance
   testing
```

# API reference

Everything is in namespace `flash_lbfgs`. Include `<flash_lbfgs/flash_lbfgs.hpp>`
for the whole API, or one of `types.hpp`, `solver.hpp`, `batched.hpp` and
`version.hpp`.

- [Options](#options)
- [Status, Result](#status-result)
- [Errors](#errors)
- [Solver](#solver)
- [BatchedSolver](#batchedsolver)
- [BatchObjective and Batch](#batchobjective-and-batch)
- [BatchStats](#batchstats)
- [Streams, memory and threads](#streams-memory-and-threads)
- [Version](#version)

---

## Options

```cpp
struct Options {
    int     history        = 8;
    int     max_iterations = 100;
    float   gtol           = 1e-3f;
    float   ftol           = 1e-9f;
    int     stall_patience = 5;
    float   armijo_c1      = 1e-4f;
    float   backtrack      = 0.5f;
    int     max_linesearch = 10;
    float   min_step       = 1e-9f;
    bool    interpolate    = false;
    bool    restart_on_failure = false;
    TwoLoop two_loop       = TwoLoop::Auto;
    bool    fp16_history   = false;
};
void validate(const Options&);   // throws std::invalid_argument
```

| field | meaning | valid |
|---|---|---|
| `history` | correction pairs kept ($m$); memory is $2m$ vectors | $\ge 1$ |
| `max_iterations` | accepted steps before `MaxIterations`; 0 evaluates f at x0 and stops | any |
| `gtol` | stop with `Converged` when $\lVert \nabla f \rVert_\infty \le$ gtol; a negative value never converges | not NaN |
| `ftol` | an iteration is *flat* when $\lvert f_\text{prev} - f \rvert \le \text{ftol}\,(\lvert f \rvert + 1)$ | $\ge 0$ |
| `stall_patience` | flat iterations in a row before `Stalled`; $\le 0$ disables the net | any |
| `armijo_c1` | sufficient-decrease constant: accept $f(x + \alpha d) \le f(x) + c_1 \alpha \nabla f^\top d$ | (0, 1) |
| `backtrack` | step shrink factor after a rejected trial | (0, 1) |
| `max_linesearch` | objective evaluations per line search | $\ge 1$ |
| `min_step` | the line search gives up once $\alpha$ falls below this | $\ge 0$ |
| `interpolate` | after a rejected trial at step $\alpha$, try the minimiser of the quadratic through $f(0)$, $f'(0)$, $f(\alpha)$, clamped to $[0.1\alpha, \text{backtrack}\cdot\alpha]$, instead of backtrack·$\alpha$ | |
| `restart_on_failure` | when a line search fails with pairs in memory, drop them and search once along $-g$ before reporting `LineSearchFailed` | |
| `two_loop` | `Solver` only: `Auto`, `Cooperative` or `Fused` (below) | |
| `fp16_history` | `BatchedSolver` only: keep the $(s, y)$ pairs in IEEE half precision (below) | `Solver` rejects `true` |

$\lVert \nabla f \rVert_\infty$ does not grow
with the dimension, so a `gtol` calibrated on one problem carries over to
larger ones. With a single-precision objective, values of `gtol` below about
$10^{-5}$ × (the gradient's scale) are usually below the noise floor. Such runs end
`Stalled` or `LineSearchFailed`, at the minimum as well as float allows.
[The algorithm](algorithm.md) defines each rule exactly.

`interpolate` and `restart_on_failure` make the line search sturdier. A run
that would end `LineSearchFailed` with the defaults, because a trial is far
too long or because a stored pair misleads the direction, then usually goes
on to converge. Neither adds work to an evaluation; a restart costs the
evaluations of one more search. They are off by default, so results with
default options are unchanged.

`fp16_history` halves the history's memory and the bytes every step of the
two-loop recursion streams, the largest cost of a round once the problems are
large. It is an approximation, not a faster way to compute the same thing:
each pair is rounded to 11 significant bits before it is used, the iterates
leave the float32 ones after the first stored pair, and entries beyond
$\pm 65504$ overflow. Validate it on your problems before relying on it.

`TwoLoop` selects how `Solver` computes the search direction:

| | |
|---|---|
| `Auto` | `Cooperative` where the device supports cooperative launch, else `Fused` |
| `Cooperative` | the whole two-loop recursion as one cooperative kernel, its dot products as grid-wide reductions; falls back to `Fused` when unsupported |
| `Fused` | per step, one cuBLAS dot plus one fused update kernel; bitwise reproducible run to run |

The two give the same direction up to summation order. `Cooperative` has the
lower latency, but its kernel occupies the whole GPU while it runs. Prefer
`Fused` when many solvers share a GPU on separate streams, or when results
must be reproducible bit for bit.

## Status, Result

```cpp
enum class Status { Converged, Stalled, MaxIterations, LineSearchFailed };
const char* to_string(Status);                 // "converged", "stalled", ...
std::ostream& operator<<(std::ostream&, Status);

struct Result {
    Status status;
    int    iterations;    // accepted steps
    int    evaluations;   // objective evaluations, the one at x0 included
    float  f;             // f at the returned point
    float  grad_inf;      // ||grad f||_inf at the returned point
};
```

`f` and `grad_inf` always describe the point the solver returns, whatever the
stopping rule. After `LineSearchFailed` that point is the last accepted
iterate. No trial point of the failed search is kept.

## Errors

```cpp
class Error : public std::runtime_error;   // a CUDA or cuBLAS call failed
class OutOfMemory : public Error;          // ... with an allocation failure
```

Invalid arguments (bad `Options`, `n < 1` or $n > 2^{30}$, a workspace too
small or misaligned) throw `std::invalid_argument`. Exceptions thrown by your
objective propagate out of `minimize()`/`solve()` unchanged, and the solver
can be used again afterwards. After an exception `Solver` leaves the last
accepted point in `x`.

## Solver

```cpp
using Objective = std::function<float(const float* x, float* g, cudaStream_t stream)>;

class Solver {
public:
    explicit Solver(int n, const Options& = Options(),
                    cudaStream_t stream = nullptr, cublasHandle_t handle = nullptr);
    Solver(int n, const Options&, cudaStream_t, cublasHandle_t,
           void* workspace, size_t workspace_bytes);

    Result minimize(const Objective& objective, float* x);

    int            size() const noexcept;
    const Options& options() const noexcept;
    cudaStream_t   stream() const noexcept;
    bool           cooperative() const noexcept;

    static size_t workspace_bytes(int n, const Options& = Options());
};
```

**Construction.** A solver is for problems of dimension `n`. All of its work
goes to `stream`, or to the legacy default stream if that is null. Its
workspace (`workspace_bytes(n, options)`, about $(4 + 2m) \cdot n \cdot 4$ bytes) is
either allocated stream-ordered (`cudaMallocAsync`) on that stream and freed
the same way when the solver is destroyed, or provided by you: device memory,
256-byte aligned, at least `workspace_bytes` bytes, alive as long as the
solver. Constructing a solver does not synchronise the device. With a
`handle` it creates nothing. Without one it creates its own cuBLAS handle.
`stream` and `handle` must outlive the solver. A solver can be moved but not
copied, and it can minimise any number of times.

**`minimize(objective, x)`.** `x` is a device array of `n` floats holding the
starting point. On return it holds the last accepted point. The objective is
called with a device point `x` (read-only, valid until the next call) and a
device gradient buffer `g` of `n` floats. It writes $\nabla f(x)$ into `g` and
returns f(x) on the host. It may leave its kernels queued on `stream` as long
as `g` is complete when the work queued on `stream` is. `minimize` returns once
the result is in `x` and `stream` is idle.

**cuBLAS handle.** The solver's own dot products run in
`CUBLAS_POINTER_MODE_DEVICE`, so their results stay on the GPU. A handle you
pass in is bound to the solver's stream for the duration of `minimize`. The
objective runs with the pointer mode the handle had on entry and may change
it freely: the solver sets its own mode again after every objective call.
On return the handle has the stream and
pointer mode it had on entry. Sharing a handle with your objective is
therefore safe, and avoids creating a second one.

**`cooperative()`** reports whether the two-loop recursion runs as one
cooperative kernel (see `TwoLoop`).

## BatchedSolver

```cpp
constexpr int kMaxSlots = 64;

class BatchedSolver {
public:
    BatchedSolver(int n, int slots, const Options& = Options(), cudaStream_t stream = nullptr);
    BatchedSolver(int n, int slots, const Options&, cudaStream_t,
                  void* workspace, size_t workspace_bytes,
                  void* host_workspace = nullptr, size_t host_workspace_bytes = 0);

    BatchStats solve(BatchObjective& objective, int problems);

    int            size() const noexcept;      // n
    int            slots() const noexcept;
    const Options& options() const noexcept;
    cudaStream_t   stream() const noexcept;
    float*         directions() const noexcept;
    size_t         directions_bytes() const noexcept;

    static size_t workspace_bytes(int n, int slots, const Options& = Options());
    static size_t host_workspace_bytes(int slots, const Options& = Options());
};
```

**Construction.** A solver for problems of dimension `n`, at most `slots`
($1 \dots 64$) of them in flight. `options.two_loop` is ignored: the batched solver
has its own fused kernels. The device workspace is about
$(5 + 2m) \cdot \text{slots} \cdot n' \cdot 4$ bytes, where $n'$ = `padded_size(n)` is $n$
rounded up to a multiple of 4 (with `fp16_history`, $(5 + m) \cdot \text{slots} \cdot n' \cdot 4$).
The host workspace is a few KiB of page-locked
memory for the per-round read-backs. If you don't provide it, the solver
allocates its own with `cudaHostAlloc`. Allocating page-locked memory
synchronises the device, so an application that constructs solvers often
while other streams are busy should pass a buffer it keeps.
`stream` must outlive the solver.

**`solve(objective, problems)`** solves problems `0 … problems−1` and returns
once every one has been finalised and the stream is idle. Each problem is run
with the same algorithm and `Options` as `Solver`. The objective sees each
problem through its slot: see below. A solver can `solve` any number of times.

**`directions()`** is the (slots, `padded_size(n)`) search-direction matrix. Every step of
the two-loop recursion reads and rewrites it, so when it fits it is the
buffer worth pinning in L2 with a `cudaAccessPolicyWindow` on the solver's
stream. It is valid for the solver's lifetime.

## BatchObjective and Batch

```cpp
constexpr int padded_size(int n);   // n rounded up to a multiple of 4; host and device

struct Batch {
    int    n;                    // dimension of every problem
    int    size;                 // entries
    int    slot[kMaxSlots];      // entry e is held in slot slot[e] ...
    int    problem[kMaxSlots];   // ... and is problem problem[e]
    float* x[kMaxSlots];         // its point (device)
    float* g[kMaxSlots];         // its gradient (device; null in initialize)
};

class BatchObjective {
public:
    virtual void initialize(const Batch&, cudaStream_t);
    virtual void evaluate(const Batch&, float* f, cudaStream_t) = 0;
    virtual void finalize(const Batch&, const Result* results, cudaStream_t) = 0;
    virtual void move(int from, int to, cudaStream_t);
};

void gather_x(const Batch&, float* dst, int ld, cudaStream_t);         // x[e] -> row e of dst
void scatter_g(const Batch&, const float* src, int ld, cudaStream_t);  // row e of src -> g[e]
```

A callback receives a `Batch` listing the entries to work on. Entry `e` is
problem `problem[e]`, held in slot `slot[e]`, and `x[e]` and `g[e]` point at
its vectors. `Batch` is trivially copyable and fits a kernel parameter, so
pass it to your kernels by value.

**Rows.** Each vector is a row of `n` floats, 16-byte aligned and followed by
zeros up to `padded_size(n)` floats. Read the padding if that is convenient
(it is zero), but never write anything other than zero into it: the solver's
vectorised kernels run over it, and a nonzero pad corrupts every dot product
of that problem. Rows of different entries are not contiguous, and a
problem's rows change from round to round (the solver swaps buffers rather
than copying vectors), so a pointer is valid only during the callback that
received it.

| callback | when | what to do |
|---|---|---|
| `initialize(b, s)` | a problem enters a slot | write its starting point into `x[e]`. The default writes zeros. |
| `evaluate(b, f, s)` | once per round | for every entry, write $\nabla f$ at `x[e]` into `g[e]`, and f into `f[e]` (device memory). `x[e]` is read-only. The entries are always the active slots `0 … size−1` in order (`slot[e] == e`), so the batch is dense. |
| `finalize(b, results, s)` | problems have stopped | `x[e]` is problem `problem[e]`'s solution, `g[e]` the gradient there (both read-only), and `results[e]` (host memory, valid during the call) its outcome. Copy out what you need: the slot is reused right after. |
| `move(from, to, s)` | compaction | the problem in slot `from` now lives in slot `to`. Only an objective with per-slot state of its own needs this. The default does nothing. |

Queue the work of every callback on the stream passed in. The solver
synchronises that stream before it reads `f`. Per-problem data should be
indexed by `problem[e]`, per-slot scratch by `slot[e]`.

**`gather_x` / `scatter_g`** are for objectives that want the batch as one
matrix, typically for one GEMM over every entry: `gather_x` copies each `x[e]`
into row `e` of the (size, ld) row-major matrix `dst`, `scatter_g` copies row
`e` of `src` into `g[e]`. Both copy `n` floats per row ($\text{ld} \ge n$) on the
given stream. [Writing a batched objective](batched.md) has patterns and
pitfalls.

## BatchStats

```cpp
struct BatchStats {
    int    slots;                  // problems in flight at once
    long   rounds;                 // evaluate() calls
    long   evaluations;            // problem evaluations, summed over rounds
    long   iterations;             // accepted steps, summed over problems
    int    converged, stalled, max_iterations, line_search_failed;
    double f_sum;                  // final f, summed over problems
};
```

`evaluations / rounds` is the average number of problems per evaluation, which
is how well the batch was used.

## Streams, memory and threads

- **One stream per solver.** Everything a solver does is ordered on its
  stream, including stream-ordered allocation and freeing of a workspace it
  owns. Several solvers on different streams run concurrently. Neither
  constructing nor destroying a solver synchronises the device, with two
  exceptions: a `BatchedSolver` allocates page-locked memory when you give it
  no host workspace, and a `Solver` without a handle creates one.
- **Synchronisation points.** `Solver` waits for its stream twice per
  iteration, to read $\lVert \nabla f \rVert_\infty$ and $\nabla f^\top d$, plus a third time if the direction has
  to fall back to steepest descent. Returning f to the host is the objective's
  own synchronisation, once per evaluation. `BatchedSolver` waits once per
  round for the objective values, and once more in rounds where problems start
  a new iteration. `minimize()` returns once the point is in `x`, `solve()`
  once the work queued by `finalize()` has completed.
- **Threads.** A solver is not thread-safe: use it from one thread at a time.
  Different solvers can run concurrently in different threads, with different
  streams. Results then equal sequential runs bit for bit on the deterministic
  paths (the tests check this).
- **Determinism.** `Solver` with `TwoLoop::Fused` is bitwise reproducible run
  to run for a deterministic objective. So is `TwoLoop::Cooperative` when
  $n \le 256$, and `BatchedSolver` when `padded_size(n)` $\le 1024$, with or without
  `fp16_history`. Above those sizes the reductions
  combine per-block partial sums with atomics, so the order of the final
  additions, and with it the last bits, varies from run to run.

## Version

```cpp
#define FLASH_LBFGS_VERSION_STRING "0.1.1"   // and _MAJOR, _MINOR, _PATCH
const char* version() noexcept;               // of the library actually linked
```
