```{toctree}
:maxdepth: 2

   algorithm
   api
   batched
   performance
   testing
```

# Writing a batched objective

`BatchedSolver` pays off when the problems' objectives share work, typically
when every problem multiplies its own parameters against the same large data.
Evaluating P problems one at a time then streams the data P times. Evaluating
them together streams it once, as one GEMM whose other operand holds all P
parameter vectors. Fitting one model per class, per output or per variable
against a shared dataset is the typical case: each model is an independent
problem whose objective is a GEMM against the same data matrix, and with a
few dozen problems per GEMM the GPU's matrix units are finally busy.

If your problems share nothing, a `BatchedSolver` still saves kernel launches
(one launch per vector operation for all slots), but the larger win comes from
the objective.

## The contract

The solver owns every problem's vectors. A callback gets a `Batch` that names
the entries to work on and points at their vectors on the device:

```cpp
struct Batch {
    int    n;                    // problem dimension
    int    size;                 // entries in this call
    int    slot[kMaxSlots];      // entry e is held in slot slot[e] ...
    int    problem[kMaxSlots];   // ... and is problem problem[e]
    float* x[kMaxSlots];         // its point
    float* g[kMaxSlots];         // its gradient (null in initialize)
};
```

**Rows.** `x[e]` and `g[e]` are rows of `n` floats, each 16-byte aligned and
followed by zeros up to `padded_size(n)` (n rounded up to a multiple of 4). You
may read the padding, which is zero, so a kernel can load whole `float4`s. Never
write anything other than zero into it: the solver's vector kernels run over
the padding and include it in every dot product. The rows of different entries
are not contiguous. A problem's rows also change from round to round, because
accepting a step swaps two buffers instead of copying the new point over the
old one. Use a pointer only during the callback that received it.

**`evaluate(b, f, stream)`** (required). For every entry e, compute f and its
gradient at `x[e]`. Write the gradient to `g[e]` (its first `n` floats) and the
value to `f[e]`. `x[e]` is read-only. Two guarantees make batch-wide objectives
straightforward:

- the entries are always the active slots `0 … size−1`, in order
  (`slot[e] == e`), so scratch indexed by `e` is dense;
- `size` only shrinks once the queue of problems runs out, as slots go idle.
  The objective sees `size == slots` for most of a long run.

The gradient rows and `f` are overwritten every round, so you need not zero
them. Anything you accumulate into scratch of your own needs zeroing.

**`finalize(b, results, stream)`** (required). Problems have stopped. `x[e]`
holds problem `problem[e]`'s last accepted point, `g[e]` the gradient there,
and `results[e]` (host memory) its `Result`. Copy what you need, on `stream` or
synchronously: the solver reuses the slot for the next problem right after
this call returns. `finalize` gets the *accepted* points, `evaluate` the
*trial* points.

**`initialize(b, stream)`** (optional). Write problem `problem[e]`'s starting
point into `x[e]`. The default writes zeros. The solver evaluates the starting
point where you wrote it.

**`move(from, to, stream)`** (optional). When problems finish, the solver
compacts the active slots by moving the problem in the highest active slot
into the free one. All of the solver's own state moves with it. Override
`move` only if your objective keeps state per *slot*: data that persists
across rounds and is indexed by slot rather than by problem.

## A kernel pattern

Pass the `Batch` to your kernels by value and let `blockIdx.y` pick the entry:

```cpp
__global__ void k_gradient(flash_lbfgs::Batch b, float* __restrict__ f /* , ... */) {
    const int e = blockIdx.y, p = b.problem[e];
    const float* x = b.x[e];
    float*       g = b.g[e];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < b.n;
         i += gridDim.x * blockDim.x) {
        /* ... problem p's coordinate i: read x[i], write g[i] ... */
    }
}
// launch: k_gradient<<<dim3(blocks_per_entry, b.size), 256, 0, stream>>>(b, f);
```

A `Batch` is about 1.5 KiB, well within the kernel parameter limit. Size
`blocks_per_entry` so that `blocks_per_entry * b.size` covers the GPU a few
times over. The solver's own vector kernels use
`min(ceil(padded_size(n) / 1024), 8 * SMs / size)`.

For a reduction to f, either reduce each entry within one block and write
`f[e]` directly (deterministic), or combine block partial sums with
`atomicAdd` into zeroed scratch and write `f[e]` from a later kernel.

## A GEMM pattern

The points of a batch are separate rows, not one matrix. To evaluate them with
one GEMM, stack them first. `gather_x(b, X, ld, stream)` copies `x[e]` into row
`e` of a (size × ld) row-major matrix `X` of your own, and `scatter_g(b, G, ld,
stream)` copies row `e` of a gradient matrix back into `g[e]`. For a shared data
matrix A ($m \times n$, row-major), the scores of every active problem against
every data row are then:

```cpp
flash_lbfgs::gather_x(b, X, n, stream);
// Z (size x m, row-major) = X (size x n) * A^T
cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, b.size, n,
            &one, A, n, X, n, &zero, Z, m);
```

The gradient comes back as a second GEMM against the same A, into a matrix
`G`, followed by `scatter_g(b, G, n, stream)`. See
[`examples/batched_logistic.cu`](../examples/batched_logistic.cu) for the
full objective. Bind your cuBLAS handle to the stream the callback receives.

The two copies cost one extra pass over the points and the gradients per round.
That is small next to a GEMM and next to the solver's own work. If the
objective converts the points anyway (rounding to fp16 for tensor-core GEMMs,
or transposing), write a kernel that reads `x[e]` directly and does both in
one pass. Do the same when reading the GEMM's output back into `g[e]`.

## Choosing the number of slots

More slots make wider GEMMs and fewer rounds, but cost memory and cache:

- **Memory.** `workspace_bytes(n, slots)` ≈ $(5 + 2m) \cdot \text{slots} \cdot n' \cdot 4$ bytes,
  with $n'$ = `padded_size(n)`, plus whatever your objective keeps per slot.
  With `fp16_history` the $2m$ history vectors take half: $(5 + m) \cdot \text{slots} \cdot n' \cdot 4$.
- **Cache.** Every two-loop step streams the slots' search directions and one
  history vector per slot. When `directions_bytes()` fits in L2 (or in a
  persisting-L2 window over `directions()`), the recursion's read-modify-write
  of the directions stays in cache. When the objective's GEMMs dominate
  instead, more slots usually win even past that point. Measure both on
  your own problems.
- **Tail.** When fewer problems remain than slots, the batch shrinks. With
  far more problems than slots this tail is a small part of the run.

## Half-precision history

With `Options::fp16_history` the solver stores its $(s, y)$ correction pairs in
IEEE half precision and computes everything else in float32. On large problems
the two-loop recursion is bandwidth-bound: each of its $2c + 1$ passes streams
one history vector per slot. Halving those bytes is the largest single speed-up
available without changing the objective. The cost is accuracy. Each pair is
rounded to 11 significant bits, so the directions, and with them the iterates,
differ from the float32 run by more than rounding noise. Entries beyond
$\pm 65504$ overflow to infinity. Use it only after you have checked, on your
own problems, that the solutions are still as good as you need.

## Pitfalls

- **Synchronisation.** Queue every callback's work on the stream it is given.
  If you use a stream of your own, make the solver's stream wait for it (an
  event), because the solver reads `f` right after `evaluate` returns plus one
  synchronisation of *its* stream.
- **Starting-point uploads.** If `initialize` copies from host memory with
  `cudaMemcpyAsync`, the source must stay valid until the stream reaches the
  copy. Pinned memory, or a synchronous copy, avoids surprises.
- **Writing past n.** A kernel that stores whole `float4`s into `g[e]` covers
  the padding too, and must store zeros there. A nonzero pad does not crash
  anything. It silently bends that problem's search directions.
- **Keeping row pointers.** `x[e]` and `g[e]` are valid only for the call that
  received them. Index anything you keep across rounds by `problem[e]` or
  `slot[e]`, never by address.
- **Large n with few slots.** One problem with a huge n does not benefit from
  batching; use `Solver`.
