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
parameter vectors. massivora's plmDCA is the motivating case. Each site of a
protein alignment is an independent problem whose objective is two GEMMs
against the same one-hot alignment matrix, and with 24 sites per GEMM the
tensor cores are finally busy.

If your problems share nothing, a `BatchedSolver` still saves kernel launches
(one launch per vector operation for all slots), but the larger win comes from
the objective.

## The contract

The solver owns three (slots, n) row-major device arrays: the trial points
`x`, the gradients `g`, and an objective value per slot `f`. Your objective
works on rows of them, named by a `Batch`:

```cpp
struct Batch {
    int n;                     // problem dimension (the row length)
    int size;                  // entries in this call
    int slot[kMaxSlots];       // entry e -> row slot[e] ...
    int problem[kMaxSlots];    // ... holding problem problem[e]
};
```

**`evaluate(b, x, g, f, stream)`** (required). For every entry e, compute
f and its gradient at `x + slot[e]*n`. Write the gradient to
`g + slot[e]*n` and the value to `f[slot[e]]`. Two guarantees make
GEMM-style objectives straightforward:

- the entries are always the active slots `0 … size−1`, in order
  (`slot[e] == e`), so rows `0 … size−1` of `x` are exactly the points to
  evaluate, contiguous, and nothing else;
- `size` only shrinks once the queue of problems runs out, as slots go idle.
  The objective sees `size == slots` for most of a long run.

The gradient rows and `f` are overwritten every round, so you need not zero
them. Anything you accumulate into scratch of your own needs zeroing.

**`finalize(b, x, results, stream)`** (required). Problems have stopped.
Row `slot[e]` of `x` holds problem `problem[e]`'s last accepted point, and
`results[e]` (host memory) holds its `Result`. Copy what you need, on
`stream` or synchronously: the solver reuses the slot for the next problem
right after this call returns. Note that `finalize` gets the *accepted*
points `x`, while `evaluate` gets the *trial* points. Both are passed as `x`.

**`initialize(b, x, stream)`** (optional). Write problem `problem[e]`'s
starting point into row `slot[e]` of `x`. The default writes zeros. The
solver copies the starting point into the trial array itself.

**`move(from, to, stream)`** (optional). When problems finish, the solver
compacts the active slots by moving the problem in the highest active slot
into the free one. All of the solver's own state moves with it. Override
`move` only if your objective keeps state per *slot*: data that persists
across rounds and is indexed by slot rather than by problem.

## A kernel pattern

Pass the `Batch` to your kernels by value and let `blockIdx.y` pick the entry:

```cpp
__global__ void k_residuals(flash_lbfgs::Batch b, const float* __restrict__ X,
                            float* __restrict__ out, /* ... */) {
    const int e = blockIdx.y;
    const int s = b.slot[e], p = b.problem[e];
    const float* x = X + (size_t)s * b.n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < b.n;
         i += gridDim.x * blockDim.x) {
        /* ... work on problem p's coordinate i ... */
    }
}
// launch: k_residuals<<<dim3(blocks_per_entry, b.size), 256, 0, stream>>>(b, x, ...);
```

A `Batch` is 520 bytes, well within the kernel parameter limit. Size
`blocks_per_entry` so that `blocks_per_entry * b.size` covers the GPU a few
times over. The solver's own vector kernels use
`min(ceil(n / 1024), 8 * SMs / size)`.

For a reduction to f, either reduce each entry within one block and write
`f[s]` directly (deterministic), or combine block partial sums with
`atomicAdd` into zeroed scratch and write `f[s]` from a later kernel.

## A GEMM pattern

Rows `0 … size−1` of `x` form a ($\text{size} \times n$) row-major matrix, which cuBLAS
sees as an ($n \times \text{size}$) column-major matrix with leading dimension n. For a
shared data matrix A ($m \times n$, row-major), the scores of every active problem
against every data row are:

```cpp
// Z (size x m, row-major) = X (size x n) * A^T
cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, b.size, n,
            &one, A, n, x, n, &zero, Z, m);
```

The gradient comes back as a second GEMM against the same A. See
[`examples/batched_logistic.cu`](../examples/batched_logistic.cu) for the
full objective, and massivora's `plm_dca_cuda.cuh` (`PllObjective`) for one
that packs the parameters into fp16 for tensor-core GEMMs. Bind your cuBLAS
handle to the stream the callback receives.

## Choosing the number of slots

More slots make wider GEMMs and fewer rounds, but cost memory and cache:

- **Memory.** `workspace_bytes(n, slots)` ≈ $(5 + 2m) \cdot \text{slots} \cdot n \cdot 4$ bytes,
  plus whatever your objective keeps per slot.
- **Cache.** Every two-loop step streams the slots' search directions and one
  history vector per slot. When `slots · n · 4` bytes fit in L2 (or in a
  persisting-L2 window over `directions()`), the recursion runs from cache.
  massivora caps the slots so that they fit its L2 set-aside (but never below
  8) and pins `directions()` with a `cudaAccessPolicyWindow`.
- **Tail.** When fewer problems remain than slots, the batch shrinks. With
  far more problems than slots this tail is a small part of the run.

## Pitfalls

- **Synchronisation.** Queue every callback's work on the stream it is given.
  If you use a stream of your own, make the solver's stream wait for it (an
  event), because the solver reads `f` right after `evaluate` returns plus one
  synchronisation of *its* stream.
- **Starting-point uploads.** If `initialize` copies from host memory with
  `cudaMemcpyAsync`, the source must stay valid until the stream reaches the
  copy. Pinned memory, or a synchronous copy, avoids surprises.
- **Large n with few slots.** One problem with a huge n does not benefit from
  batching; use `Solver`.
