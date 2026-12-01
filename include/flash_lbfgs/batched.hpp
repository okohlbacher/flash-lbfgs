// flash_lbfgs/batched.hpp -- many independent L-BFGS problems in lockstep.
//
// For workloads with many problems of the same dimension whose objectives are
// cheaper to evaluate together than one at a time: up to `slots` problems
// advance in rounds, and in every round each active problem has exactly one
// pending trial point. The objective evaluates all of them in one call -- a
// single wide GEMM instead of `slots` narrow ones, say -- and the solver then
// runs each problem's L-BFGS step (Armijo test, history update, two-loop
// recursion, next trial point) with one kernel launch covering every problem
// that needs it.
//
// Problems 0 .. P-1 are fed through the slots in order. When a problem stops,
// its slot is refilled with the next one, and the active slots are compacted
// to 0 .. size-1, so the objective always sees a dense batch.
//
// Each problem follows the same algorithm as Solver, with the same Options;
// only the summation order of the reductions differs (and, with
// Options::fp16_history, the precision of the stored history).
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>

#include "flash_lbfgs/types.hpp"

namespace flash_lbfgs {

// The most slots one BatchedSolver can have.
constexpr int kMaxSlots = 64;

#if defined(__CUDACC__)
#define FLASH_LBFGS_HOST_DEVICE __host__ __device__
#else
#define FLASH_LBFGS_HOST_DEVICE
#endif

// The length of every vector row the solver hands out: n rounded up to a
// multiple of 4 (see Batch). Callable from device code.
FLASH_LBFGS_HOST_DEVICE constexpr int padded_size(int n) noexcept { return (n + 3) & ~3; }

// The problems one callback works on: entry e is problem `problem[e]`, held in
// slot `slot[e]`, and x[e] and g[e] point at its vectors on the device (which
// vectors depends on the callback). Plain data, so it can be passed by value
// to a kernel (blockIdx.y = e is the usual mapping).
//
// Each vector is a row of n floats, 16-byte aligned and followed by zeros up
// to padded_size(n) floats. The padding may be read (it is zero) but never
// written with anything else: the solver's vectorised kernels run over it.
// Rows of different entries are not contiguous, and a problem's rows move
// between rounds (the solver swaps buffers instead of copying vectors), so a
// pointer is valid only for the callback it was handed to.
struct Batch {
    int    n    = 0;            // dimension of every problem
    int    size = 0;            // entries
    int    slot[kMaxSlots];
    int    problem[kMaxSlots];
    float* x[kMaxSlots];
    float* g[kMaxSlots];        // null in initialize()
};

// What one solve() did.
struct BatchStats {
    int    slots = 0;               // problems in flight at once
    long   rounds = 0;              // objective calls
    long   evaluations = 0;         // problem evaluations, summed over rounds
    long   iterations = 0;          // accepted steps, summed over problems
    int    converged = 0;           // problems per Status
    int    stalled = 0;
    int    max_iterations = 0;
    int    line_search_failed = 0;
    double f_sum = 0.0;             // final f, summed over problems
};

// The objective and the problems' starting points and results. Only the
// first n entries of a row belong to the problem; see Batch for the padding.
class BatchObjective {
public:
    virtual ~BatchObjective() = default;

    // Write the starting point of each listed problem into x[e]. The default
    // writes zeros.
    virtual void initialize(const Batch& batch, cudaStream_t stream);

    // f and its gradient at x[e] (read-only), for every entry: write the
    // gradient into g[e] and f into f[e] (device memory, one float per
    // entry). The entries are always the active slots 0 .. size-1 in order
    // (slot[e] == e). Queue the work on `stream`; the solver synchronises it
    // before reading f.
    virtual void evaluate(const Batch& batch, float* f, cudaStream_t stream) = 0;

    // The listed problems have stopped: x[e] holds problem[e]'s last accepted
    // point, g[e] the gradient there (both read-only), and results[e] (host
    // memory, valid for the call) its outcome. Copy out what is needed before
    // returning or on `stream`: the slot is reused right after.
    virtual void finalize(const Batch& batch, const Result* results, cudaStream_t stream) = 0;

    // The problem in slot `from` now lives in slot `to` (compaction). Only an
    // objective that keeps per-slot state of its own needs this.
    virtual void move(int from, int to, cudaStream_t stream);
};

// For objectives that want the batch as one matrix -- one GEMM for every
// entry, say -- rather than as separate rows. gather_x copies x[e] into row e
// of the (batch.size, ld) row-major matrix `dst`; scatter_g copies row e of
// `src` into g[e]. n floats per row, ld >= n; queued on `stream`.
void gather_x(const Batch& batch, float* dst, int ld, cudaStream_t stream);
void scatter_g(const Batch& batch, const float* src, int ld, cudaStream_t stream);

class BatchedSolver {
public:
    // A solver for problems of dimension n, `slots` (1 .. kMaxSlots) at a
    // time. The workspace (workspace_bytes(n, slots, options)) is allocated
    // stream-ordered on `stream` now and freed when the solver is destroyed;
    // `stream` must outlive the solver. options.two_loop is ignored.
    BatchedSolver(int n, int slots, const Options& options = Options(),
                  cudaStream_t stream = nullptr);

    // The same, on caller-provided memory, so that constructing a solver
    // allocates nothing: `workspace` is device memory of at least
    // workspace_bytes(n, slots, options) bytes, 256-byte aligned;
    // `host_workspace` (optional) is page-locked host memory of at least
    // host_workspace_bytes(slots, options) bytes for the per-round
    // read-backs. Without it the solver allocates its own -- and allocating
    // page-locked memory synchronises the device, which matters when other
    // streams share it. Both must outlive the solver.
    BatchedSolver(int n, int slots, const Options& options, cudaStream_t stream,
                  void* workspace, size_t workspace_bytes,
                  void* host_workspace = nullptr, size_t host_workspace_bytes = 0);

    ~BatchedSolver();
    BatchedSolver(BatchedSolver&&) noexcept;
    BatchedSolver& operator=(BatchedSolver&&) noexcept;
    BatchedSolver(const BatchedSolver&) = delete;
    BatchedSolver& operator=(const BatchedSolver&) = delete;

    // Solve problems 0 .. problems-1. Returns when every problem has been
    // finalised and the work queued for them has completed. Throws Error (or
    // OutOfMemory) when a CUDA call fails; exceptions from the objective
    // propagate unchanged.
    BatchStats solve(BatchObjective& objective, int problems);

    int            size() const noexcept;     // n
    int            slots() const noexcept;
    const Options& options() const noexcept;
    cudaStream_t   stream() const noexcept;

    // The search directions, (slots, padded_size(n)) contiguous. Every
    // two-loop step reads and rewrites them while streaming one history
    // vector past, so they are the buffer worth keeping in L2
    // (cudaAccessPolicyWindow) when they fit.
    float* directions() const noexcept;
    size_t directions_bytes() const noexcept;

    static size_t workspace_bytes(int n, int slots, const Options& options = Options());
    static size_t host_workspace_bytes(int slots, const Options& options = Options());

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace flash_lbfgs
