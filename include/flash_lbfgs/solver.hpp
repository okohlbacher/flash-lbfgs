// flash_lbfgs/solver.hpp -- L-BFGS for one problem whose objective runs on
// the GPU.
//
// Every vector the method keeps (x, the trial point, two gradients, the
// direction and the 2*m correction vectors) lives on the device, and every
// operation on them is a kernel on the solver's stream. The host only makes
// decisions: per iteration it reads back ||g||_inf, the directional
// derivative and the objective value of each trial point, and nothing else.
//
//     flash_lbfgs::Solver solver(n);
//     flash_lbfgs::Result r = solver.minimize(
//         [&](const float* x, float* g, cudaStream_t s) -> float {
//             my_gradient_kernel<<<grid, block, 0, s>>>(x, g, n);
//             return my_objective_on_host(x, s);   // must leave g complete
//         },
//         d_x);                                    // device, in/out
#pragma once

#include <cuda_runtime_api.h>
#include <cublas_v2.h>

#include <cstddef>
#include <functional>
#include <memory>

#include "flash_lbfgs/types.hpp"

namespace flash_lbfgs {

// f(x) and its gradient. `x` and `g` are device arrays of n floats; the call
// writes grad f(x) into g and returns f(x). Work may be queued on `stream`
// rather than finished, as long as g is complete once the work queued on
// `stream` is. `x` is read-only and stays valid until the next call.
using Objective = std::function<float(const float* x, float* g, cudaStream_t stream)>;

class Solver {
public:
    // A solver for problems of dimension n. All its work is ordered on
    // `stream` (the legacy default stream if null). It uses `handle` for its
    // dot products, or a cuBLAS handle of its own if that is null. The
    // workspace (workspace_bytes(n, options)) is allocated stream-ordered on
    // `stream` now and freed when the solver is destroyed. `stream` and
    // `handle` must outlive the solver.
    explicit Solver(int n, const Options& options = Options(),
                    cudaStream_t stream = nullptr, cublasHandle_t handle = nullptr);

    // The same, but on device memory the caller provides: `workspace` must
    // hold at least workspace_bytes(n, options) bytes, be 256-byte aligned,
    // and outlive the solver.
    Solver(int n, const Options& options, cudaStream_t stream, cublasHandle_t handle,
           void* workspace, size_t workspace_bytes);

    ~Solver();
    Solver(Solver&&) noexcept;
    Solver& operator=(Solver&&) noexcept;
    Solver(const Solver&) = delete;
    Solver& operator=(const Solver&) = delete;

    // Minimise from the starting point in `x` (device, n floats), which
    // receives the last accepted point. Returns once that point is in x and
    // `stream` is idle. Whatever wrote x0 must be complete or ordered before
    // `stream` (note that a non-blocking stream does not wait for the legacy
    // default stream, and that cudaMemcpy from pageable memory may return
    // before the copy lands).
    //
    // A shared cuBLAS handle is left with the stream and pointer mode it had.
    // While the objective runs, the handle is bound to the solver's stream
    // and has the pointer mode it had on entry; the objective may change it,
    // and the solver sets its own after each call. Throws Error (or
    // OutOfMemory) when a CUDA or cuBLAS call fails; exceptions from the
    // objective propagate unchanged, with the last accepted point in x.
    Result minimize(const Objective& objective, float* x);

    int            size() const noexcept;
    const Options& options() const noexcept;
    cudaStream_t   stream() const noexcept;
    // Whether the two-loop recursion runs as a single cooperative kernel.
    bool           cooperative() const noexcept;

    // Device memory a solver of dimension n takes.
    static size_t workspace_bytes(int n, const Options& options = Options());

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace flash_lbfgs
