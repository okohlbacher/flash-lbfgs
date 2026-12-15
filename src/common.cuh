// common.cuh -- error checking and workspace carving shared by both solvers.
// Internal: not installed.
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <string>

#include "flash_lbfgs/types.hpp"

namespace flash_lbfgs {
namespace detail {

[[noreturn]] inline void throw_cuda(cudaError_t e, const char* what, int line) {
    const std::string msg = std::string("flash_lbfgs: ") + what + ": " +
                            cudaGetErrorString(e) + " (" + __FILE__ + ":" +
                            std::to_string(line) + ")";
    if (e == cudaErrorMemoryAllocation) throw OutOfMemory(msg);
    throw Error(msg);
}

inline void check_cuda(cudaError_t e, const char* what, int line) {
    if (e != cudaSuccess) throw_cuda(e, what, line);
}

inline void check_cublas(cublasStatus_t s, const char* what, int line) {
    if (s == CUBLAS_STATUS_SUCCESS) return;
    const std::string msg = std::string("flash_lbfgs: cuBLAS ") + what +
                            " failed with status " + std::to_string((int)s) + " (line " +
                            std::to_string(line) + ")";
    if (s == CUBLAS_STATUS_ALLOC_FAILED) throw OutOfMemory(msg);
    throw Error(msg);
}

#define FLASH_CUDA(x)   ::flash_lbfgs::detail::check_cuda((x), #x, __LINE__)
#define FLASH_CUBLAS(x) ::flash_lbfgs::detail::check_cublas((x), #x, __LINE__)
// After a batch of kernel launches: report a failed launch.
#define FLASH_LAUNCHED() ::flash_lbfgs::detail::check_cuda(cudaGetLastError(), "kernel launch", __LINE__)

// Largest n either solver accepts: it keeps every grid-stride index, and
// n + 3 for the padded row length, inside int.
constexpr int kMaxN = 1 << 30;

// The step to try after trial step t was rejected with objective f_t; f0 and
// gtd (< 0) are f and its directional derivative at t = 0. Without
// Options::interpolate, backtrack * t. With it, the minimiser of the
// quadratic through f(0), f'(0), f(t), clamped to [0.1 t, backtrack * t]; a
// NaN f_t gives backtrack * t, an infinite one 0.1 t.
inline float next_step(const Options& o, float t, float f0, float gtd, float f_t) {
    if (!o.interpolate) return t * o.backtrack;
    const float tq = -gtd * t * t / (2.0f * (f_t - f0 - gtd * t));
    if (!(tq >= 0.1f * t)) return (tq == tq) ? 0.1f * t : t * o.backtrack;
    return tq < o.backtrack * t ? tq : o.backtrack * t;
}

constexpr size_t kAlign = 256;

inline size_t align_up(size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

// Hands out consecutive 256-byte aligned pieces of one device allocation.
// With base == nullptr it only adds up the sizes, so the same sequence of
// take() calls both sizes and carves a workspace.
class Carver {
public:
    explicit Carver(void* base = nullptr) : base_(static_cast<char*>(base)) {}
    template <class T> T* take(size_t count) {
        const size_t off = used_;
        used_ += align_up(count * sizeof(T));
        return base_ ? reinterpret_cast<T*>(base_ + off) : nullptr;
    }
    size_t used() const { return used_; }
private:
    char*  base_;
    size_t used_ = 0;
};

// A workspace the solver either owns (stream-ordered allocation on its
// stream) or borrows from the caller.
class Workspace {
public:
    Workspace() = default;
    Workspace(size_t bytes, cudaStream_t stream) : stream_(stream), owned_(true) {
        FLASH_CUDA(cudaMallocAsync(&ptr_, bytes > 0 ? bytes : 1, stream));
    }
    Workspace(void* ptr, size_t bytes, size_t need) : ptr_(ptr) {
        if (ptr == nullptr)
            throw std::invalid_argument("flash_lbfgs: workspace pointer is null");
        if (bytes < need)
            throw std::invalid_argument("flash_lbfgs: workspace of " + std::to_string(bytes) +
                                        " bytes is smaller than the " + std::to_string(need) +
                                        " needed");
        if (reinterpret_cast<size_t>(ptr) % kAlign != 0)
            throw std::invalid_argument("flash_lbfgs: workspace must be 256-byte aligned");
    }
    ~Workspace() {
        if (owned_ && ptr_) cudaFreeAsync(ptr_, stream_);   // errors dropped: nothing to free after a fault
    }
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    void* get() const { return ptr_; }

private:
    void*        ptr_ = nullptr;
    cudaStream_t stream_ = nullptr;
    bool         owned_ = false;
};

}  // namespace detail
}  // namespace flash_lbfgs
