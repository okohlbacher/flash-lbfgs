// problems.cuh -- small objectives for the unit tests, device-memory helpers,
// and an fp64 CPU implementation of the algorithm to compare against.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

#include "check.hpp"

namespace testing {

// ---------------------------------------------------------------------------
// Device memory
// ---------------------------------------------------------------------------

template <class T>
class DeviceVec {
public:
    DeviceVec() = default;
    explicit DeviceVec(size_t n) : n_(n) { CUDA_OK(cudaMalloc(&p_, std::max<size_t>(n, 1) * sizeof(T))); }
    explicit DeviceVec(const std::vector<T>& h) : DeviceVec(h.size()) { upload(h); }
    ~DeviceVec() { if (p_) cudaFree(p_); }
    DeviceVec(const DeviceVec&) = delete;
    DeviceVec& operator=(const DeviceVec&) = delete;
    DeviceVec(DeviceVec&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }

    T*     get() const { return p_; }
    size_t size() const { return n_; }
    // cudaMemcpy from pageable memory may return before the data has landed,
    // and the solvers' non-blocking streams do not order after the legacy
    // stream, so wait for the whole device.
    void upload(const std::vector<T>& h) {
        CUDA_OK(cudaMemcpy(p_, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
        CUDA_OK(cudaDeviceSynchronize());
    }
    std::vector<T> download() const {
        std::vector<T> h(n_);
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(h.data(), p_, n_ * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }

private:
    T*     p_ = nullptr;
    size_t n_ = 0;
};

inline std::vector<float> download(const float* d, size_t n, cudaStream_t s = nullptr) {
    std::vector<float> h(n);
    CUDA_OK(cudaStreamSynchronize(s));
    CUDA_OK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
}

inline bool bitwise_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

inline double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs((double)a[i] - b[i]));
    return d;
}

inline double max_abs(const std::vector<float>& a) {
    double d = 0.0;
    for (float v : a) d = std::max(d, std::fabs((double)v));
    return d;
}

// ---------------------------------------------------------------------------
// Deterministic objectives. Each kernel writes per-element terms in double;
// one block then sums them in a fixed order, so f is the same on every run.
// ---------------------------------------------------------------------------

template <int BLK = 256>
__global__ void k_sum_terms(const double* __restrict__ t, int n, float* __restrict__ f) {
    __shared__ double sh[BLK];
    double acc = 0.0;
    for (int i = threadIdx.x; i < n; i += BLK) acc += t[i];
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = BLK / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) *f = (float)sh[0];
}

/* Extended Rosenbrock, n even: sum_k 100 (x_{2k+1} - x_{2k}^2)^2 + (1 - x_{2k})^2 */
__global__ void k_rosenbrock(const float* __restrict__ x, float* __restrict__ g,
                             double* __restrict__ terms, int n) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (2 * k + 1 >= n) return;
    const float a = x[2 * k], b = x[2 * k + 1];
    const float u = b - a * a, v = 1.0f - a;
    g[2 * k]     = -400.0f * a * u - 2.0f * v;
    g[2 * k + 1] = 200.0f * u;
    terms[k] = 100.0 * (double)u * u + (double)v * v;
}

/* f = 1/2 sum_i d_i (x_i - c_i)^2 */
__global__ void k_quadratic(const float* __restrict__ x, const float* __restrict__ d,
                            const float* __restrict__ c, float* __restrict__ g,
                            double* __restrict__ terms, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float r = x[i] - c[i];
    g[i] = d[i] * r;
    terms[i] = 0.5 * (double)d[i] * r * r;
}

/* g = alpha * g */
__global__ void k_scale(float* g, float alpha, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] *= alpha;
}

// A host-returning objective (flash_lbfgs::Objective) with its own scratch.
class GpuProblem {
public:
    explicit GpuProblem(int n) : n_(n), terms_(n), f_(1) {
        CUDA_OK(cudaHostAlloc(&h_f_, sizeof(float), cudaHostAllocDefault));
    }
    virtual ~GpuProblem() { cudaFreeHost(h_f_); }
    int n() const { return n_; }

    virtual void fg(const float* x, float* g, float* f_dev, cudaStream_t s) = 0;
    virtual std::vector<float> start() const = 0;

    float operator()(const float* x, float* g, cudaStream_t s) {
        fg(x, g, f_.get(), s);
        CUDA_OK(cudaMemcpyAsync(h_f_, f_.get(), sizeof(float), cudaMemcpyDeviceToHost, s));
        CUDA_OK(cudaStreamSynchronize(s));
        ++calls;
        return *h_f_;
    }
    int calls = 0;

protected:
    int n_;
    DeviceVec<double> terms_;
    DeviceVec<float>  f_;
    float*            h_f_ = nullptr;
};

class Rosenbrock : public GpuProblem {
public:
    explicit Rosenbrock(int n) : GpuProblem(n) {}
    void fg(const float* x, float* g, float* f, cudaStream_t s) override {
        const int pairs = n_ / 2;
        k_rosenbrock<<<(pairs + 255) / 256, 256, 0, s>>>(x, g, terms_.get(), n_);
        k_sum_terms<<<1, 256, 0, s>>>(terms_.get(), pairs, f);
    }
    std::vector<float> start() const override {
        std::vector<float> x(n_);
        for (int i = 0; i < n_; ++i) x[i] = (i % 2 == 0) ? -1.2f : 1.0f;
        return x;
    }
};

class Quadratic : public GpuProblem {
public:
    // condition number `cond`, minimiser c_i = sin(i)
    Quadratic(int n, float cond) : GpuProblem(n), d_(n), c_(n) {
        std::vector<float> d(n), c(n);
        for (int i = 0; i < n; ++i) {
            d[i] = 1.0f + (cond - 1.0f) * (n > 1 ? (float)i / (n - 1) : 0.0f);
            c[i] = std::sin((float)i);
        }
        d_.upload(d);
        c_.upload(c);
        c_host = c;
    }
    void fg(const float* x, float* g, float* f, cudaStream_t s) override {
        k_quadratic<<<(n_ + 255) / 256, 256, 0, s>>>(x, d_.get(), c_.get(), g, terms_.get(), n_);
        k_sum_terms<<<1, 256, 0, s>>>(terms_.get(), n_, f);
    }
    std::vector<float> start() const override { return std::vector<float>(n_, 0.0f); }
    std::vector<float> c_host;

private:
    DeviceVec<float> d_, c_;
};

// ---------------------------------------------------------------------------
// The algorithm in double precision on the CPU, written from its description
// (docs/algorithm.md), not from the GPU code. Used to check that the GPU
// iterates follow the same path.
// ---------------------------------------------------------------------------

struct CpuOptions {
    int    history = 8, max_iterations = 100, stall_patience = 5, max_linesearch = 10;
    double gtol = 1e-3, ftol = 1e-9, armijo_c1 = 1e-4, backtrack = 0.5, min_step = 1e-9;
    bool   interpolate = false;
};

using CpuObjective = std::function<double(const std::vector<double>& x, std::vector<double>& g)>;

struct CpuResult {
    int status = 2, iterations = 0;
    double f = 0;
    std::vector<std::vector<double>> evaluated;   // every point f was evaluated at
};

inline CpuResult cpu_lbfgs(const CpuObjective& fun, std::vector<double> x, const CpuOptions& o) {
    const size_t n = x.size();
    auto dot = [&](const std::vector<double>& a, const std::vector<double>& b) {
        double s = 0; for (size_t i = 0; i < n; ++i) s += a[i] * b[i]; return s;
    };
    CpuResult res;
    std::vector<double> g(n), gt(n), d(n), xt(n);
    std::vector<std::vector<double>> S, Y;
    std::vector<double> rho;
    res.evaluated.push_back(x);
    double f = fun(x, g);
    int stall = 0, it = 0;
    res.status = 2;
    for (; it < o.max_iterations; ++it) {
        double ginf = 0; for (double v : g) ginf = std::max(ginf, std::fabs(v));
        if (ginf <= o.gtol) { res.status = 0; break; }
        // two-loop recursion, newest pair last in S/Y
        std::vector<double> q(n);
        for (size_t i = 0; i < n; ++i) q[i] = -g[i];
        const int c = (int)S.size();
        std::vector<double> alpha(c);
        for (int j = c - 1; j >= 0; --j) {
            alpha[j] = rho[j] * dot(S[j], q);
            for (size_t i = 0; i < n; ++i) q[i] -= alpha[j] * Y[j][i];
        }
        if (c > 0) {
            const double sy = dot(S[c - 1], Y[c - 1]), yy = dot(Y[c - 1], Y[c - 1]);
            const double gamma = (sy > 1e-12 && yy > 1e-30) ? sy / yy : 1.0;
            for (double& v : q) v *= gamma;
        }
        for (int j = 0; j < c; ++j) {
            const double beta = rho[j] * dot(Y[j], q);
            for (size_t i = 0; i < n; ++i) q[i] += (alpha[j] - beta) * S[j][i];
        }
        d = q;
        double gtd = dot(g, d);
        if (!(gtd < 0)) { for (size_t i = 0; i < n; ++i) d[i] = -g[i]; gtd = -dot(g, g); }
        double step = (it == 0) ? std::min(1.0, 1.0 / (ginf + 1e-12)) : 1.0;
        bool ok = false;
        double ft = f;
        for (int ls = 0; ls < o.max_linesearch; ++ls) {
            for (size_t i = 0; i < n; ++i) xt[i] = x[i] + step * d[i];
            res.evaluated.push_back(xt);
            ft = fun(xt, gt);
            if (ft <= f + o.armijo_c1 * step * gtd) { ok = true; break; }
            if (o.interpolate) {
                // minimiser of the quadratic through f(0), f'(0), f(step),
                // clamped to [0.1, backtrack] * step; NaN: plain backtracking
                const double tq = step * step * gtd / (2 * (f + step * gtd - ft));
                step = (tq == tq) ? std::min(std::max(tq, 0.1 * step), o.backtrack * step)
                                  : o.backtrack * step;
            } else {
                step *= o.backtrack;
            }
            if (step < o.min_step) break;
        }
        if (!ok) { res.status = 3; break; }
        std::vector<double> s(n), y(n);
        for (size_t i = 0; i < n; ++i) { s[i] = xt[i] - x[i]; y[i] = gt[i] - g[i]; }
        const double sy = dot(y, s);
        S.push_back(s); Y.push_back(y); rho.push_back(sy > 1e-12 ? 1.0 / sy : 0.0);
        if ((int)S.size() > o.history) { S.erase(S.begin()); Y.erase(Y.begin()); rho.erase(rho.begin()); }
        x = xt; g = gt;
        const double fp = f;
        f = ft;
        if (std::fabs(fp - f) <= o.ftol * (std::fabs(f) + 1.0)) ++stall; else stall = 0;
        if (o.stall_patience > 0 && stall >= o.stall_patience) { res.status = 1; ++it; break; }
    }
    res.iterations = it;
    res.f = f;
    return res;
}

}  // namespace testing
