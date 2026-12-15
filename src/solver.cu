// solver.cu -- flash_lbfgs::Solver, L-BFGS for one problem.
//
// The two-loop recursion and the line-search vector ops are launch-latency
// bound: many tiny ops per iteration. So:
//   * cuBLAS runs in CUBLAS_POINTER_MODE_DEVICE: dot results stay on the
//     device and feed the next kernel with no host round trip;
//   * the scalar arithmetic between two vector ops is fused into the kernel
//     that consumes it, so each inner two-loop step is one dot and one kernel
//     instead of dot + mul + neg/sub + axpy;
//   * where the device allows it, the whole recursion is ONE cooperative
//     kernel whose dots are grid-wide reductions (TwoLoop::Cooperative).
// Per iteration the host reads back exactly three scalars: ||g||_inf, g.d and
// the objective of each trial point.
#include <cooperative_groups.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

#include "common.cuh"
#include "flash_lbfgs/solver.hpp"

namespace cg = cooperative_groups;

namespace flash_lbfgs {
namespace detail {
namespace {

constexpr int kThreads = 256;

/* out[i] = a*x[i] + b*y[i] with HOST scalars a, b -- one launch, no device
 * scalar. Covers dir = -g (a=-1, b=0), x_trial = x + step*dir,
 * s = x_trial - x and y = g_new - g_old. Safe in place. */
__global__ void lbfgs_axpby(float* out, const float* x, const float* y,
                            float a, float b, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x)
        out[i] = a * x[i] + b * y[i];
}

/* First two-loop sweep, fused: alpha = rho*dot; *alpha_out = alpha; q -= alpha*y. */
__global__ void lbfgs_first_axpy(float* q, const float* y, float* alpha_out,
                                 const float* rho, const float* dot, int n) {
    const float alpha = (*rho) * (*dot);
    if (blockIdx.x == 0 && threadIdx.x == 0) *alpha_out = alpha;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x)
        q[i] -= alpha * y[i];
}

/* Second two-loop sweep, fused: coef = alpha - rho*dot; r += coef*s. */
__global__ void lbfgs_second_axpy(float* r, const float* s, const float* alpha,
                                  const float* rho, const float* dot, int n) {
    const float coef = (*alpha) - (*rho) * (*dot);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x)
        r[i] += coef * s[i];
}

/* Initial-Hessian scaling, fused: gamma = (s.y)/(y.y), 1 on non-positive
 * curvature; q *= gamma. */
__global__ void lbfgs_scale_gamma(float* q, const float* sy, const float* yy,
                                  int n) {
    const float s = *sy, y = *yy;
    const float gamma = (s > 1e-12f && y > 1e-30f) ? (s / y) : 1.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x)
        q[i] *= gamma;
}

/* out = |v[idx-1]|: the element cublasIsamax pointed at (1-based). */
__global__ void lbfgs_absval_at(float* out, const float* v, const int* idx) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *out = fabsf(v[(*idx) - 1]);
}

/* rho = 1/(y.s) with a positive-curvature guard: a non-positive or tiny y.s
 * (rounding noise in a single-precision objective can produce one even for a
 * convex f) yields rho = 0, so that pair contributes nothing to the two-loop
 * recursion instead of corrupting the direction. */
__global__ void lbfgs_rho(float* rho, const float* sy) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const float v = *sy;
        *rho = (v > 1e-12f) ? (1.0f / v) : 0.0f;
    }
}

/* Block-wide sum of `val`, atomically accumulated into *gacc. The leading
 * __syncthreads makes sdata reusable across back-to-back calls. blockDim.x
 * must be a power of two. */
__device__ inline void lbfgs_block_reduce(float val, float* sdata, float* gacc) {
    const int tid = threadIdx.x;
    __syncthreads();
    sdata[tid] = val;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(gacc, sdata[0]);
}

/* The ENTIRE two-loop recursion in one cooperative launch: the dots become
 * grid-wide reductions (block reduce + atomicAdd into acc[], then
 * grid.sync), the axpys grid-stride updates. Each thread always touches the
 * same indices of `dir`, so dir needs no cross-thread sync between an axpy
 * and the next dot -- only the accumulators do (one grid.sync each).
 *
 * Launch with cudaLaunchCooperativeKernel on a fully resident grid. Produces
 * dir = -H*g. acc holds >= 2*count+2 floats. count >= 1. */
__global__ void lbfgs_two_loop_coop(
    float* __restrict__ dir, const float* __restrict__ g,
    const float* __restrict__ s_buf, const float* __restrict__ y_buf,
    const float* __restrict__ rho, float* __restrict__ alpha,
    float* __restrict__ acc, int n, int m_corr, int head, int count)
{
    cg::grid_group grid = cg::this_grid();
    extern __shared__ float sdata[];
    const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const int T    = gridDim.x * blockDim.x;

    /* dir = -g */
    for (int i = gtid; i < n; i += T) dir[i] = -g[i];

    /* zero the reduction accumulators acc[0 .. 2*count+1] */
    const int R = 2 * count + 2;
    for (int rr = gtid; rr < R; rr += T) acc[rr] = 0.0f;
    grid.sync();

    /* first loop: newest -> oldest */
    for (int j = 0; j < count; ++j) {
        const int slot = (head - 1 - j + 2 * m_corr) % m_corr;
        const float* sv = s_buf + (size_t)slot * n;
        const float* yv = y_buf + (size_t)slot * n;
        float local = 0.0f;
        for (int i = gtid; i < n; i += T) local += sv[i] * dir[i];   /* s.q */
        lbfgs_block_reduce(local, sdata, &acc[j]);
        grid.sync();
        const float a = rho[slot] * acc[j];
        if (gtid == 0) alpha[slot] = a;
        for (int i = gtid; i < n; i += T) dir[i] -= a * yv[i];        /* q -= a*y */
    }

    /* initial Hessian scaling gamma = (s.y)/(y.y) of the newest pair, both
     * reductions in one pass, one grid.sync */
    {
        const int slot = (head - 1 + 2 * m_corr) % m_corr;
        const float* sv = s_buf + (size_t)slot * n;
        const float* yv = y_buf + (size_t)slot * n;
        float lsy = 0.0f, lyy = 0.0f;
        for (int i = gtid; i < n; i += T) {
            const float sa = sv[i], yb = yv[i];
            lsy += sa * yb; lyy += yb * yb;
        }
        lbfgs_block_reduce(lsy, sdata, &acc[count]);
        lbfgs_block_reduce(lyy, sdata, &acc[count + 1]);
        grid.sync();
        const float sy = acc[count], yy = acc[count + 1];
        const float gamma = (sy > 1e-12f && yy > 1e-30f) ? (sy / yy) : 1.0f;
        for (int i = gtid; i < n; i += T) dir[i] *= gamma;
    }

    /* second loop: oldest -> newest */
    for (int j = 0; j < count; ++j) {
        const int slot = (head - count + j + 2 * m_corr) % m_corr;
        const float* sv = s_buf + (size_t)slot * n;
        const float* yv = y_buf + (size_t)slot * n;
        const int ai = count + 2 + j;
        float local = 0.0f;
        for (int i = gtid; i < n; i += T) local += yv[i] * dir[i];   /* y.r */
        lbfgs_block_reduce(local, sdata, &acc[ai]);
        grid.sync();
        const float coef = alpha[slot] - rho[slot] * acc[ai];
        for (int i = gtid; i < n; i += T) dir[i] += coef * sv[i];     /* r += (a-b)s */
    }
}

/* Device-scalar workspace layout: [0, m) = rho, [m, 2m) = alpha, then the
 * cuBLAS dot results below. */
enum { WS_DOT = 0, WS_SY, WS_YY, WS_GTD, WS_GG, WS_GINF, WS_EXTRA };

/* The device buffers of one solver, carved from its workspace. */
struct Buffers {
    float* x_trial = nullptr;   /* (n,)    line-search trial point          */
    float* g       = nullptr;   /* (n,)    gradient at the accepted point   */
    float* g_trial = nullptr;   /* (n,)    gradient at the trial point      */
    float* dir     = nullptr;   /* (n,)    search direction                 */
    float* s_buf   = nullptr;   /* (m, n)  ring of steps                    */
    float* y_buf   = nullptr;   /* (m, n)  ring of gradient changes         */
    float* ws      = nullptr;   /* (2m + WS_EXTRA,) device scalars          */
    float* acc     = nullptr;   /* (2m + 2,) cooperative two-loop sums      */
    int*   imax    = nullptr;   /* (1,)    cublasIsamax result              */
};

/* How many blocks of the cooperative two-loop kernel stay co-resident on a
 * device (0: no cooperative launch). Queried once per device and process,
 * not per solver: an application may build a solver per problem. */
int coop_max_blocks(int dev) {
    static std::mutex mu;
    static std::map<int, int> cache;
    std::lock_guard<std::mutex> lock(mu);
    const auto it = cache.find(dev);
    if (it != cache.end()) return it->second;
    int coop = 0, max_blocks = 0;
    FLASH_CUDA(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev));
    if (coop) {
        int numSM = 0, blocksPerSM = 0;
        FLASH_CUDA(cudaDeviceGetAttribute(&numSM, cudaDevAttrMultiProcessorCount, dev));
        FLASH_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocksPerSM, (const void*)lbfgs_two_loop_coop, kThreads, kThreads * sizeof(float)));
        max_blocks = blocksPerSM * numSM;
    }
    cache[dev] = max_blocks;
    return max_blocks;
}

inline Buffers carve(Carver& c, int n, int m) {
    Buffers b;
    b.x_trial = c.take<float>((size_t)n);
    b.g       = c.take<float>((size_t)n);
    b.g_trial = c.take<float>((size_t)n);
    b.dir     = c.take<float>((size_t)n);
    b.s_buf   = c.take<float>((size_t)m * n);
    b.y_buf   = c.take<float>((size_t)m * n);
    b.ws      = c.take<float>((size_t)(2 * m + WS_EXTRA));
    b.acc     = c.take<float>((size_t)(2 * m + 2));
    b.imax    = c.take<int>(1);
    return b;
}

}  // namespace
}  // namespace detail

using namespace detail;

struct Solver::Impl {
    int            n = 0;
    Options        opt;
    cudaStream_t   stream = nullptr;
    cublasHandle_t handle = nullptr;
    bool           own_handle = false;
    std::unique_ptr<Workspace> ws_mem;
    Buffers        buf;
    bool           use_coop = false;
    int            coop_grid = 0;
    int            blocks = 0;           /* grid of the element-wise kernels  */

    /* ring-buffer state (host-side indices only; the data is on the device) */
    int head = 0, count = 0;

    /* the pointer mode the caller's handle had; the objective runs with it */
    cublasPointerMode_t user_mode = CUBLAS_POINTER_MODE_HOST;

    Impl(int n_, const Options& o, cudaStream_t s, cublasHandle_t h)
        : n(n_), opt(o), stream(s), handle(h) {}

    /* No device-wide synchronisation anywhere in a solver's life: the
     * workspace is freed stream-ordered, and read-backs go through pageable
     * host memory rather than a pinned buffer (allocating page-locked memory
     * would synchronise the whole device). */
    ~Impl() {
        if (own_handle && handle) {
            cudaStreamSynchronize(stream);   /* nothing queued may still use it */
            cublasDestroy(handle);
        }
        /* ws_mem frees stream-ordered after this */
    }

    void setup(void* workspace, size_t bytes) {
        validate(opt);
        if (n < 1) throw std::invalid_argument("flash_lbfgs: Solver needs n >= 1");
        const int m = opt.history;
        const size_t need = Solver::workspace_bytes(n, opt);
        if (workspace) ws_mem.reset(new Workspace(workspace, bytes, need));
        else           ws_mem.reset(new Workspace(need, stream));
        Carver c(ws_mem->get());
        buf = carve(c, n, m);
        blocks = (n + kThreads - 1) / kThreads;

        if (!handle) {
            FLASH_CUBLAS(cublasCreate(&handle));
            own_handle = true;
        }

        /* Cooperative single-kernel two-loop: one launch instead of ~2m+3
         * dot/axpy launches. Enabled iff the device supports cooperative
         * launch and the kernel gets >= 1 resident block per SM. The grid
         * covers n but is capped to what stays co-resident (grid.sync).
         * NB: a near-full-grid cooperative kernel holds the whole GPU during
         * grid.sync, so it cuts single-stream latency but does not overlap
         * with other streams. */
        if (opt.two_loop != TwoLoop::Fused) {
            int dev = 0;
            FLASH_CUDA(cudaGetDevice(&dev));
            const int maxBlocks = coop_max_blocks(dev);
            coop_grid = (blocks < maxBlocks) ? blocks : maxBlocks;
            use_coop  = (maxBlocks > 0 && coop_grid > 0);
        }
    }

    /* ---- ring-buffer slots, newest first / oldest first ---- */
    int slot_newest(int j) const { return (head - 1 - j + 2 * opt.history) % opt.history; }
    int slot_oldest(int j) const { return (head - count + j + 2 * opt.history) % opt.history; }

    float* RHO(int s)   { return buf.ws + s; }
    float* ALPHA(int s) { return buf.ws + opt.history + s; }
    float* T(int which) { return buf.ws + 2 * opt.history + which; }

    /* one device scalar back to the host (one stream sync) */
    float read_scalar(const float* dptr) {
        float h;
        FLASH_CUDA(cudaMemcpyAsync(&h, dptr, sizeof(float), cudaMemcpyDeviceToHost, stream));
        FLASH_CUDA(cudaStreamSynchronize(stream));
        return h;
    }

    /* The handle as the solver's own cuBLAS calls need it, after every
     * objective call. Only what differs is set: cublasSetStream is not free
     * (it also resets the handle's workspace), and an objective that shares
     * the handle usually leaves it on this stream. */
    void bind_handle() {
        cudaStream_t cur_stream = nullptr;
        cublasPointerMode_t cur_mode = CUBLAS_POINTER_MODE_HOST;
        FLASH_CUBLAS(cublasGetStream(handle, &cur_stream));
        FLASH_CUBLAS(cublasGetPointerMode(handle, &cur_mode));
        if (cur_stream != stream) FLASH_CUBLAS(cublasSetStream(handle, stream));
        if (cur_mode != CUBLAS_POINTER_MODE_DEVICE)
            FLASH_CUBLAS(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE));
    }

    /* ||g||_inf: cublasIsamax (device pointer mode) and a 1-thread fetch. */
    float g_inf_norm(const float* g) {
        FLASH_CUBLAS(cublasIsamax(handle, n, g, 1, buf.imax));
        lbfgs_absval_at<<<1, 1, 0, stream>>>(T(WS_GINF), g, buf.imax);
        FLASH_LAUNCHED();
        return read_scalar(T(WS_GINF));
    }

    /* dir <- -H*g, the descent direction. */
    void two_loop_recursion(const float* g) {
        if (count == 0) {
            /* no history: steepest descent */
            lbfgs_axpby<<<blocks, kThreads, 0, stream>>>(buf.dir, g, g, -1.0f, 0.0f, n);
            return;
        }
        if (use_coop) two_loop_coop(g);
        else          two_loop_fused(g);
    }

    /* One cooperative launch for the whole recursion (count >= 1). */
    void two_loop_coop(const float* g) {
        int m = opt.history;
        const float* rho_ptr   = buf.ws;        /* RHO region   */
        float*       alpha_ptr = buf.ws + m;    /* ALPHA region */
        void* args[] = {
            (void*)&buf.dir, (void*)&g, (void*)&buf.s_buf, (void*)&buf.y_buf,
            (void*)&rho_ptr, (void*)&alpha_ptr, (void*)&buf.acc,
            (void*)&n, (void*)&m, (void*)&head, (void*)&count
        };
        FLASH_CUDA(cudaLaunchCooperativeKernel((void*)lbfgs_two_loop_coop,
            dim3(coop_grid), dim3(kThreads), args, kThreads * sizeof(float), stream));
    }

    /* Fused multi-launch recursion: dir = -g, then per inner step a cuBLAS
     * dot and one fused element-wise kernel. The recursion is linear in its
     * input, so seeding -g yields H*(-g) = -H*g directly. count >= 1. */
    void two_loop_fused(const float* g) {
        lbfgs_axpby<<<blocks, kThreads, 0, stream>>>(buf.dir, g, g, -1.0f, 0.0f, n);

        /* first loop: newest -> oldest (dot + fused {alpha, q -= alpha*y}) */
        for (int j = 0; j < count; ++j) {
            const int s = slot_newest(j);
            const float* sv = buf.s_buf + (size_t)s * n;
            const float* yv = buf.y_buf + (size_t)s * n;
            FLASH_CUBLAS(cublasSdot(handle, n, sv, 1, buf.dir, 1, T(WS_DOT)));   /* s.q */
            lbfgs_first_axpy<<<blocks, kThreads, 0, stream>>>(
                buf.dir, yv, ALPHA(s), RHO(s), T(WS_DOT), n);
        }

        /* initial Hessian H0 = gamma*I, gamma = (s.y)/(y.y) of the newest pair */
        {
            const int s = slot_newest(0);
            const float* sv = buf.s_buf + (size_t)s * n;
            const float* yv = buf.y_buf + (size_t)s * n;
            FLASH_CUBLAS(cublasSdot(handle, n, sv, 1, yv, 1, T(WS_SY)));
            FLASH_CUBLAS(cublasSdot(handle, n, yv, 1, yv, 1, T(WS_YY)));
            lbfgs_scale_gamma<<<blocks, kThreads, 0, stream>>>(
                buf.dir, T(WS_SY), T(WS_YY), n);
        }

        /* second loop: oldest -> newest (dot + fused {r += (alpha-beta)s}) */
        for (int j = 0; j < count; ++j) {
            const int s = slot_oldest(j);
            const float* sv = buf.s_buf + (size_t)s * n;
            const float* yv = buf.y_buf + (size_t)s * n;
            FLASH_CUBLAS(cublasSdot(handle, n, yv, 1, buf.dir, 1, T(WS_DOT)));   /* y.r */
            lbfgs_second_axpy<<<blocks, kThreads, 0, stream>>>(
                buf.dir, sv, ALPHA(s), RHO(s), T(WS_DOT), n);
        }
    }

    float call(const Objective& fun, const float* x, float* g, int& evals) {
        FLASH_CUBLAS(cublasSetPointerMode(handle, user_mode));
        const float f = fun(x, g, stream);
        ++evals;
        bind_handle();
        return f;
    }

    Result minimize(const Objective& fun, float* x_user);
};

Result Solver::Impl::minimize(const Objective& fun, float* x_user) {
    if (!x_user) throw std::invalid_argument("flash_lbfgs: minimize() needs a device x");
    if (!fun) throw std::invalid_argument("flash_lbfgs: minimize() needs an objective");

    /* the caller's handle settings, restored on the way out */
    cublasPointerMode_t saved_mode = CUBLAS_POINTER_MODE_HOST;
    cudaStream_t saved_stream = nullptr;
    FLASH_CUBLAS(cublasGetPointerMode(handle, &saved_mode));
    FLASH_CUBLAS(cublasGetStream(handle, &saved_stream));
    struct Restore {
        cublasHandle_t h; cublasPointerMode_t mode; cudaStream_t s;
        ~Restore() {
            cublasPointerMode_t cur_mode;
            cudaStream_t cur_stream;
            if (cublasGetPointerMode(h, &cur_mode) != CUBLAS_STATUS_SUCCESS || cur_mode != mode)
                cublasSetPointerMode(h, mode);
            if (cublasGetStream(h, &cur_stream) != CUBLAS_STATUS_SUCCESS || cur_stream != s)
                cublasSetStream(h, s);
        }
    } restore{handle, saved_mode, saved_stream};

    user_mode = saved_mode;
    bind_handle();
    const size_t nbytes = (size_t)n * sizeof(float);
    const int m = opt.history;

    /* x and g swap with their trial counterparts on every accepted step, so
     * the current point lives in either the caller's x or x_trial. */
    float* x  = x_user;
    float* xt = buf.x_trial;
    float* g  = buf.g;
    float* gt = buf.g_trial;

    Result res;
    int evals = 0;

    /* initial evaluation: f0, g0 */
    float f_cur = call(fun, x, g, evals);

    head = 0; count = 0;
    int iter = 0;
    int stall = 0;            /* consecutive flat iterations (stall safety net) */
    bool restarted = false;   /* searching along -g after a failed line search  */
    bool ginf_known = false;  /* res.grad_inf is ||g||_inf at the current x     */
    res.status = Status::MaxIterations;
    try {
        for (; iter < opt.max_iterations; ++iter) {
            /* primary convergence test: ||g||_inf <= gtol */
            const float ginf = g_inf_norm(g);
            res.grad_inf = ginf;
            ginf_known = true;
            if (ginf <= opt.gtol) { res.status = Status::Converged; break; }

            /* search direction dir = -H*g */
            two_loop_recursion(g);

            /* directional derivative g.d (< 0 for a descent direction) */
            FLASH_CUBLAS(cublasSdot(handle, n, g, 1, buf.dir, 1, T(WS_GTD)));
            float gTd = read_scalar(T(WS_GTD));
            if (!(gTd < 0.0f)) {
                /* not a descent direction (degenerate curvature): fall back to
                 * steepest descent, g.d = -||g||_2^2 */
                lbfgs_axpby<<<blocks, kThreads, 0, stream>>>(buf.dir, g, g, -1.0f, 0.0f, n);
                FLASH_CUBLAS(cublasSdot(handle, n, g, 1, g, 1, T(WS_GG)));
                gTd = -read_scalar(T(WS_GG));
            }

            /* backtracking (Armijo) line search; the first step is scaled by
             * 1/||g||_inf on iteration 0 and after a restart (steepest descent),
             * unit afterwards */
            float step = (iter == 0 || restarted) ? fminf(1.0f, 1.0f / (ginf + 1e-12f)) : 1.0f;
            bool accepted = false;
            float f_trial = f_cur;
            for (int ls = 0; ls < opt.max_linesearch; ++ls) {
                /* x_trial = x + step * dir */
                lbfgs_axpby<<<blocks, kThreads, 0, stream>>>(xt, x, buf.dir, 1.0f, step, n);
                FLASH_LAUNCHED();

                f_trial = call(fun, xt, gt, evals);

                if (f_trial <= f_cur + opt.armijo_c1 * step * gTd) {
                    accepted = true;
                    break;
                }
                step = next_step(opt, step, f_cur, gTd, f_trial);
                if (step < opt.min_step) break;   /* step underflow: give up */
            }
            if (!accepted) {
                if (opt.restart_on_failure && count > 0 && !restarted) {
                    count = 0;                    /* forget the history, retry along -g */
                    head = 0;
                    restarted = true;
                    --iter;
                    continue;
                }
                res.status = Status::LineSearchFailed;   /* keep last x */
                break;
            }
            restarted = false;

            /* history: s_k = x_trial - x, y_k = g_trial - g, rho_k = 1/(y.s) */
            const int slot = head;
            float* sv = buf.s_buf + (size_t)slot * n;
            float* yv = buf.y_buf + (size_t)slot * n;
            lbfgs_axpby<<<blocks, kThreads, 0, stream>>>(sv, xt, x, 1.0f, -1.0f, n);
            lbfgs_axpby<<<blocks, kThreads, 0, stream>>>(yv, gt, g, 1.0f, -1.0f, n);
            FLASH_CUBLAS(cublasSdot(handle, n, yv, 1, sv, 1, T(WS_SY)));
            lbfgs_rho<<<1, 1, 0, stream>>>(RHO(slot), T(WS_SY));
            FLASH_LAUNCHED();
            head = (head + 1) % m;
            if (count < m) ++count;

            /* commit the accepted step by pointer swap */
            std::swap(x, xt);
            std::swap(g, gt);
            const float f_prev = f_cur;
            f_cur = f_trial;
            ginf_known = false;

            /* stall safety net -- not a convergence test: stops a run that has
             * flat-lined at the noise floor instead of spinning to
             * max_iterations. Relative, and must persist stall_patience steps. */
            if (fabsf(f_prev - f_cur) <= opt.ftol * (fabsf(f_cur) + 1.0f))
                ++stall;
            else
                stall = 0;
            if (opt.stall_patience > 0 && stall >= opt.stall_patience) {
                res.status = Status::Stalled;
                ++iter;
                break;
            }
        }
    } catch (...) {
        /* The caller's buffer may be the one the line search writes trial
         * points into: hand back the last accepted point before rethrowing.
         * Best effort; the stream may be what failed. */
        if (x != x_user)
            cudaMemcpyAsync(x_user, x, nbytes, cudaMemcpyDeviceToDevice, stream);
        cudaStreamSynchronize(stream);
        throw;
    }

    if (!ginf_known) res.grad_inf = g_inf_norm(g);
    if (x != x_user)
        FLASH_CUDA(cudaMemcpyAsync(x_user, x, nbytes, cudaMemcpyDeviceToDevice, stream));
    /* Also without a copy: after a failed line search the last objective
     * call may have left work queued. */
    FLASH_CUDA(cudaStreamSynchronize(stream));

    res.iterations  = iter;
    res.evaluations = evals;
    res.f           = f_cur;
    return res;
}

// ---------------------------------------------------------------------------

size_t Solver::workspace_bytes(int n, const Options& options) {
    validate(options);
    if (n < 1) throw std::invalid_argument("flash_lbfgs: Solver needs n >= 1");
    if (n > kMaxN) throw std::invalid_argument("flash_lbfgs: Solver needs n <= 2^30");
    if (options.fp16_history)
        throw std::invalid_argument("flash_lbfgs: Options::fp16_history is BatchedSolver only");
    Carver c;
    carve(c, n, options.history);
    return c.used();
}

Solver::Solver(int n, const Options& options, cudaStream_t stream, cublasHandle_t handle)
    : impl_(new Impl(n, options, stream, handle)) {
    impl_->setup(nullptr, 0);
}

Solver::Solver(int n, const Options& options, cudaStream_t stream, cublasHandle_t handle,
               void* workspace, size_t workspace_bytes)
    : impl_(new Impl(n, options, stream, handle)) {
    if (!workspace) throw std::invalid_argument("flash_lbfgs: workspace pointer is null");
    impl_->setup(workspace, workspace_bytes);
}

Solver::~Solver() = default;
Solver::Solver(Solver&&) noexcept = default;
Solver& Solver::operator=(Solver&&) noexcept = default;

Result Solver::minimize(const Objective& objective, float* x) {
    return impl_->minimize(objective, x);
}

int            Solver::size() const noexcept { return impl_->n; }
const Options& Solver::options() const noexcept { return impl_->opt; }
cudaStream_t   Solver::stream() const noexcept { return impl_->stream; }
bool           Solver::cooperative() const noexcept { return impl_->use_coop; }

}  // namespace flash_lbfgs
