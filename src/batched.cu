// batched.cu -- flash_lbfgs::BatchedSolver, many L-BFGS problems in lockstep.
//
// Each slot runs Solver's algorithm (Armijo backtracking, ring-buffer
// history, curvature guards, stall net, steepest-descent fallback); only the
// vector ops are batched, so one launch covers every slot that needs it, and
// the dot products of the two-loop recursion are fused into the passes that
// produce their operands. Per round the host reads back the objective values
// and, for slots starting an iteration, a few scalars of the two-loop.
//
// Per-slot vectors are rows of (slots, n) arrays. Kernels take a SlotTable by
// value; blockIdx.y selects the entry, a grid-stride loop over blockIdx.x
// covers its vector.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common.cuh"
#include "flash_lbfgs/batched.hpp"

namespace flash_lbfgs {
namespace detail {
namespace {

constexpr int kThreads = 256;

/* Slot table for one launch: entry e (= blockIdx.y) works on slot slot[e],
 * which currently holds problem problem[e]. */
struct SlotTable {
    int   n;                   /* entries                     */
    int   slot   [kMaxSlots];
    int   problem[kMaxSlots];
    int   count  [kMaxSlots];  /* L-BFGS history length       */
    int   head   [kMaxSlots];  /* ring position of next write */
    float step   [kMaxSlots];  /* line-search step            */
};

/* =========================================================================
 * Reductions
 * =========================================================================*/
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

/* Sum / max over a 1-D block whose size is a multiple of 32; the result is
 * valid in thread 0. Every thread must call it. Safe to call back to back. */
__device__ float block_sum(float v) {
    __shared__ float sh[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    v = (threadIdx.x < (blockDim.x >> 5)) ? sh[threadIdx.x] : 0.0f;
    return warp_sum(v);
}

__device__ float block_max(float v) {   /* v >= 0 */
    __shared__ float sh[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    v = (threadIdx.x < (blockDim.x >> 5)) ? sh[threadIdx.x] : 0.0f;
    return warp_max(v);
}

/* max of non-negative floats through their int bit patterns, which order the
 * same way */
__device__ __forceinline__ void atomic_max_nonneg(float* addr, float v) {
    atomicMax(reinterpret_cast<int*>(addr), __float_as_int(v));
}

#define FLASH_GRID_STRIDE(i, n) \
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += gridDim.x * blockDim.x)

/* =========================================================================
 * Batched L-BFGS vector ops
 * =========================================================================*/

/* row slot of dst = alpha * the same row of src. alpha = 1 commits g after a
 * problem's first evaluation and copies a starting point into the trial
 * point; alpha = -1 is the steepest-descent fallback dir = -g. */
__global__ void k_scale_copy(SlotTable a, float* __restrict__ dst, const float* __restrict__ src,
                             float alpha, int n) {
    const size_t base = (size_t)a.slot[blockIdx.y] * n;
    FLASH_GRID_STRIDE(i, n) dst[base + i] = alpha * src[base + i];
}

/* x_trial = x + step * dir */
__global__ void k_trial(SlotTable a, float* __restrict__ xt, const float* __restrict__ x,
                        const float* __restrict__ dir, int n) {
    const size_t base = (size_t)a.slot[blockIdx.y] * n;
    const float step = a.step[blockIdx.y];
    FLASH_GRID_STRIDE(i, n) xt[base + i] = 1.0f * x[base + i] + step * dir[base + i];
}

/* Accepted step, one pass: s_k = x_trial - x, y_k = g_trial - g into ring
 * slot head, commit x <- x_trial and g <- g_trial, and accumulate s.y, y.y
 * into acc[2s], acc[2s + 1] (zero on entry). */
__global__ void k_accept(SlotTable a, float* __restrict__ x, const float* __restrict__ xt,
                         float* __restrict__ g, const float* __restrict__ gt,
                         float* __restrict__ sbuf, float* __restrict__ ybuf,
                         float* __restrict__ acc, int n, int m) {
    const int e = blockIdx.y, s = a.slot[e];
    const size_t base = (size_t)s * n;
    float* sv = sbuf + ((size_t)s * m + a.head[e]) * n;
    float* yv = ybuf + ((size_t)s * m + a.head[e]) * n;
    float lsy = 0.0f, lyy = 0.0f;
    FLASH_GRID_STRIDE(i, n) {
        const float xn = xt[base + i], gn = gt[base + i];
        const float sd = xn - x[base + i], yd = gn - g[base + i];
        sv[i] = sd;
        yv[i] = yd;
        x[base + i] = xn;
        g[base + i] = gn;
        lsy += sd * yd;
        lyy += yd * yd;
    }
    lsy = block_sum(lsy);
    lyy = block_sum(lyy);
    if (threadIdx.x == 0) {
        atomicAdd(&acc[2 * s], lsy);
        atomicAdd(&acc[2 * s + 1], lyy);
    }
}

/* ||g||_inf into ginf[s] (zero on entry), for the problems that stop where
 * it has not been measured: on the stall net or the iteration cap. */
__global__ void k_ginf(SlotTable a, const float* __restrict__ g, float* __restrict__ ginf, int n) {
    const int s = a.slot[blockIdx.y];
    const float* gs = g + (size_t)s * n;
    float lmax = 0.0f;
    FLASH_GRID_STRIDE(i, n) lmax = fmaxf(lmax, fabsf(gs[i]));
    lmax = block_max(lmax);
    if (threadIdx.x == 0) atomic_max_nonneg(&ginf[s], lmax);
}

/* rho = 1/(y.s) with the positive-curvature guard, and the initial-Hessian
 * scale gamma = (s.y)/(y.y) of the newest pair, as in Solver. The sums are
 * zeroed once read, ready for the slot's next accepted step. */
__global__ void k_curvature(SlotTable a, float* __restrict__ acc,
                            float* __restrict__ rho_hist, float* __restrict__ gamma, int m) {
    const int e = threadIdx.x;
    if (e >= a.n) return;
    const int s = a.slot[e];
    const float sy = acc[2 * s], yy = acc[2 * s + 1];
    rho_hist[s * m + a.head[e]] = (sy > 1e-12f) ? (1.0f / sy) : 0.0f;
    gamma[s] = (sy > 1e-12f && yy > 1e-30f) ? (sy / yy) : 1.0f;
    acc[2 * s] = 0.0f;
    acc[2 * s + 1] = 0.0f;
}

/* One step t of the two-loop recursion for every listed slot, dir <- -H*g.
 * A slot with history length c runs steps t = 0 .. 2c; each step fuses the
 * element-wise update that consumes the previous dot with the next dot, so
 * the whole recursion is 2c+1 passes and needs no host round trip:
 *   t = 0        q = -g;                       a1[0] = s_s0.q   (+ g.g, ||g||_inf)
 *   0 < t < c    q -= alpha_{t-1} y_s(t-1);    a1[t] = s_st.q
 *   t = c        r = gamma(q - alpha_{c-1} y_s(c-1)); a2[0] = y_t0.r
 *   c < t < 2c   r += (alpha - beta) s_t(j-1); a2[j] = y_tj.r   (j = t - c)
 *   t = 2c       r += (alpha - beta) s_t(c-1); g.d = g.r
 * s_j (sigma) is the j-th newest pair, t_j (tau) = s_{c-1-j} the j-th oldest.
 * With c = 0 the single step t = 0 leaves dir = -g. Per-slot scratch sc
 * (2m + 3 floats): [a1 (m), a2 (m), g.g, ||g||_inf, g.d], zeroed before t = 0. */
__global__ void k_twoloop(SlotTable a, int t, const float* __restrict__ g, float* __restrict__ dir,
                          const float* __restrict__ sbuf, const float* __restrict__ ybuf,
                          const float* __restrict__ rho_hist, const float* __restrict__ gamma,
                          float* __restrict__ scr, int n, int m) {
    const int e = blockIdx.y, s = a.slot[e], c = a.count[e], h = a.head[e];
    if (t > 2 * c) return;

    const size_t base = (size_t)s * n;
    const float* gs = g + base;
    float*       d  = dir + base;
    float*       sc = scr + (size_t)s * (2 * m + 3);
    const float* S0 = sbuf + (size_t)s * m * n;
    const float* Y0 = ybuf + (size_t)s * m * n;
    const float* rh = rho_hist + (size_t)s * m;
    auto sigma = [&](int j) { return (h - 1 - j + 2 * m) % m; };

    if (t == 0) {
        const float* sv = (c > 0) ? S0 + (size_t)sigma(0) * n : nullptr;
        float l_dot = 0.0f, l_gg = 0.0f, l_max = 0.0f;
        FLASH_GRID_STRIDE(i, n) {
            const float gi = gs[i];
            d[i] = -gi;
            l_gg += gi * gi;
            l_max = fmaxf(l_max, fabsf(gi));
            if (c > 0) l_dot -= sv[i] * gi;
        }
        l_dot = block_sum(l_dot);
        l_gg  = block_sum(l_gg);
        l_max = block_max(l_max);
        if (threadIdx.x == 0) {
            if (c > 0) atomicAdd(&sc[0], l_dot);
            atomicAdd(&sc[2 * m], l_gg);
            atomic_max_nonneg(&sc[2 * m + 1], l_max);
        }
        return;
    }

    float l = 0.0f;
    float* out;
    if (t < c) {
        const int sp = sigma(t - 1);
        const float alpha = rh[sp] * sc[t - 1];
        const float* yp = Y0 + (size_t)sp * n;
        const float* sv = S0 + (size_t)sigma(t) * n;
        FLASH_GRID_STRIDE(i, n) {
            const float qv = d[i] - alpha * yp[i];
            d[i] = qv;
            l += sv[i] * qv;
        }
        out = &sc[t];
    } else if (t == c) {
        const int sp = sigma(c - 1);                 /* newest-last == oldest */
        const float alpha = rh[sp] * sc[c - 1];
        const float gm = gamma[s];
        const float* yp = Y0 + (size_t)sp * n;
        FLASH_GRID_STRIDE(i, n) {
            const float rv = gm * (d[i] - alpha * yp[i]);
            d[i] = rv;
            l += yp[i] * rv;
        }
        out = &sc[m];
    } else {
        const int j  = t - c;                        /* 1 .. c */
        const int tp = sigma(c - j);                 /* tau_{j-1} */
        const float coef = rh[tp] * sc[c - j] - rh[tp] * sc[m + j - 1];
        const float* sp = S0 + (size_t)tp * n;
        const float* dv = (j < c) ? Y0 + (size_t)sigma(c - 1 - j) * n : gs;
        FLASH_GRID_STRIDE(i, n) {
            const float rv = d[i] + coef * sp[i];
            d[i] = rv;
            l += dv[i] * rv;
        }
        out = (j < c) ? &sc[m + j] : &sc[2 * m + 2];
    }
    l = block_sum(l);
    if (threadIdx.x == 0) atomicAdd(out, l);
}

/* The default starting point: zero. */
__global__ void k_zero(Batch b, float* __restrict__ x) {
    const size_t base = (size_t)b.slot[blockIdx.y] * b.n;
    FLASH_GRID_STRIDE(i, b.n) x[base + i] = 0.0f;
}

struct SlotState {
    int    problem = -1;      /* -1: free */
    bool   fresh = false;     /* pending evaluation is at the starting point */
    bool   ginf_known = false;
    Status status = Status::MaxIterations;
    int    iter = 0, ls = 0, stall = 0, head = 0, count = 0, evals = 0;
    float  step = 0.0f, f_cur = 0.0f, gtd = 0.0f, ginf = 0.0f;
};

/* The device buffers, carved from the workspace. */
struct Buffers {
    float *x = nullptr, *xt = nullptr, *g = nullptr, *gt = nullptr, *dir = nullptr;
    float *sbuf = nullptr, *ybuf = nullptr, *rho = nullptr, *gamma = nullptr;
    float *acc = nullptr;     /* [s.y, y.y] per slot, zero between steps      */
    float *ginf = nullptr;    /* ||g||_inf per slot, measured on demand       */
    float *scr = nullptr;     /* two-loop scratch, 2m + 3 per slot            */
    float *f = nullptr;       /* objective per slot                           */
};

inline Buffers carve(Carver& c, int n, int S, int m) {
    const size_t Sn = (size_t)S * n;
    Buffers b;
    b.x     = c.take<float>(Sn);
    b.xt    = c.take<float>(Sn);
    b.g     = c.take<float>(Sn);
    b.gt    = c.take<float>(Sn);
    b.dir   = c.take<float>(Sn);
    b.sbuf  = c.take<float>(Sn * m);
    b.ybuf  = c.take<float>(Sn * m);
    b.rho   = c.take<float>((size_t)S * m);
    b.gamma = c.take<float>((size_t)S);
    b.acc   = c.take<float>((size_t)2 * S);
    b.ginf  = c.take<float>((size_t)S);
    b.scr   = c.take<float>((size_t)S * (2 * m + 3));
    b.f     = c.take<float>((size_t)S);
    return b;
}

}  // namespace
}  // namespace detail

using namespace detail;

// ---------------------------------------------------------------------------
// BatchObjective defaults
// ---------------------------------------------------------------------------

void BatchObjective::initialize(const Batch& batch, float* x, cudaStream_t stream) {
    if (batch.size <= 0) return;
    const int blocks = std::max(1, std::min((batch.n + 1023) / 1024, 64));
    k_zero<<<dim3(blocks, batch.size), kThreads, 0, stream>>>(batch, x);
    FLASH_LAUNCHED();
}

void BatchObjective::move(int, int, cudaStream_t) {}

// ---------------------------------------------------------------------------
// BatchedSolver
// ---------------------------------------------------------------------------

struct BatchedSolver::Impl {
    int          n = 0, S = 0, m = 0;
    Options      opt;
    cudaStream_t stream = nullptr;
    int          num_sm = 1;
    std::unique_ptr<Workspace> ws_mem;
    Buffers      buf;
    float*       h_mem = nullptr;   /* host read-back staging, host_floats()  */
    bool         own_host = false;
    float*       h_f = nullptr;     /* S objective values                     */
    float*       h_scr = nullptr;   /* S * (2m + 3) two-loop scalars          */
    float*       h_ginf = nullptr;  /* S                                      */
    std::vector<SlotState> st;

    Impl(int n_, int S_, const Options& o, cudaStream_t s)
        : n(n_), S(S_), m(o.history), opt(o), stream(s) {}

    ~Impl() {
        if (own_host && h_mem) {
            cudaStreamSynchronize(stream);   /* no copy may still target it */
            cudaFreeHost(h_mem);
        }
    }

    static size_t host_floats(int S, int m) { return (size_t)S * (2 * m + 3 + 2); }

    void setup(void* workspace, size_t bytes, void* host, size_t host_bytes) {
        const size_t need = BatchedSolver::workspace_bytes(n, S, opt);
        if (workspace) ws_mem.reset(new Workspace(workspace, bytes, need));
        else           ws_mem.reset(new Workspace(need, stream));
        Carver c(ws_mem->get());
        buf = carve(c, n, S, m);
        int dev = 0, v = 0;
        FLASH_CUDA(cudaGetDevice(&dev));
        FLASH_CUDA(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
        num_sm = std::max(1, v);
        const size_t hneed = host_floats(S, m) * sizeof(float);
        if (host) {
            if (host_bytes < hneed)
                throw std::invalid_argument("flash_lbfgs: host workspace of " +
                                            std::to_string(host_bytes) + " bytes is smaller than the " +
                                            std::to_string(hneed) + " needed");
            h_mem = static_cast<float*>(host);
        } else {
            FLASH_CUDA(cudaHostAlloc(&h_mem, hneed, cudaHostAllocDefault));
            own_host = true;
        }
        h_f    = h_mem;
        h_ginf = h_mem + S;
        h_scr  = h_mem + 2 * S;
    }

    int scr_width() const { return 2 * m + 3; }

    int vec_blocks(int entries) const {
        const int want = (n + kThreads * 4 - 1) / (kThreads * 4);
        const int cap  = std::max(1, (num_sm * 8) / std::max(1, entries));
        return std::max(1, std::min(want, cap));
    }
    dim3 vec_grid(const SlotTable& a) const { return dim3(vec_blocks(a.n), a.n); }

    void add(SlotTable& a, int s) const {
        const SlotState& z = st[s];
        const int e = a.n++;
        a.slot[e] = s; a.problem[e] = z.problem; a.count[e] = z.count;
        a.head[e] = z.head; a.step[e] = z.step;
    }

    Batch batch(const SlotTable& a) const {
        Batch b;
        b.n = n;
        b.size = a.n;
        for (int e = 0; e < a.n; ++e) { b.slot[e] = a.slot[e]; b.problem[e] = a.problem[e]; }
        return b;
    }

    /* starting points: x from the objective, the first trial point = x */
    void load(BatchObjective& obj, const SlotTable& la) {
        obj.initialize(batch(la), buf.x, stream);
        k_scale_copy<<<vec_grid(la), kThreads, 0, stream>>>(la, buf.xt, buf.x, 1.0f, n);
        FLASH_LAUNCHED();
    }

    void finish(std::vector<int>& finished, int s, Status why) {
        st[s].status = why;
        finished.push_back(s);
    }

    void move_slot(BatchObjective& obj, int src, int dst);
    BatchStats solve(BatchObjective& obj, int problems);
};

/* Move an active slot's state into a free slot, so active slots stay
 * contiguous and the objective only spans live rows once the queue drains.
 * g_trial is not moved: the next evaluation overwrites it. */
void BatchedSolver::Impl::move_slot(BatchObjective& obj, int src, int dst) {
    const size_t v = (size_t)n * sizeof(float), h = (size_t)m * v;
    float* vecs[] = {buf.x, buf.xt, buf.g, buf.dir};
    for (float* p : vecs)
        FLASH_CUDA(cudaMemcpyAsync(p + (size_t)dst * n, p + (size_t)src * n, v,
                                   cudaMemcpyDeviceToDevice, stream));
    FLASH_CUDA(cudaMemcpyAsync(buf.sbuf + (size_t)dst * m * n, buf.sbuf + (size_t)src * m * n, h,
                               cudaMemcpyDeviceToDevice, stream));
    FLASH_CUDA(cudaMemcpyAsync(buf.ybuf + (size_t)dst * m * n, buf.ybuf + (size_t)src * m * n, h,
                               cudaMemcpyDeviceToDevice, stream));
    FLASH_CUDA(cudaMemcpyAsync(buf.rho + dst * m, buf.rho + src * m, m * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
    FLASH_CUDA(cudaMemcpyAsync(buf.gamma + dst, buf.gamma + src, sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
    obj.move(src, dst, stream);
    st[dst] = st[src];
    st[src] = SlotState();
}

BatchStats BatchedSolver::Impl::solve(BatchObjective& obj, int problems) {
    BatchStats tally;
    tally.slots = S;
    if (problems < 0) throw std::invalid_argument("flash_lbfgs: solve() needs problems >= 0");
    if (problems == 0) return tally;
    const int sw = scr_width();

    /* ---- Fill the slots with the first problems ---- */
    st.assign(S, SlotState());
    int next = 0, n_active = 0;
    {
        SlotTable la{};
        for (int s = 0; s < S && next < problems; ++s, ++n_active) {
            st[s].problem = next++;
            st[s].fresh = true;
            add(la, s);
        }
        load(obj, la);
    }

    /* the s.y, y.y sums start at zero; k_curvature re-zeroes what it reads */
    FLASH_CUDA(cudaMemsetAsync(buf.acc, 0, (size_t)2 * S * sizeof(float), stream));

    std::vector<int> finished;
    std::vector<Result> results;
    while (n_active > 0) {
        /* ---- 1. f and grad f at the pending trial point of every active slot ---- */
        {
            SlotTable ev{};
            for (int s = 0; s < n_active; ++s) add(ev, s);
            obj.evaluate(batch(ev), buf.xt, buf.gt, buf.f, stream);
        }
        FLASH_CUDA(cudaMemcpyAsync(h_f, buf.f, (size_t)n_active * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        FLASH_LAUNCHED();
        FLASH_CUDA(cudaStreamSynchronize(stream));
        ++tally.rounds;
        tally.evaluations += n_active;

        /* ---- 2. Armijo test / first-evaluation bookkeeping, per slot ---- */
        SlotTable commit{}, accept{}, need_dir{}, trial{}, unmeasured{};
        finished.clear();
        for (int s = 0; s < n_active; ++s) {
            SlotState& z = st[s];
            ++z.evals;
            const float f = h_f[s];
            if (z.fresh) {
                z.fresh = false;
                z.f_cur = f;
                add(commit, s);
                if (opt.max_iterations <= 0) {
                    finish(finished, s, Status::MaxIterations);
                    add(unmeasured, s);
                } else {
                    add(need_dir, s);
                }
                continue;
            }
            if (f <= z.f_cur + opt.armijo_c1 * z.step * z.gtd) {
                add(accept, s);                 /* writes ring slot z.head */
                z.head = (z.head + 1) % m;
                if (z.count < m) ++z.count;
                const float f_prev = z.f_cur;
                z.f_cur = f;
                ++z.iter;
                z.ginf_known = false;
                if (fabsf(f_prev - z.f_cur) <= opt.ftol * (fabsf(z.f_cur) + 1.0f)) ++z.stall;
                else                                                                z.stall = 0;
                if (opt.stall_patience > 0 && z.stall >= opt.stall_patience) {
                    finish(finished, s, Status::Stalled);
                    add(unmeasured, s);
                } else if (z.iter >= opt.max_iterations) {
                    finish(finished, s, Status::MaxIterations);
                    add(unmeasured, s);
                } else {
                    add(need_dir, s);
                }
            } else {
                z.step *= opt.backtrack;
                ++z.ls;
                if (z.step < opt.min_step || z.ls >= opt.max_linesearch)
                    finish(finished, s, Status::LineSearchFailed);
                else
                    add(trial, s);
            }
        }

        if (commit.n)
            k_scale_copy<<<vec_grid(commit), kThreads, 0, stream>>>(commit, buf.g, buf.gt, 1.0f, n);
        if (accept.n) {
            k_accept<<<vec_grid(accept), kThreads, 0, stream>>>(
                accept, buf.x, buf.xt, buf.g, buf.gt, buf.sbuf, buf.ybuf, buf.acc, n, m);
            k_curvature<<<1, kMaxSlots, 0, stream>>>(accept, buf.acc, buf.rho, buf.gamma, m);
        }
        /* ||g||_inf where it has not been measured at the final point (only in
         * rounds where such a problem stops), read back at the next sync */
        const bool need_ginf = unmeasured.n > 0;
        if (need_ginf) {
            FLASH_CUDA(cudaMemsetAsync(buf.ginf, 0, (size_t)S * sizeof(float), stream));
            k_ginf<<<vec_grid(unmeasured), kThreads, 0, stream>>>(unmeasured, buf.g, buf.ginf, n);
            FLASH_CUDA(cudaMemcpyAsync(h_ginf, buf.ginf, (size_t)n_active * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        }
        bool ginf_synced = false;

        /* ---- 3. New search direction for slots starting an iteration ---- */
        if (need_dir.n) {
            FLASH_CUDA(cudaMemsetAsync(buf.scr, 0, (size_t)S * sw * sizeof(float), stream));
            int cmax = 0;
            for (int e = 0; e < need_dir.n; ++e) cmax = std::max(cmax, need_dir.count[e]);
            for (int t = 0; t <= 2 * cmax; ++t)
                k_twoloop<<<vec_grid(need_dir), kThreads, 0, stream>>>(
                    need_dir, t, buf.g, buf.dir, buf.sbuf, buf.ybuf, buf.rho, buf.gamma,
                    buf.scr, n, m);
            FLASH_CUDA(cudaMemcpyAsync(h_scr, buf.scr, (size_t)n_active * sw * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            FLASH_LAUNCHED();
            FLASH_CUDA(cudaStreamSynchronize(stream));
            ginf_synced = true;

            SlotTable fallback{};
            for (int e = 0; e < need_dir.n; ++e) {
                const int s = need_dir.slot[e];
                SlotState& z = st[s];
                const float* sc = h_scr + (size_t)s * sw;
                const float gg = sc[2 * m], ginf = sc[2 * m + 1];
                z.ginf = ginf;
                z.ginf_known = true;
                if (ginf <= opt.gtol) { finish(finished, s, Status::Converged); continue; }
                float gtd = (z.count > 0) ? sc[2 * m + 2] : -gg;
                if (!(gtd < 0.0f)) { add(fallback, s); gtd = -gg; }
                z.gtd  = gtd;
                z.step = (z.iter == 0) ? fminf(1.0f, 1.0f / (ginf + 1e-12f)) : 1.0f;
                z.ls   = 0;
                add(trial, s);
            }
            if (fallback.n)
                k_scale_copy<<<vec_grid(fallback), kThreads, 0, stream>>>(fallback, buf.dir, buf.g,
                                                                          -1.0f, n);
        }
        if (trial.n)
            k_trial<<<vec_grid(trial), kThreads, 0, stream>>>(trial, buf.xt, buf.x, buf.dir, n);

        /* ---- 4. Retire finished problems, refill from the queue, compact ---- */
        if (!finished.empty()) {
            if (need_ginf && !ginf_synced) {
                FLASH_LAUNCHED();
                FLASH_CUDA(cudaStreamSynchronize(stream));
            }
            std::sort(finished.begin(), finished.end());
            SlotTable done{};
            results.clear();
            for (int s : finished) {
                SlotState& z = st[s];
                add(done, s);
                if (!z.ginf_known) z.ginf = h_ginf[s];
                Result r;
                r.status      = z.status;
                r.iterations  = z.iter;
                r.evaluations = z.evals;
                r.f           = z.f_cur;
                r.grad_inf    = z.ginf;
                results.push_back(r);
                tally.iterations += z.iter;
                tally.f_sum += z.f_cur;
                switch (z.status) {
                    case Status::Converged:        ++tally.converged; break;
                    case Status::Stalled:          ++tally.stalled; break;
                    case Status::MaxIterations:    ++tally.max_iterations; break;
                    case Status::LineSearchFailed: ++tally.line_search_failed; break;
                }
            }
            obj.finalize(batch(done), buf.x, results.data(), stream);
            SlotTable la{};
            for (int s : finished) {
                st[s] = SlotState();
                if (next < problems) {
                    st[s].problem = next++;
                    st[s].fresh = true;
                    add(la, s);
                }
            }
            if (la.n) load(obj, la);

            int lo = 0, hi = n_active - 1;
            for (;;) {
                while (lo <= hi && st[lo].problem >= 0) ++lo;
                while (hi > lo && st[hi].problem < 0) --hi;
                if (lo >= hi) break;
                move_slot(obj, hi, lo);
            }
            n_active = 0;
            while (n_active < S && st[n_active].problem >= 0) ++n_active;
        }
        FLASH_LAUNCHED();
    }
    FLASH_CUDA(cudaStreamSynchronize(stream));
    return tally;
}

// ---------------------------------------------------------------------------

size_t BatchedSolver::workspace_bytes(int n, int slots, const Options& options) {
    validate(options);
    if (n < 1) throw std::invalid_argument("flash_lbfgs: BatchedSolver needs n >= 1");
    if (slots < 1 || slots > kMaxSlots)
        throw std::invalid_argument("flash_lbfgs: BatchedSolver needs 1 <= slots <= " +
                                    std::to_string(kMaxSlots));
    if ((size_t)n * slots > (size_t)INT32_MAX)
        throw std::invalid_argument("flash_lbfgs: slots * n exceeds the kernels' index range");
    Carver c;
    carve(c, n, slots, options.history);
    return c.used();
}

size_t BatchedSolver::host_workspace_bytes(int slots, const Options& options) {
    validate(options);
    if (slots < 1 || slots > kMaxSlots)
        throw std::invalid_argument("flash_lbfgs: BatchedSolver needs 1 <= slots <= " +
                                    std::to_string(kMaxSlots));
    return Impl::host_floats(slots, options.history) * sizeof(float);
}

BatchedSolver::BatchedSolver(int n, int slots, const Options& options, cudaStream_t stream)
    : impl_(new Impl(n, slots, options, stream)) {
    impl_->setup(nullptr, 0, nullptr, 0);
}

BatchedSolver::BatchedSolver(int n, int slots, const Options& options, cudaStream_t stream,
                             void* workspace, size_t workspace_bytes,
                             void* host_workspace, size_t host_workspace_bytes)
    : impl_(new Impl(n, slots, options, stream)) {
    if (!workspace) throw std::invalid_argument("flash_lbfgs: workspace pointer is null");
    impl_->setup(workspace, workspace_bytes, host_workspace, host_workspace_bytes);
}

BatchedSolver::~BatchedSolver() = default;
BatchedSolver::BatchedSolver(BatchedSolver&&) noexcept = default;
BatchedSolver& BatchedSolver::operator=(BatchedSolver&&) noexcept = default;

BatchStats BatchedSolver::solve(BatchObjective& objective, int problems) {
    return impl_->solve(objective, problems);
}

int            BatchedSolver::size() const noexcept { return impl_->n; }
int            BatchedSolver::slots() const noexcept { return impl_->S; }
const Options& BatchedSolver::options() const noexcept { return impl_->opt; }
cudaStream_t   BatchedSolver::stream() const noexcept { return impl_->stream; }
float*         BatchedSolver::directions() const noexcept { return impl_->buf.dir; }
size_t         BatchedSolver::directions_bytes() const noexcept {
    return (size_t)impl_->S * impl_->n * sizeof(float);
}

}  // namespace flash_lbfgs
