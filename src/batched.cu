// batched.cu -- flash_lbfgs::BatchedSolver, many L-BFGS problems in lockstep.
//
// Each slot runs Solver's algorithm (Armijo backtracking, ring-buffer
// history, curvature guards, stall net, steepest-descent fallback); only the
// vector ops are batched, so one launch covers every slot that needs it, and
// the dot products of the two-loop recursion are fused into the passes that
// produce their operands. Per round the host reads back the objective values
// and, for slots starting an iteration, a few scalars of the two-loop.
//
// Per-slot vectors are rows of (slots, ld) arrays, ld = padded_size(n), the
// padding held at zero, so the element-wise kernels move float4s: 16-byte
// accesses keep more bytes in flight than scalar ones. Every op is
// element-wise or a sum over elements, so a zero pad stays zero and adds
// nothing to a dot product. x and the trial point live in two arrays, P0 and
// P1, g and the trial gradient in Q0 and Q1; a slot's bank bit says which of
// each pair holds the current point, and accepting a step flips the bit
// instead of copying the trial vectors over the current ones.
//
// Kernels take a SlotTable by value; blockIdx.y selects the entry, a
// grid-stride loop over blockIdx.x covers its vector.
#include <cuda_fp16.h>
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
    int   bank   [kMaxSlots];  /* which of P0/P1, Q0/Q1 holds x, g */
    float step   [kMaxSlots];  /* line-search step            */
};

/* The x and g banks. Row slot of X is the current point, of XT the trial
 * point; likewise G and GT. */
struct Banks {
    float *P0, *P1, *Q0, *Q1;
    int    ld;
    __host__ __device__ float* X (const SlotTable& a, int e) const { return (a.bank[e] ? P1 : P0) + (size_t)a.slot[e] * ld; }
    __host__ __device__ float* XT(const SlotTable& a, int e) const { return (a.bank[e] ? P0 : P1) + (size_t)a.slot[e] * ld; }
    __host__ __device__ float* G (const SlotTable& a, int e) const { return (a.bank[e] ? Q1 : Q0) + (size_t)a.slot[e] * ld; }
    __host__ __device__ float* GT(const SlotTable& a, int e) const { return (a.bank[e] ? Q0 : Q1) + (size_t)a.slot[e] * ld; }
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
 * float4 access
 * =========================================================================*/
__device__ __forceinline__ float4 ld4(const float* p, int i) {
    return reinterpret_cast<const float4*>(p)[i];
}
__device__ __forceinline__ void st4(float* p, int i, float4 v) {
    reinterpret_cast<float4*>(p)[i] = v;
}
/* History element: float, or __half with Options::fp16_history. sth4 returns
 * the values actually stored, which the curvature sums then use. */
__device__ __forceinline__ float4 ldh4(const __half* p, int i) {
    const uint2 u = reinterpret_cast<const uint2*>(p)[i];
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 sth4(__half* p, int i, float4 v) {
    __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<unsigned int*>(&a);
    u.y = *reinterpret_cast<unsigned int*>(&b);
    reinterpret_cast<uint2*>(p)[i] = u;
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    return make_float4(fa.x, fa.y, fb.x, fb.y);
}
__device__ __forceinline__ float4 ldh4(const float* p, int i) {
    return reinterpret_cast<const float4*>(p)[i];
}
__device__ __forceinline__ float4 sth4(float* p, int i, float4 v) {
    reinterpret_cast<float4*>(p)[i] = v;
    return v;
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

/* =========================================================================
 * Batched L-BFGS vector ops (n4 = ld / 4 float4s per row)
 * =========================================================================*/

/* The steepest-descent fallback dir = -g. */
__global__ void k_neg_g(SlotTable a, Banks b, float* __restrict__ dir) {
    const float* g = b.G(a, blockIdx.y);
    float* d = dir + (size_t)a.slot[blockIdx.y] * b.ld;
    FLASH_GRID_STRIDE(i, b.ld / 4) {
        const float4 v = ld4(g, i);
        st4(d, i, make_float4(-v.x, -v.y, -v.z, -v.w));
    }
}

/* x_trial = x + step * dir */
__global__ void k_trial(SlotTable a, Banks b, const float* __restrict__ dir) {
    const float* x = b.X(a, blockIdx.y);
    float* xt = b.XT(a, blockIdx.y);
    const float* d0 = dir + (size_t)a.slot[blockIdx.y] * b.ld;
    const float step = a.step[blockIdx.y];
    FLASH_GRID_STRIDE(i, b.ld / 4) {
        const float4 u = ld4(x, i), d = ld4(d0, i);
        st4(xt, i, make_float4(u.x + step * d.x, u.y + step * d.y,
                               u.z + step * d.z, u.w + step * d.w));
    }
}

/* Accepted step, one pass: s_k = x_trial - x, y_k = g_trial - g into ring
 * slot head, and accumulate s.y, y.y into acc[2s], acc[2s + 1] (zero on
 * entry). Runs on the bank from before the step; the caller commits
 * x <- x_trial and g <- g_trial by flipping the slot's bank bit. */
template <typename Hist>
__global__ void k_accept(SlotTable a, Banks b, Hist* __restrict__ sbuf, Hist* __restrict__ ybuf,
                         float* __restrict__ acc, int m) {
    const int e = blockIdx.y, s = a.slot[e], ld = b.ld;
    const float *x = b.X(a, e), *xt = b.XT(a, e), *g = b.G(a, e), *gt = b.GT(a, e);
    Hist* sv = sbuf + ((size_t)s * m + a.head[e]) * ld;
    Hist* yv = ybuf + ((size_t)s * m + a.head[e]) * ld;
    float lsy = 0.0f, lyy = 0.0f;
    FLASH_GRID_STRIDE(i, ld / 4) {
        const float4 xn = ld4(xt, i), gn = ld4(gt, i);
        const float4 xo = ld4(x, i),  go = ld4(g, i);
        const float4 sd = make_float4(xn.x - xo.x, xn.y - xo.y, xn.z - xo.z, xn.w - xo.w);
        const float4 yd = make_float4(gn.x - go.x, gn.y - go.y, gn.z - go.z, gn.w - go.w);
        const float4 sr = sth4(sv, i, sd), yr = sth4(yv, i, yd);
        lsy += dot4(sr, yr);
        lyy += dot4(yr, yr);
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
__global__ void k_ginf(SlotTable a, Banks b, float* __restrict__ ginf) {
    const float* gs = b.G(a, blockIdx.y);
    float lmax = 0.0f;
    FLASH_GRID_STRIDE(i, b.ld / 4) {
        const float4 v = ld4(gs, i);
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    lmax = block_max(lmax);
    if (threadIdx.x == 0) atomic_max_nonneg(&ginf[a.slot[blockIdx.y]], lmax);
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
 *   t = 2c       r += (alpha - beta) s_t(c-1); g.d = g.r; x_trial = x + r
 * s_j (sigma) is the j-th newest pair, t_j (tau) = s_{c-1-j} the j-th oldest.
 * With c = 0 the single step t = 0 leaves dir = -g. Per-slot scratch sc
 * (2m + 3 floats): [a1 (m), a2 (m), g.g, ||g||_inf, g.d], zeroed before t = 0.
 *
 * The last pass also writes the trial point x + dir: with history the step
 * is 1 (c > 0 implies an accepted step, after which every search starts from
 * the unit step). A slot that then needs the -g fallback gets k_trial. */
template <typename Hist>
__global__ void k_twoloop(SlotTable a, Banks b, int t, float* __restrict__ dir,
                          const Hist* __restrict__ sbuf, const Hist* __restrict__ ybuf,
                          const float* __restrict__ rho_hist, const float* __restrict__ gamma,
                          float* __restrict__ scr, int m) {
    const int e = blockIdx.y, s = a.slot[e], c = a.count[e], h = a.head[e];
    if (t > 2 * c) return;
    const int ld = b.ld, n4 = ld / 4;

    const size_t base = (size_t)s * ld;
    const float* gs = b.G(a, e);
    float*       d  = dir + base;
    float*       sc = scr + (size_t)s * (2 * m + 3);
    const Hist* S0 = sbuf + (size_t)s * m * ld;
    const Hist* Y0 = ybuf + (size_t)s * m * ld;
    const float* rh = rho_hist + (size_t)s * m;
    auto sigma = [&](int j) { return (h - 1 - j + 2 * m) % m; };

    if (t == 0) {
        const Hist* sv = (c > 0) ? S0 + (size_t)sigma(0) * ld : nullptr;
        float l_dot = 0.0f, l_gg = 0.0f, l_max = 0.0f;
        FLASH_GRID_STRIDE(i, n4) {
            const float4 gi = ld4(gs, i);
            st4(d, i, make_float4(-gi.x, -gi.y, -gi.z, -gi.w));
            l_gg += dot4(gi, gi);
            l_max = fmaxf(l_max, fmaxf(fmaxf(fabsf(gi.x), fabsf(gi.y)),
                                       fmaxf(fabsf(gi.z), fabsf(gi.w))));
            if (c > 0) l_dot -= dot4(ldh4(sv, i), gi);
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
        const Hist* yp = Y0 + (size_t)sp * ld;
        const Hist* sv = S0 + (size_t)sigma(t) * ld;
        FLASH_GRID_STRIDE(i, n4) {
            const float4 dv = ld4(d, i), y = ldh4(yp, i);
            const float4 qv = make_float4(dv.x - alpha * y.x, dv.y - alpha * y.y,
                                          dv.z - alpha * y.z, dv.w - alpha * y.w);
            st4(d, i, qv);
            l += dot4(ldh4(sv, i), qv);
        }
        out = &sc[t];
    } else if (t == c) {
        const int sp = sigma(c - 1);                 /* newest-last == oldest */
        const float alpha = rh[sp] * sc[c - 1];
        const float gm = gamma[s];
        const Hist* yp = Y0 + (size_t)sp * ld;
        FLASH_GRID_STRIDE(i, n4) {
            const float4 dv = ld4(d, i), y = ldh4(yp, i);
            const float4 rv = make_float4(gm * (dv.x - alpha * y.x), gm * (dv.y - alpha * y.y),
                                          gm * (dv.z - alpha * y.z), gm * (dv.w - alpha * y.w));
            st4(d, i, rv);
            l += dot4(y, rv);
        }
        out = &sc[m];
    } else {
        const int j  = t - c;                        /* 1 .. c */
        const int tp = sigma(c - j);                 /* tau_{j-1} */
        const float coef = rh[tp] * sc[c - j] - rh[tp] * sc[m + j - 1];
        const Hist* sp = S0 + (size_t)tp * ld;
        const Hist* dvh = (j < c) ? Y0 + (size_t)sigma(c - 1 - j) * ld : nullptr;
        const bool fuse = (j == c);
        const float* xs = fuse ? b.X(a, e) : nullptr;
        float* xts = fuse ? b.XT(a, e) : nullptr;
        FLASH_GRID_STRIDE(i, n4) {
            const float4 d0 = ld4(d, i), sx = ldh4(sp, i);
            const float4 rv = make_float4(d0.x + coef * sx.x, d0.y + coef * sx.y,
                                          d0.z + coef * sx.z, d0.w + coef * sx.w);
            st4(d, i, rv);
            l += dot4(dvh ? ldh4(dvh, i) : ld4(gs, i), rv);
            if (fuse) {
                const float4 u = ld4(xs, i);
                st4(xts, i, make_float4(u.x + rv.x, u.y + rv.y, u.z + rv.z, u.w + rv.w));
            }
        }
        out = (j < c) ? &sc[m + j] : &sc[2 * m + 2];
    }
    l = block_sum(l);
    if (threadIdx.x == 0) atomicAdd(out, l);
}

/* gather_x / scatter_g: row e of a (size, ld) matrix <-> the entry's row */
__global__ void k_gather_x(Batch b, float* __restrict__ dst, int ld) {
    const float* x = b.x[blockIdx.y];
    float* d = dst + (size_t)blockIdx.y * ld;
    FLASH_GRID_STRIDE(i, b.n) d[i] = x[i];
}
__global__ void k_scatter_g(Batch b, const float* __restrict__ src, int ld) {
    const float* r = src + (size_t)blockIdx.y * ld;
    float* g = b.g[blockIdx.y];
    FLASH_GRID_STRIDE(i, b.n) g[i] = r[i];
}

/* The default starting point: zero, padding included. */
__global__ void k_zero(Batch b) {
    float* x = b.x[blockIdx.y];
    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    FLASH_GRID_STRIDE(i, padded_size(b.n) / 4) st4(x, i, z);
}

struct SlotState {
    int    problem = -1;      /* -1: free */
    bool   fresh = false;     /* pending evaluation is at the starting point */
    bool   ginf_known = false;
    Status status = Status::MaxIterations;
    int    iter = 0, ls = 0, stall = 0, head = 0, count = 0, evals = 0;
    int    bank = 0;          /* see SlotTable::bank */
    bool   restarted = false; /* searching along -g after a failed line search */
    float  step = 0.0f, f_cur = 0.0f, gtd = 0.0f, ginf = 0.0f;
};

/* The device buffers, carved from the workspace. */
struct Buffers {
    float *P0 = nullptr, *P1 = nullptr, *Q0 = nullptr, *Q1 = nullptr, *dir = nullptr;
    void  *sbuf = nullptr, *ybuf = nullptr;   /* float, or __half with fp16_history */
    float *rho = nullptr, *gamma = nullptr;
    float *acc = nullptr;     /* [s.y, y.y] per slot, zero between steps      */
    float *ginf = nullptr;    /* ||g||_inf per slot, measured on demand       */
    float *scr = nullptr;     /* two-loop scratch, 2m + 3 per slot            */
    float *f = nullptr;       /* objective per slot                           */
};

inline size_t history_element(bool half) { return half ? sizeof(__half) : sizeof(float); }

inline Buffers carve(Carver& c, int ld, int S, int m, bool half) {
    const size_t Sn = (size_t)S * ld;
    Buffers b;
    b.P0    = c.take<float>(Sn);      /* P0 .. dir first, contiguous but for */
    b.P1    = c.take<float>(Sn);      /* alignment: zeroed in one memset     */
    b.Q0    = c.take<float>(Sn);
    b.Q1    = c.take<float>(Sn);
    b.dir   = c.take<float>(Sn);
    b.sbuf  = c.take<char>(Sn * m * history_element(half));
    b.ybuf  = c.take<char>(Sn * m * history_element(half));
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

void BatchObjective::initialize(const Batch& batch, cudaStream_t stream) {
    if (batch.size <= 0) return;
    const int blocks = std::max(1, std::min((padded_size(batch.n) + 4 * kThreads - 1) / (4 * kThreads), 64));
    k_zero<<<dim3(blocks, batch.size), kThreads, 0, stream>>>(batch);
    FLASH_LAUNCHED();
}

void BatchObjective::move(int, int, cudaStream_t) {}

namespace {
dim3 row_grid(const Batch& b) {
    return dim3(std::max(1, std::min((b.n + kThreads - 1) / kThreads, 64)), b.size);
}
void check_rows(const Batch& b, int ld, const char* what) {
    if (ld < b.n)
        throw std::invalid_argument(std::string("flash_lbfgs: ") + what + " needs ld >= n");
}
}  // namespace

void gather_x(const Batch& batch, float* dst, int ld, cudaStream_t stream) {
    check_rows(batch, ld, "gather_x");
    if (batch.size <= 0) return;
    k_gather_x<<<row_grid(batch), kThreads, 0, stream>>>(batch, dst, ld);
    FLASH_LAUNCHED();
}

void scatter_g(const Batch& batch, const float* src, int ld, cudaStream_t stream) {
    check_rows(batch, ld, "scatter_g");
    if (batch.size <= 0) return;
    k_scatter_g<<<row_grid(batch), kThreads, 0, stream>>>(batch, src, ld);
    FLASH_LAUNCHED();
}

// ---------------------------------------------------------------------------
// BatchedSolver
// ---------------------------------------------------------------------------

struct BatchedSolver::Impl {
    int          n = 0, ld = 0, S = 0, m = 0;
    Options      opt;
    cudaStream_t stream = nullptr;
    int          num_sm = 1;
    std::unique_ptr<Workspace> ws_mem;
    Buffers      buf;
    Banks        banks{};
    float*       h_mem = nullptr;   /* host read-back staging, host_floats()  */
    bool         own_host = false;
    float*       h_f = nullptr;     /* S objective values                     */
    float*       h_scr = nullptr;   /* S * (2m + 3) two-loop scalars          */
    float*       h_ginf = nullptr;  /* S                                      */
    std::vector<SlotState> st;

    Impl(int n_, int S_, const Options& o, cudaStream_t s)
        : n(n_), ld(padded_size(n_)), S(S_), m(o.history), opt(o), stream(s) {}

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
        buf = carve(c, ld, S, m, opt.fp16_history);
        banks = Banks{buf.P0, buf.P1, buf.Q0, buf.Q1, ld};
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
        const int want = (ld + kThreads * 4 - 1) / (kThreads * 4);
        const int cap  = std::max(1, (num_sm * 8) / std::max(1, entries));
        return std::max(1, std::min(want, cap));
    }
    dim3 vec_grid(const SlotTable& a) const { return dim3(vec_blocks(a.n), a.n); }

    void add(SlotTable& a, int s) const {
        const SlotState& z = st[s];
        const int e = a.n++;
        a.slot[e] = s; a.problem[e] = z.problem; a.count[e] = z.count;
        a.head[e] = z.head; a.step[e] = z.step; a.bank[e] = z.bank;
    }

    /* The objective's view of a table: the trial rows (initialize, evaluate)
     * or the current ones (finalize). */
    enum class Rows { Start, Trial, Current };
    Batch batch(const SlotTable& a, Rows rows) const {
        Batch b;
        b.n = n;
        b.size = a.n;
        for (int e = 0; e < a.n; ++e) {
            b.slot[e] = a.slot[e];
            b.problem[e] = a.problem[e];
            b.x[e] = (rows == Rows::Current) ? banks.X(a, e) : banks.XT(a, e);
            b.g[e] = (rows == Rows::Current) ? banks.G(a, e)
                   : (rows == Rows::Trial)   ? banks.GT(a, e) : nullptr;
        }
        return b;
    }

    void finish(std::vector<int>& finished, int s, Status why) {
        st[s].status = why;
        finished.push_back(s);
    }

    template <typename Hist> void two_loop(const SlotTable& need_dir, int cmax);
    void move_slot(BatchObjective& obj, int src, int dst);
    BatchStats solve(BatchObjective& obj, int problems);
};

template <typename Hist>
void BatchedSolver::Impl::two_loop(const SlotTable& need_dir, int cmax) {
    for (int t = 0; t <= 2 * cmax; ++t)
        k_twoloop<Hist><<<vec_grid(need_dir), kThreads, 0, stream>>>(
            need_dir, banks, t, buf.dir, static_cast<const Hist*>(buf.sbuf),
            static_cast<const Hist*>(buf.ybuf), buf.rho, buf.gamma, buf.scr, m);
}

/* Move an active slot's state into a free slot, so active slots stay
 * contiguous and the objective only spans live rows once the queue drains.
 * The bank bit moves with the state, so each row stays in its array; the
 * trial gradient is not moved: the next evaluation overwrites it. */
void BatchedSolver::Impl::move_slot(BatchObjective& obj, int src, int dst) {
    const size_t v = (size_t)ld * sizeof(float);
    const size_t h = (size_t)m * ld * history_element(opt.fp16_history);
    const size_t so = (size_t)src * ld, d_o = (size_t)dst * ld;
    float* vecs[] = {buf.P0, buf.P1, st[src].bank ? buf.Q1 : buf.Q0, buf.dir};
    for (float* p : vecs)
        FLASH_CUDA(cudaMemcpyAsync(p + d_o, p + so, v, cudaMemcpyDeviceToDevice, stream));
    char *sb = static_cast<char*>(buf.sbuf), *yb = static_cast<char*>(buf.ybuf);
    FLASH_CUDA(cudaMemcpyAsync(sb + dst * h, sb + src * h, h, cudaMemcpyDeviceToDevice, stream));
    FLASH_CUDA(cudaMemcpyAsync(yb + dst * h, yb + src * h, h, cudaMemcpyDeviceToDevice, stream));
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

    /* Every row's padding must start at zero (and the objective never writes
     * it). x, g, their trial banks and the directions sit first in the
     * workspace; the gaps between them are alignment padding of its own. */
    FLASH_CUDA(cudaMemsetAsync(buf.P0, 0,
                               (size_t)(reinterpret_cast<char*>(buf.dir + (size_t)S * ld) -
                                        reinterpret_cast<char*>(buf.P0)),
                               stream));
    /* the s.y, y.y sums start at zero; k_curvature re-zeroes what it reads */
    FLASH_CUDA(cudaMemsetAsync(buf.acc, 0, (size_t)2 * S * sizeof(float), stream));

    /* ---- Fill the slots with the first problems. A fresh slot's starting
     * point goes into its trial row, which the first evaluation commits. ---- */
    st.assign(S, SlotState());
    int next = 0, n_active = 0;
    {
        SlotTable la{};
        for (int s = 0; s < S && next < problems; ++s, ++n_active) {
            st[s].problem = next++;
            st[s].fresh = true;
            add(la, s);
        }
        obj.initialize(batch(la, Rows::Start), stream);
    }

    std::vector<int> finished;
    std::vector<Result> results;
    while (n_active > 0) {
        /* ---- 1. f and grad f at the pending trial point of every active slot ---- */
        {
            SlotTable ev{};
            for (int s = 0; s < n_active; ++s) add(ev, s);
            obj.evaluate(batch(ev, Rows::Trial), buf.f, stream);
        }
        FLASH_CUDA(cudaMemcpyAsync(h_f, buf.f, (size_t)n_active * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        FLASH_LAUNCHED();
        FLASH_CUDA(cudaStreamSynchronize(stream));
        ++tally.rounds;
        tally.evaluations += n_active;

        /* ---- 2. Armijo test / first-evaluation bookkeeping, per slot. A
         * table entry captures the bank at add(): accept is added before its
         * flip (k_accept differences the old and the trial bank), everything
         * after a flip sees the new one. ---- */
        SlotTable accept{}, need_dir{}, trial{}, unmeasured{};
        finished.clear();
        for (int s = 0; s < n_active; ++s) {
            SlotState& z = st[s];
            ++z.evals;
            const float f = h_f[s];
            if (z.fresh) {
                z.fresh = false;
                z.f_cur = f;
                z.bank ^= 1;                    /* commit x, g <- the trial rows */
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
                z.bank ^= 1;                    /* commit x <- x_trial, g <- g_trial */
                z.head = (z.head + 1) % m;
                if (z.count < m) ++z.count;
                const float f_prev = z.f_cur;
                z.f_cur = f;
                ++z.iter;
                z.restarted = false;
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
                z.step = next_step(opt, z.step, z.f_cur, z.gtd, f);
                ++z.ls;
                if (z.step < opt.min_step || z.ls >= opt.max_linesearch) {
                    if (opt.restart_on_failure && z.count > 0 && !z.restarted) {
                        z.count = 0;            /* forget the history, retry along -g */
                        z.head = 0;
                        z.restarted = true;
                        add(need_dir, s);
                    } else {
                        finish(finished, s, Status::LineSearchFailed);
                    }
                } else {
                    add(trial, s);
                }
            }
        }

        if (accept.n) {
            if (opt.fp16_history)
                k_accept<__half><<<vec_grid(accept), kThreads, 0, stream>>>(
                    accept, banks, static_cast<__half*>(buf.sbuf), static_cast<__half*>(buf.ybuf),
                    buf.acc, m);
            else
                k_accept<float><<<vec_grid(accept), kThreads, 0, stream>>>(
                    accept, banks, static_cast<float*>(buf.sbuf), static_cast<float*>(buf.ybuf),
                    buf.acc, m);
            k_curvature<<<1, kMaxSlots, 0, stream>>>(accept, buf.acc, buf.rho, buf.gamma, m);
        }
        /* ||g||_inf where it has not been measured at the final point (only in
         * rounds where such a problem stops), read back at the next sync */
        const bool need_ginf = unmeasured.n > 0;
        if (need_ginf) {
            FLASH_CUDA(cudaMemsetAsync(buf.ginf, 0, (size_t)S * sizeof(float), stream));
            k_ginf<<<vec_grid(unmeasured), kThreads, 0, stream>>>(unmeasured, banks, buf.ginf);
            FLASH_CUDA(cudaMemcpyAsync(h_ginf, buf.ginf, (size_t)n_active * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        }
        bool ginf_synced = false;

        /* ---- 3. New search direction for slots starting an iteration; with
         * history its last pass also writes the trial point x + dir ---- */
        if (need_dir.n) {
            FLASH_CUDA(cudaMemsetAsync(buf.scr, 0, (size_t)S * sw * sizeof(float), stream));
            int cmax = 0;
            for (int e = 0; e < need_dir.n; ++e) cmax = std::max(cmax, need_dir.count[e]);
            if (opt.fp16_history) two_loop<__half>(need_dir, cmax);
            else                  two_loop<float>(need_dir, cmax);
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
                const float gg = sc[2 * m];
                const float ginf = (gg == gg) ? sc[2 * m + 1] : gg;   /* fmaxf drops a NaN, the sum keeps it */
                z.ginf = ginf;
                z.ginf_known = true;
                if (ginf <= opt.gtol) { finish(finished, s, Status::Converged); continue; }
                float gtd = (z.count > 0) ? sc[2 * m + 2] : -gg;
                const bool fb = !(gtd < 0.0f);
                if (fb) { add(fallback, s); gtd = -gg; }
                z.gtd  = gtd;
                /* restarted implies count == 0, so a slot whose trial point
                 * the two-loop wrote always has the unit step */
                z.step = (z.iter == 0 || z.restarted) ? fminf(1.0f, 1.0f / (ginf + 1e-12f)) : 1.0f;
                z.ls   = 0;
                if (z.count == 0 || fb) add(trial, s);
            }
            if (fallback.n)
                k_neg_g<<<vec_grid(fallback), kThreads, 0, stream>>>(fallback, banks, buf.dir);
        }
        if (trial.n)
            k_trial<<<vec_grid(trial), kThreads, 0, stream>>>(trial, banks, buf.dir);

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
            obj.finalize(batch(done, Rows::Current), results.data(), stream);
            SlotTable la{};
            for (int s : finished) {
                st[s] = SlotState();
                if (next < problems) {
                    st[s].problem = next++;
                    st[s].fresh = true;
                    add(la, s);
                }
            }
            if (la.n) obj.initialize(batch(la, Rows::Start), stream);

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
    if (n > kMaxN)
        throw std::invalid_argument("flash_lbfgs: BatchedSolver needs n <= 2^30");
    Carver c;
    carve(c, padded_size(n), slots, options.history, options.fp16_history);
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
    return (size_t)impl_->S * impl_->ld * sizeof(float);
}

}  // namespace flash_lbfgs
