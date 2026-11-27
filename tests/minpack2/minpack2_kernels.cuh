/* =========================================================================
 * minpack2_kernels.cuh — CUDA implementation of five unconstrained large-scale
 * minimization problems from the MINPACK-2 test problem collection
 * (Averick, Carter, More' & Xue, ANL/MCS-TM-150, 1992).
 *
 *   DPJB  Pressure distribution in a journal bearing   (dpjbfg.f)
 *   DSSC  Steady-state combustion                      (dsscfg.f)
 *   DMSA  Minimal surface area                         (dmsafg.f, dmsabc.f)
 *   DODC  Optimal design with composite materials      (dodcfg.f, dodcps.f)
 *   DEPT  Elastic-plastic torsion                      (deptfg.f)
 *
 * All five discretize a variational problem on an (nx+1)x(ny+1) grid of the
 * unit square using a triangulation into "lower" and "upper" triangles. The
 * reference Fortran accumulates the gradient by SCATTERING each element's
 * contribution onto its three nodes. That needs atomics (non-deterministic)
 * or scratch buffers on a GPU, so this implementation instead GATHERS: each
 * thread owns one node and re-evaluates the six elements incident to it.
 * That costs ~3x redundant element flops but needs no atomics and no scratch,
 * making f and grad bitwise reproducible run to run, which the tests rely on
 * when they compare optimiser trajectories bit for bit.
 *
 * Element/node geometry (1-based node indices i=1..nx, j=1..ny; nodes outside
 * that range are Dirichlet boundary data):
 *
 *   lower element L(a,b), a=0..nx, b=0..ny : nodes (a,b)[v] (a+1,b)[vr] (a,b+1)[vt]
 *       dvdx = (V(a+1,b) - V(a,b))/hx      dvdy = (V(a,b+1) - V(a,b))/hy
 *   upper element U(a,b), a=1..nx+1, b=1..ny+1 : nodes (a,b)[v] (a-1,b)[vl] (a,b-1)[vb]
 *       dvdx = (V(a,b) - V(a-1,b))/hx      dvdy = (V(a,b) - V(a,b-1))/hy
 *
 * Every interior node (i,j) is incident to exactly six elements:
 *   L(i,j) as v, L(i-1,j) as vr, L(i,j-1) as vt,
 *   U(i,j) as v, U(i,j+1) as vb, U(i+1,j) as vl
 * so the gather needs the 7-point stencil
 *   (i,j) (i-1,j) (i+1,j) (i,j-1) (i,j+1) (i-1,j+1) (i+1,j-1).
 *
 * Each problem is reduced to a common element model. With
 *   gx = S*W*dvdx/hx,  gy = S*W*dvdy/hy,  and a per-node additive term c(u):
 *   lower: g[v] += -gx-gy+c(v)   g[vr] += +gx+c(vr)   g[vt] += +gy+c(vt)
 *   upper: g[v] += +gx+gy+c(v)   g[vl] += -gx+c(vl)   g[vb] += -gy+c(vb)
 * where W and c() are problem specific and S is the quadrature scale.
 * ========================================================================= */
#ifndef MINPACK2_KERNELS_CUH
#define MINPACK2_KERNELS_CUH

#include <cuda_runtime.h>
#include <cmath>

enum M2Problem { M2_DPJB = 0, M2_DSSC = 1, M2_DMSA = 2, M2_DODC = 3, M2_DEPT = 4 };

#define M2_NPROB 5

template <class R>
struct M2Params {
    int nx, ny, n;
    R   hx, hy, hxhy, area;
    /* DSSC / DODC */
    R   lambda;
    /* DPJB */
    R   ecc, bdom, ehxhy;
    /* DEPT */
    R   cpar;
    /* DODC piecewise thresholds */
    R   t1, t2, mu1, mu2;
    /* DMSA boundary data (device pointers, sizes nx+2 / ny+2) */
    const R* bottom;
    const R* top;
    const R* left;
    const R* right;
};

/* ---------------------------------------------------------------------------
 * Node value with Dirichlet extension. i in [0,nx+1], j in [0,ny+1].
 * For DPJB/DSSC/DODC/DEPT the boundary value is 0; for DMSA it comes from the
 * bottom/top/left/right arrays produced by dmsabc. The four corner entries are
 * reachable through two branches, but dmsabc assigns both from the same
 * (x,y) point, so the branch order below is immaterial.
 * ------------------------------------------------------------------------- */
template <int P, class R>
__device__ __forceinline__ R m2_val(const R* __restrict__ x,
                                    const M2Params<R>& p, int i, int j) {
    if (i >= 1 && i <= p.nx && j >= 1 && j <= p.ny)
        return x[(j - 1) * p.nx + (i - 1)];
    if (P == M2_DMSA) {
        if (j == 0)         return p.bottom[i];
        if (j == p.ny + 1)  return p.top[i];
        if (i == 0)         return p.left[j];
        return p.right[j];                       /* i == nx+1 */
    }
    return R(0);
}

/* DPJB: p(xi) = (1 + ecc*cos(xi))^3 */
template <class R>
__device__ __forceinline__ R m2_pjb_p(const M2Params<R>& p, R xi) {
    const R t = R(1) + p.ecc * cos(xi);
    return t * t * t;
}

/* DPJB element quadrature weight. `lower` selects the trule of the lower
 * (xi, xi+hx) or upper (xi, xi-hx) triangle; both weight p(xi) twice. */
template <class R>
__device__ __forceinline__ R m2_pjb_trule(const M2Params<R>& p, int a, bool lower) {
    const R xi  = R(a) * p.hx;
    const R xi2 = lower ? (xi + p.hx) : (xi - p.hx);
    return p.hxhy * (R(2) * m2_pjb_p(p, xi) + m2_pjb_p(p, xi2)) / R(6);
}

/* DODC piecewise potential psi (option 0) and psi' (option 1), from dodcps.f */
template <class R>
__device__ __forceinline__ R m2_odc_psi(const M2Params<R>& p, R t) {
    const R s = sqrt(t);
    if (s <= p.t1) return R(0.5) * p.mu2 * t;
    if (s <  p.t2) return p.mu2 * p.t1 * s - p.lambda * p.mu1;
    return R(0.5) * p.mu1 * t + p.lambda * (p.mu2 - p.mu1);
}
template <class R>
__device__ __forceinline__ R m2_odc_dpsi(const M2Params<R>& p, R t) {
    const R s = sqrt(t);
    if (s <= p.t1) return R(0.5) * p.mu2;
    if (s <  p.t2) return R(0.5) * p.mu2 * p.t1 / s;
    return R(0.5) * p.mu1;
}

/* ---------------------------------------------------------------------------
 * Element kernel of the common model.
 *   in : dvdx, dvdy and the element's three node values u_v,u_1,u_2
 *        (u_1 = vr/vl, u_2 = vt/vb), element column index a, lower flag
 *   out : fc = the element's contribution to f (already scaled)
 *         W  = S*W, the factor multiplying dvdx/hx and dvdy/hy in the gradient
 * ------------------------------------------------------------------------- */
template <int P, class R>
__device__ __forceinline__ void m2_elem(const M2Params<R>& p, int a, bool lower,
                                        R dvdx, R dvdy, R u_v, R u_1, R u_2,
                                        R& fc, R& W) {
    const R t = dvdx * dvdx + dvdy * dvdy;
    if (P == M2_DPJB) {
        const R tr = m2_pjb_trule(p, a, lower);
        W  = tr;                       /* S = 1: trule already carries hx*hy */
        fc = R(0.5) * tr * t;
    } else if (P == M2_DSSC) {
        W  = p.area;
        fc = p.area * (R(0.5) * t - p.lambda * (exp(u_v) + exp(u_1) + exp(u_2)) / R(3));
    } else if (P == M2_DEPT) {
        W  = p.area;
        fc = p.area * (R(0.5) * t - (p.cpar / R(3)) * (u_v + u_1 + u_2));
    } else if (P == M2_DMSA) {
        const R fl = sqrt(R(1) + t);
        W  = p.area / fl;
        fc = p.area * fl;
    } else { /* M2_DODC */
        W  = p.area * R(2) * m2_odc_dpsi(p, t);
        fc = p.area * m2_odc_psi(p, t);
    }
}

/* Per-node additive term contributed by EACH incident element (six per node).
 * DSSC: -area*lambda*exp(u)/3 ; DEPT: -area*c/3 ; otherwise 0. */
template <int P, class R>
__device__ __forceinline__ R m2_nodeterm(const M2Params<R>& p, R u) {
    if (P == M2_DSSC) return -p.area * p.lambda * exp(u) / R(3);
    if (P == M2_DEPT) return -p.area * (p.cpar / R(3));
    return R(0);
}

/* Terms of f/grad that are linear in a single node value and therefore live
 * outside the element loops. DPJB: -ecc*hx*hy*sin(i*hx)*x_k ; DODC: +hx*hy*x_k. */
template <int P, class R>
__device__ __forceinline__ R m2_nodelin_coef(const M2Params<R>& p, int i) {
    if (P == M2_DPJB) return -p.ehxhy * sin(R(i) * p.hx);
    if (P == M2_DODC) return p.hxhy;
    return R(0);
}

/* =========================================================================
 * Function-value kernel. One thread per element PAIR e = (a,b): it evaluates
 * the lower element L(a,b) and the upper element U(a+1,b+1), which together
 * enumerate every element exactly once. Node-linear terms are folded into the
 * same reduction. Accumulation is in double regardless of R so that summing
 * up to ~2M elements does not swamp the fp32 objective near convergence --
 * identical for every optimizer, so it biases none of them.
 * ======================================================================= */
template <int P, class R, int BLK>
__global__ void m2_f_kernel(const R* __restrict__ x, M2Params<R> p,
                            double* __restrict__ partial) {
    __shared__ double sdata[BLK];
    const int nex = p.nx + 1;
    const int nE  = nex * (p.ny + 1);
    const int tid = threadIdx.x;
    double acc = 0.0;

    for (int e = blockIdx.x * BLK + tid; e < nE; e += gridDim.x * BLK) {
        const int a = e % nex;
        const int b = e / nex;
        R fc, W;
        /* lower L(a,b) */
        {
            const R v  = m2_val<P, R>(x, p, a,     b);
            const R vr = m2_val<P, R>(x, p, a + 1, b);
            const R vt = m2_val<P, R>(x, p, a,     b + 1);
            m2_elem<P, R>(p, a, true, (vr - v) / p.hx, (vt - v) / p.hy, v, vr, vt, fc, W);
            acc += (double)fc;
        }
        /* upper U(a+1,b+1) */
        {
            const int au = a + 1, bu = b + 1;
            const R v  = m2_val<P, R>(x, p, au,     bu);
            const R vl = m2_val<P, R>(x, p, au - 1, bu);
            const R vb = m2_val<P, R>(x, p, au,     bu - 1);
            m2_elem<P, R>(p, au, false, (v - vl) / p.hx, (v - vb) / p.hy, v, vl, vb, fc, W);
            acc += (double)fc;
        }
    }
    /* node-linear part (DPJB, DODC) */
    if (P == M2_DPJB || P == M2_DODC) {
        for (int k = blockIdx.x * BLK + tid; k < p.n; k += gridDim.x * BLK) {
            const int i = k % p.nx + 1;
            acc += (double)m2_nodelin_coef<P, R>(p, i) * (double)x[k];
        }
    }

    sdata[tid] = acc;
    __syncthreads();
    for (int s = BLK >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = sdata[0];
}

/* Deterministic second stage: one block sums the per-block partials. */
template <int BLK>
__global__ void m2_f_finish(const double* __restrict__ partial, int nblk,
                            float* __restrict__ f_out, double* __restrict__ f_out_d) {
    __shared__ double sdata[BLK];
    const int tid = threadIdx.x;
    double acc = 0.0;
    for (int i = tid; i < nblk; i += BLK) acc += partial[i];
    sdata[tid] = acc;
    __syncthreads();
    for (int s = BLK >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        if (f_out)   *f_out   = (float)sdata[0];
        if (f_out_d) *f_out_d = sdata[0];
    }
}

/* =========================================================================
 * Gradient kernel — one thread per node, gathering the six incident elements.
 * ======================================================================= */
template <int P, class R>
__global__ void m2_g_kernel(const R* __restrict__ x, M2Params<R> p,
                            R* __restrict__ g) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= p.n) return;
    const int i = k % p.nx + 1;
    const int j = k / p.nx + 1;

    /* 7-point stencil */
    const R c   = m2_val<P, R>(x, p, i,     j);
    const R e_  = m2_val<P, R>(x, p, i + 1, j);
    const R w_  = m2_val<P, R>(x, p, i - 1, j);
    const R n_  = m2_val<P, R>(x, p, i,     j + 1);
    const R s_  = m2_val<P, R>(x, p, i,     j - 1);
    const R nw  = m2_val<P, R>(x, p, i - 1, j + 1);
    const R se  = m2_val<P, R>(x, p, i + 1, j - 1);

    R acc = R(0), fc, W;

    /* --- lower elements --- */
    /* L(i,j): node is v  ->  -gx - gy */
    {
        const R dvdx = (e_ - c) / p.hx, dvdy = (n_ - c) / p.hy;
        m2_elem<P, R>(p, i, true, dvdx, dvdy, c, e_, n_, fc, W);
        acc += -W * dvdx / p.hx - W * dvdy / p.hy;
    }
    /* L(i-1,j): node is vr  ->  +gx */
    {
        const R dvdx = (c - w_) / p.hx, dvdy = (nw - w_) / p.hy;
        m2_elem<P, R>(p, i - 1, true, dvdx, dvdy, w_, c, nw, fc, W);
        acc += W * dvdx / p.hx;
    }
    /* L(i,j-1): node is vt  ->  +gy */
    {
        const R dvdx = (se - s_) / p.hx, dvdy = (c - s_) / p.hy;
        m2_elem<P, R>(p, i, true, dvdx, dvdy, s_, se, c, fc, W);
        acc += W * dvdy / p.hy;
    }
    /* --- upper elements --- */
    /* U(i,j): node is v  ->  +gx + gy */
    {
        const R dvdx = (c - w_) / p.hx, dvdy = (c - s_) / p.hy;
        m2_elem<P, R>(p, i, false, dvdx, dvdy, c, w_, s_, fc, W);
        acc += W * dvdx / p.hx + W * dvdy / p.hy;
    }
    /* U(i,j+1): node is vb  ->  -gy */
    {
        const R dvdx = (n_ - nw) / p.hx, dvdy = (n_ - c) / p.hy;
        m2_elem<P, R>(p, i, false, dvdx, dvdy, n_, nw, c, fc, W);
        acc += -W * dvdy / p.hy;
    }
    /* U(i+1,j): node is vl  ->  -gx */
    {
        const R dvdx = (e_ - c) / p.hx, dvdy = (e_ - se) / p.hy;
        m2_elem<P, R>(p, i + 1, false, dvdx, dvdy, e_, c, se, fc, W);
        acc += -W * dvdx / p.hx;
    }

    /* six incident elements each contribute the node term */
    acc += R(6) * m2_nodeterm<P, R>(p, c);
    /* plus the node-linear part (DPJB, DODC) */
    acc += m2_nodelin_coef<P, R>(p, i);

    g[k] = acc;
}

/* =========================================================================
 * Standard starting points (task = 'XS' in the reference Fortran).
 * ======================================================================= */
template <int P, class R>
__global__ void m2_xs_kernel(R* __restrict__ x, M2Params<R> p) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= p.n) return;
    const int i = k % p.nx + 1;
    const int j = k / p.nx + 1;

    if (P == M2_DPJB) {
        x[k] = fmax(sin(R(i) * p.hx), R(0));
    } else if (P == M2_DSSC) {
        const R temp1 = p.lambda / (p.lambda + R(1));
        const R temp  = R(min(j, p.ny - j + 1)) * p.hy;
        x[k] = temp1 * sqrt(fmin(R(min(i, p.nx - i + 1)) * p.hx, temp));
    } else if (P == M2_DEPT) {
        const R temp = R(min(j, p.ny - j + 1)) * p.hy;
        x[k] = fmin(R(min(i, p.nx - i + 1)) * p.hx, temp);
    } else if (P == M2_DODC) {
        const R temp = R(min(j, p.ny - j + 1)) * p.hy;
        const R t    = fmin(R(min(i, p.nx - i + 1)) * p.hx, temp);
        x[k] = -t * t;
    } else { /* M2_DMSA */
        const R alphaj = R(j) * p.hy;
        const R betai  = R(i) * p.hx;
        const R yline  = alphaj * p.top[i] + (R(1) - alphaj) * p.bottom[i];
        const R xline  = betai * p.right[j] + (R(1) - betai) * p.left[j];
        x[k] = (yline + xline) / R(2);
    }
}

#endif /* MINPACK2_KERNELS_CUH */
