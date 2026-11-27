// minpack2.cu -- host side of the MINPACK-2 problems (minpack2.hpp).
#include "minpack2.hpp"
#include "minpack2_kernels.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace minpack2 {

namespace {

constexpr int kBlk = 256;
constexpr int kMaxBlk = 1024;   /* fixed cap keeps the f reduction deterministic */

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("minpack2: ") + what + ": " + cudaGetErrorString(e));
}

/* dmsabc -- boundary data of the minimal-surface problem: Newton's method on
 * the same 2x2 system as the reference dmsabc.f, in double. */
void dmsabc_host(int nx, int ny, std::vector<double>& bottom, std::vector<double>& top,
                 std::vector<double>& left, std::vector<double>& right) {
    const double b = -0.5, t = 0.5, l = -0.5, r = 0.5;
    const double tol = 1e-10;
    const int maxit = 5;
    const double hx = (r - l) / (double)(nx + 1);
    const double hy = (t - b) / (double)(ny + 1);

    bottom.assign(nx + 2, 0.0);
    top.assign(nx + 2, 0.0);
    left.assign(ny + 2, 0.0);
    right.assign(ny + 2, 0.0);

    for (int j = 1; j <= 4; ++j) {
        double yt, xt;
        int limit;
        if (j == 1)      { yt = b; xt = l; limit = nx + 2; }
        else if (j == 2) { yt = t; xt = l; limit = nx + 2; }
        else if (j == 3) { yt = b; xt = l; limit = ny + 2; }
        else             { yt = b; xt = r; limit = ny + 2; }

        for (int i = 1; i <= limit; ++i) {
            double u1 = xt, u2 = -yt;
            for (int k = 0; k < maxit; ++k) {
                const double nf1 = u1 + u1 * u2 * u2 - u1 * u1 * u1 / 3.0 - xt;
                const double nf2 = -u2 - u1 * u1 * u2 + u2 * u2 * u2 / 3.0 - yt;
                if (std::sqrt(nf1 * nf1 + nf2 * nf2) <= tol) break;
                const double j11 = 1.0 + u2 * u2 - u1 * u1;
                const double j12 = 2.0 * u1 * u2;
                const double j21 = -2.0 * u1 * u2;
                const double j22 = -1.0 - u1 * u1 + u2 * u2;
                const double det = j11 * j22 - j12 * j21;
                u1 -= (j22 * nf1 - j12 * nf2) / det;
                u2 -= (j11 * nf2 - j21 * nf1) / det;
            }
            const double val = u1 * u1 - u2 * u2;
            if (j == 1)      { bottom[i - 1] = val; xt += hx; }
            else if (j == 2) { top[i - 1]    = val; xt += hx; }
            else if (j == 3) { left[i - 1]   = val; yt += hy; }
            else             { right[i - 1]  = val; yt += hy; }
        }
    }
}

template <class R>
void fill_params(M2Params<R>& p, Kind kind, int nx, int ny, double param) {
    std::memset(&p, 0, sizeof(p));
    p.nx = nx; p.ny = ny; p.n = nx * ny;

    if (kind == DPJB) {
        /* domain (0, 2 pi) x (0, 2 b), b = 10 */
        const double pi = 4.0 * std::atan(1.0);
        p.ecc  = (R)param;
        p.bdom = (R)10.0;
        p.hx   = (R)(2.0 * pi / (double)(nx + 1));
        p.hy   = (R)(2.0 * (double)p.bdom / (double)(ny + 1));
        p.hxhy = p.hx * p.hy;
        p.area = (R)0.5 * p.hxhy;
        p.ehxhy = p.ecc * p.hxhy;
    } else {
        p.hx   = (R)(1.0 / (double)(nx + 1));
        p.hy   = (R)(1.0 / (double)(ny + 1));
        p.hxhy = p.hx * p.hy;
        p.area = (R)0.5 * p.hxhy;
    }

    if (kind == DSSC) p.lambda = (R)param;
    if (kind == DEPT) p.cpar   = (R)param;
    if (kind == DODC) {
        p.lambda = (R)param;
        p.mu1 = (R)1.0; p.mu2 = (R)2.0;
        p.t1 = (R)std::sqrt(2.0 * (double)p.lambda * (double)p.mu1 / (double)p.mu2);
        p.t2 = (R)std::sqrt(2.0 * (double)p.lambda * (double)p.mu2 / (double)p.mu1);
    }
}

/* dispatch on the problem kind: the kernels are templated on it */
#define M2_DISPATCH(KIND, FN, ...)                       \
    switch (KIND) {                                      \
        case DPJB: FN<M2_DPJB>(__VA_ARGS__); break;      \
        case DSSC: FN<M2_DSSC>(__VA_ARGS__); break;      \
        case DMSA: FN<M2_DMSA>(__VA_ARGS__); break;      \
        case DODC: FN<M2_DODC>(__VA_ARGS__); break;      \
        default:   FN<M2_DEPT>(__VA_ARGS__); break;      \
    }

template <int P, class R>
void launch_f(const M2Params<R>& p, int nblk_f, double* partial, const R* x, float* f,
              double* fd, cudaStream_t s) {
    m2_f_kernel<P, R, kBlk><<<nblk_f, kBlk, 0, s>>>(x, p, partial);
    m2_f_finish<kBlk><<<1, kBlk, 0, s>>>(partial, nblk_f, f, fd);
}
template <int P, class R>
void launch_g(const M2Params<R>& p, int nblk_n, const R* x, R* g, cudaStream_t s) {
    m2_g_kernel<P, R><<<nblk_n, kBlk, 0, s>>>(x, p, g);
}
template <int P, class R>
void launch_xs(const M2Params<R>& p, int nblk_n, R* x, cudaStream_t s) {
    m2_xs_kernel<P, R><<<nblk_n, kBlk, 0, s>>>(x, p);
}

}  // namespace

const char* name(Kind kind) {
    switch (kind) {
        case DPJB: return "DPJB";
        case DSSC: return "DSSC";
        case DMSA: return "DMSA";
        case DODC: return "DODC";
        case DEPT: return "DEPT";
    }
    return "?";
}

double reference_parameter(Kind kind) {
    switch (kind) {
        case DPJB: return 0.1;
        case DSSC: return 5.0;
        case DODC: return 0.008;
        case DEPT: return 5.0;
        default:   return 0.0;
    }
}

template <class R>
struct Problem<R>::Data {
    M2Params<R> p;
    R*      bnd = nullptr;       /* DMSA boundary data, bottom|top|left|right */
    double* partial = nullptr;   /* per-block f partials                      */
    float*  f_scratch = nullptr; /* operator()'s f                            */
    float*  h_f = nullptr;       /* pinned                                    */
    int     nblk_f = 1, nblk_n = 1;
};

template <class R>
Problem<R>::Problem(Kind kind, int nx, int ny, double param)
    : kind_(kind), nx_(nx), ny_(ny),
      param_(std::isnan(param) ? reference_parameter(kind) : param), d_(new Data) {
    if (nx < 1 || ny < 1) throw std::invalid_argument("minpack2: nx, ny must be >= 1");
    fill_params<R>(d_->p, kind, nx, ny, param_);
    if (kind == DMSA) {
        std::vector<double> bo, to, le, ri;
        dmsabc_host(nx, ny, bo, to, le, ri);
        std::vector<R> flat;
        for (auto* v : {&bo, &to, &le, &ri})
            for (double x : *v) flat.push_back((R)x);
        check(cudaMalloc(&d_->bnd, flat.size() * sizeof(R)), "cudaMalloc");
        check(cudaMemcpy(d_->bnd, flat.data(), flat.size() * sizeof(R), cudaMemcpyHostToDevice),
              "cudaMemcpy");
        d_->p.bottom = d_->bnd;
        d_->p.top    = d_->bnd + bo.size();
        d_->p.left   = d_->bnd + bo.size() + to.size();
        d_->p.right  = d_->bnd + bo.size() + to.size() + le.size();
    }
    const int nE = (nx + 1) * (ny + 1);
    d_->nblk_f = std::min(std::max(1, (nE + kBlk - 1) / kBlk), kMaxBlk);
    d_->nblk_n = (nx * ny + kBlk - 1) / kBlk;
    check(cudaMalloc(&d_->partial, (size_t)d_->nblk_f * sizeof(double)), "cudaMalloc");
    check(cudaMalloc(&d_->f_scratch, sizeof(float)), "cudaMalloc");
    check(cudaHostAlloc(&d_->h_f, sizeof(float), cudaHostAllocDefault), "cudaHostAlloc");
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");   // the boundary upload has landed
}

template <class R>
Problem<R>::~Problem() {
    if (!d_) return;
    cudaDeviceSynchronize();
    if (d_->bnd) cudaFree(d_->bnd);
    cudaFree(d_->partial);
    cudaFree(d_->f_scratch);
    cudaFreeHost(d_->h_f);
    delete d_;
}

template <class R>
Problem<R>::Problem(Problem&& o) noexcept
    : kind_(o.kind_), nx_(o.nx_), ny_(o.ny_), param_(o.param_), d_(o.d_) {
    o.d_ = nullptr;
}

template <class R>
std::string Problem<R>::label() const {
    char b[64];
    std::snprintf(b, sizeof b, "%s(%g) %dx%d", name(kind_), param_, nx_, ny_);
    return b;
}

template <class R>
void Problem<R>::start(R* d_x, cudaStream_t s) const {
    M2_DISPATCH(kind_, launch_xs, d_->p, d_->nblk_n, d_x, s);
}

template <class R>
void Problem<R>::fg(const R* d_x, float* d_f, R* d_g, cudaStream_t s) const {
    if (d_f) { M2_DISPATCH(kind_, launch_f, d_->p, d_->nblk_f, d_->partial, d_x, d_f,
                           (double*)nullptr, s); }
    if (d_g) { M2_DISPATCH(kind_, launch_g, d_->p, d_->nblk_n, d_x, d_g, s); }
}

template <class R>
void Problem<R>::fg(const R* d_x, double* d_f, R* d_g, cudaStream_t s) const {
    if (d_f) { M2_DISPATCH(kind_, launch_f, d_->p, d_->nblk_f, d_->partial, d_x,
                           (float*)nullptr, d_f, s); }
    if (d_g) { M2_DISPATCH(kind_, launch_g, d_->p, d_->nblk_n, d_x, d_g, s); }
}

template <class R>
R Problem<R>::operator()(const R* d_x, R* d_g, cudaStream_t s) const {
    if (d_g) { M2_DISPATCH(kind_, launch_g, d_->p, d_->nblk_n, d_x, d_g, s); }
    fg(d_x, d_->f_scratch, nullptr, s);
    check(cudaMemcpyAsync(d_->h_f, d_->f_scratch, sizeof(float), cudaMemcpyDeviceToHost, s),
          "cudaMemcpyAsync");
    check(cudaStreamSynchronize(s), "cudaStreamSynchronize");
    return (R)*d_->h_f;
}

template class Problem<float>;
template class Problem<double>;

}  // namespace minpack2
