// bench_plm.cu -- flash-lbfgs on the problem it was extracted for: massivora's
// plmDCA. One problem per alignment column r ("site"): minimise the L2-
// regularised negative pseudo-log-likelihood of column r given all others,
// n = q + N*q*q variables. The objective is massivora's batched one (pack ->
// GEMM 1 -> softmax residuals -> GEMM 2 -> unpack, fp16 operands), so the
// timings are those of the real workload: a bandwidth-bound L-BFGS next to a
// GEMM-bound objective.
//
//   bench_plm <instance.bin> [--slots S|auto] [--sites K] [--m M] [--maxit I]
//             [--gtol G] [--reps R] [--profile 0|1|2] [--l2 0|1] [--single]
//             [--dump out.bin]
//
//   instance.bin  int32 B, N, q | int8 MSA[B*N] | float32 W[B] (weights / Beff)
//   --slots auto  massivora's rule: 24, capped (for B < 5000) by how many
//                 search directions fit the persisting-L2 set-aside, min 8
//   --sites K     K evenly spaced sites instead of all N
//   --profile 1   synchronise around the objective and report its share
//   --profile 2   also around each of its five stages
//   --l2 1        pin the search directions in persisting L2, as massivora does
//   --gram 1      Options::direction = Direction::Gram
//   --interp 1    Options::interpolate = true
//   --restart 1   Options::restart_on_failure = true
//   --single      Solver, one site at a time, instead of BatchedSolver
//   --dump        per site: status, iterations, evaluations, f, |g|inf and the
//                 N Frobenius norms |J[r, i]|_F, for comparing two builds
#include <flash_lbfgs/flash_lbfgs.hpp>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace flash_lbfgs;
using Clock = std::chrono::steady_clock;

#define OK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)
#define BLAS_OK(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "%s: cuBLAS status %d (line %d)\n", #x, (int)s_, __LINE__); std::exit(1); } } while (0)

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
static int round_up(int v, int k) { return (v + k - 1) / k * k; }

// ------------------------------------------------------------------ kernels
constexpr int kThreads = 256;
constexpr int kVgradWarps = 8;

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
__device__ __forceinline__ float round_fp16(float v) { return __half2float(__float2half(v)); }

#define GRID_STRIDE(i, n) \
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += gridDim.x * blockDim.x)

__global__ void k_onehot(const signed char* __restrict__ MSA, __half* __restrict__ X,
                         int B, int N, int q, int K) {
    const long long total = (long long)B * K;
    const int Nq = N * q;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long long)gridDim.x * blockDim.x) {
        const int b = (int)(idx / K), k = (int)(idx - (long long)b * K);
        float v = 0.0f;
        if (k < Nq) {
            const int i = k / q;
            v = (MSA[(size_t)b * N + i] == k - i * q) ? 1.0f : 0.0f;
        }
        X[idx] = __float2half(v);
    }
}

/* Trial points, rounded to fp16, into the K-major JT; sum h^2, sum J^2 of the
 * rounded values into parts[3s + 1], parts[3s + 2]. */
__global__ void k_pack(Batch a, const float* __restrict__ xt, __half* __restrict__ JT,
                       float* __restrict__ h_eval, float* __restrict__ parts, int n, int q, int K) {
    __shared__ float tile[32][33];
    const int s = a.slot[blockIdx.y];
    const float* x = xt + (size_t)s * n;
    const int Nq = (n - q) / q;
    const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5, ny = blockDim.x >> 5;
    float hh = 0.0f, jj = 0.0f;
    for (int k0 = blockIdx.x * 32; k0 < Nq; k0 += gridDim.x * 32) {
        const int rows = min(32, Nq - k0);
        const float* src = x + q + (size_t)k0 * q;
        for (int t = threadIdx.x; t < rows * q; t += blockDim.x) {
            const float v = round_fp16(src[t]);
            tile[t / q][t % q] = v;
            jj += v * v;
        }
        __syncthreads();
        if (tx < rows)
            for (int c = ty; c < q; c += ny)
                JT[(size_t)(s * q + c) * K + k0 + tx] = __float2half(tile[tx][c]);
        __syncthreads();
    }
    if (blockIdx.x == 0 && threadIdx.x < q) {
        const float v = round_fp16(x[threadIdx.x]);
        h_eval[s * q + threadIdx.x] = v;
        hh = v * v;
    }
    hh = block_sum(hh);
    jj = block_sum(jj);
    if (threadIdx.x == 0) {
        atomicAdd(&parts[3 * s + 1], hh);
        atomicAdd(&parts[3 * s + 2], jj);
    }
}

/* One warp per (sequence, slot), lane = state: softmax over the q states of
 * the slot's site, residual into V, PLL into parts[3s], grad h into gh. */
__global__ void k_vgrad(Batch a, const int* __restrict__ site, const float* __restrict__ E,
                        const float* __restrict__ h_eval, const signed char* __restrict__ MSA,
                        const float* __restrict__ W, __half* __restrict__ V,
                        float* __restrict__ parts, float* __restrict__ gh, int B, int N, int q, int M) {
    const int s = a.slot[blockIdx.y], r = site[a.problem[blockIdx.y]];
    const int lane = threadIdx.x, wy = threadIdx.y;
    const bool live = lane < q;
    const int col = s * q + lane;
    const float hc = live ? h_eval[col] : 0.0f;

    float gacc = 0.0f, pacc = 0.0f;
    for (int b = blockIdx.x * blockDim.y + wy; b < B; b += gridDim.x * blockDim.y) {
        const float e    = live ? E[(size_t)b * M + col] + hc : -INFINITY;
        const float mx   = warp_max(e);
        const float se   = warp_sum(live ? expf(e - mx) : 0.0f);
        const float logZ = mx + logf(se);
        const int   sr   = MSA[(size_t)b * N + r];
        const float wb   = W[b];
        const float p    = live ? expf(e - logZ) : 0.0f;
        const float vg   = (lane == sr) ? wb * (1.0f - p) : -wb * p;
        if (live) V[(size_t)b * M + col] = __float2half(vg);
        gacc -= vg;
        pacc -= wb * (__shfl_sync(0xffffffffu, e, sr) - logZ);
    }

    __shared__ float sg[kVgradWarps][32];
    __shared__ float sp[kVgradWarps];
    sg[wy][lane] = gacc;
    if (lane == 0) sp[wy] = pacc;
    __syncthreads();
    if (wy == 0) {
        float t = 0.0f;
        for (int w = 0; w < blockDim.y; ++w) t += sg[w][lane];
        if (live) atomicAdd(&gh[col], t);
        if (lane == 0) {
            float u = 0.0f;
            for (int w = 0; w < blockDim.y; ++w) u += sp[w];
            atomicAdd(&parts[3 * s], u);
        }
    }
}

/* grad f into each slot's row of g: grad J = lambdaJ*J - G, grad h = gh +
 * 2*lambdaH*h, the self-coupling block i == r held at zero. */
__global__ void k_unpack(Batch a, const int* __restrict__ site, const float* __restrict__ G,
                         const float* __restrict__ x, const float* __restrict__ h_eval,
                         const float* __restrict__ gh, float* __restrict__ g, int n, int q, int M,
                         float lambdaH, float lambdaJ) {
    const int s = a.slot[blockIdx.y], r = site[a.problem[blockIdx.y]];
    const float* xt = x + (size_t)s * n;
    float* gt = g + (size_t)s * n;
    GRID_STRIDE(i, n) {
        if (i < q) {
            gt[i] = gh[s * q + i] + 2.0f * lambdaH * h_eval[s * q + i];
        } else {
            const int j = i - q, k = j / q;
            const size_t off = (size_t)k * M + s * q + (j - k * q);
            gt[i] = (k / q == r) ? 0.0f : lambdaJ * round_fp16(xt[i]) - G[off];
        }
    }
}

__global__ void k_f(Batch a, const float* __restrict__ parts, float* __restrict__ f,
                    float lambdaH, float lambdaJ) {
    if (threadIdx.x >= a.size) return;
    const int s = a.slot[threadIdx.x];
    const float* p = parts + 3 * s;
    f[s] = p[0] + (lambdaH * p[1] + 0.5f * lambdaJ * p[2]);
}

/* fn[problem, i] = |J[r, i]|_F: one warp per (entry, i). */
__global__ void k_fnorm(Batch a, const float* __restrict__ x, float* __restrict__ fn, int n, int N, int q) {
    const int s = a.slot[blockIdx.y];
    const float* J = x + (size_t)s * n + q;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int i = blockIdx.x * nw + w; i < N; i += gridDim.x * nw) {
        float acc = 0.0f;
        for (int t = lane; t < q * q; t += 32) {
            const float v = J[(size_t)i * q * q + t];
            acc += v * v;
        }
        acc = warp_sum(acc);
        if (lane == 0) fn[(size_t)a.problem[blockIdx.y] * N + i] = sqrtf(acc);
    }
}

// ---------------------------------------------------------------- objective
struct Plm : BatchObjective {
    int B = 0, N = 0, q = 0, n = 0, K = 0, M = 0, S = 0, num_sm = 1;
    float lambdaH = 0.01f, lambdaJ = 0.01f;
    cublasHandle_t handle = nullptr;
    signed char* MSA = nullptr;
    float* W = nullptr;
    __half *X = nullptr, *JT = nullptr, *V = nullptr;
    float *E = nullptr, *G = nullptr, *scratch = nullptr, *h_eval = nullptr, *parts = nullptr,
          *gh = nullptr, *fn = nullptr;
    int* d_site = nullptr;
    std::vector<Result> results;

    int profile = 0;
    double t_obj = 0.0, t_stage[5] = {0, 0, 0, 0, 0};
    long calls = 0;

    void setup(const std::vector<int8_t>& msa, const std::vector<float>& w, int B_, int N_, int q_,
               int S_, const std::vector<int>& sites) {
        B = B_; N = N_; q = q_; S = S_;
        n = q + N * q * q;
        K = round_up(N * q, 8);
        M = round_up(q * S, 8);
        int dev = 0;
        OK(cudaGetDevice(&dev));
        OK(cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, dev));
        BLAS_OK(cublasCreate(&handle));
        const size_t P = sites.size();
        OK(cudaMalloc(&MSA, (size_t)B * N));
        OK(cudaMalloc(&W, (size_t)B * 4));
        OK(cudaMalloc(&X, (size_t)B * K * 2));
        OK(cudaMalloc(&JT, (size_t)M * K * 2));
        OK(cudaMalloc(&V, (size_t)B * M * 2));
        OK(cudaMalloc(&E, (size_t)B * M * 4));
        OK(cudaMalloc(&G, (size_t)K * M * 4));
        OK(cudaMalloc(&scratch, (size_t)(3 * S + 2 * S * q) * 4));
        OK(cudaMalloc(&fn, P * N * 4));
        OK(cudaMalloc(&d_site, P * 4));
        parts = scratch; gh = parts + 3 * S; h_eval = gh + S * q;
        OK(cudaMemcpy(MSA, msa.data(), (size_t)B * N, cudaMemcpyHostToDevice));
        OK(cudaMemcpy(W, w.data(), (size_t)B * 4, cudaMemcpyHostToDevice));
        OK(cudaMemcpy(d_site, sites.data(), P * 4, cudaMemcpyHostToDevice));
        OK(cudaMemset(JT, 0, (size_t)M * K * 2));
        OK(cudaMemset(V, 0, (size_t)B * M * 2));
        const long long total = (long long)B * K;
        k_onehot<<<(int)std::min<long long>((total + 255) / 256, 65535LL * 16), 256>>>(MSA, X, B, N, q, K);
        OK(cudaDeviceSynchronize());
        results.assign(P, Result());
    }

    void reset() { t_obj = 0.0; calls = 0; for (double& t : t_stage) t = 0.0; }

    void stage(int i, Clock::time_point& t, cudaStream_t s) {
        if (profile < 2) return;
        OK(cudaStreamSynchronize(s));
        t_stage[i] += ms_since(t);
        t = Clock::now();
    }

    void evaluate(const Batch& b, const float* x, float* g, float* f, cudaStream_t stream) override {
        if (profile) OK(cudaStreamSynchronize(stream));
        const auto t0 = Clock::now();
        auto t = t0;
        const int Me = round_up(q * b.size, 8);
        const float one = 1.0f, zero = 0.0f;
        BLAS_OK(cublasSetStream(handle, stream));
        OK(cudaMemsetAsync(scratch, 0, (size_t)(3 * S + S * q) * 4, stream));
        const int pack_x = std::max(1, std::min((N * q + 31) / 32, (num_sm * 8) / b.size));
        k_pack<<<dim3(pack_x, b.size), kThreads, 0, stream>>>(b, x, JT, h_eval, parts, n, q, K);
        stage(0, t, stream);
        BLAS_OK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, Me, B, K, &one, JT, CUDA_R_16F, K,
                             X, CUDA_R_16F, K, &zero, E, CUDA_R_32F, M, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT));
        stage(1, t, stream);
        const int vgx = std::max(1, std::min((B + kVgradWarps - 1) / kVgradWarps, (num_sm * 16) / b.size));
        k_vgrad<<<dim3(vgx, b.size), dim3(32, kVgradWarps), 0, stream>>>(
            b, d_site, E, h_eval, MSA, W, V, parts, gh, B, N, q, M);
        stage(2, t, stream);
        BLAS_OK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T, Me, K, B, &one, V, CUDA_R_16F, M,
                             X, CUDA_R_16F, K, &zero, G, CUDA_R_32F, M, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT));
        stage(3, t, stream);
        const int ux = std::max(1, std::min((n + 1023) / 1024, (num_sm * 8) / b.size));
        k_unpack<<<dim3(ux, b.size), kThreads, 0, stream>>>(b, d_site, G, x, h_eval, gh, g, n, q, M,
                                                           lambdaH, lambdaJ);
        k_f<<<1, kMaxSlots, 0, stream>>>(b, parts, f, lambdaH, lambdaJ);
        stage(4, t, stream);
        ++calls;
        if (profile) {
            OK(cudaStreamSynchronize(stream));
            t_obj += ms_since(t0);
        }
    }

    void finalize(const Batch& b, const float* x, const Result* r, cudaStream_t stream) override {
        k_fnorm<<<dim3(std::max(1, std::min((N + 7) / 8, (num_sm * 8) / b.size)), b.size), kThreads, 0,
                  stream>>>(b, x, fn, n, N, q);
        for (int e = 0; e < b.size; ++e) results[b.problem[e]] = r[e];
    }
};

// --------------------------------------------------------------------- main
int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: bench_plm instance.bin [options]\n"); return 2; }
    std::string slots_arg = "auto", dump;
    int sites_k = 0, m = 8, maxit = 200, reps = 3, profile = 0, l2 = 1, gram = 0, interp = 0, restart = 0;
    float gtol = 1e-3f;
    bool single = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* { return i + 1 < argc ? argv[++i] : "0"; };
        if (a == "--slots") slots_arg = val();
        else if (a == "--sites") sites_k = std::atoi(val());
        else if (a == "--m") m = std::atoi(val());
        else if (a == "--maxit") maxit = std::atoi(val());
        else if (a == "--gtol") gtol = (float)std::atof(val());
        else if (a == "--reps") reps = std::atoi(val());
        else if (a == "--profile") profile = std::atoi(val());
        else if (a == "--l2") l2 = std::atoi(val());
        else if (a == "--dump") dump = val();
        else if (a == "--gram") gram = std::atoi(val());
        else if (a == "--interp") interp = std::atoi(val());
        else if (a == "--restart") restart = std::atoi(val());
        else if (a == "--single") single = true;
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }

    int hdr[3];
    FILE* fp = std::fopen(argv[1], "rb");
    if (!fp || std::fread(hdr, 4, 3, fp) != 3) { std::fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    const int B = hdr[0], N = hdr[1], q = hdr[2];
    std::vector<int8_t> msa((size_t)B * N);
    std::vector<float> w(B);
    if (std::fread(msa.data(), 1, msa.size(), fp) != msa.size() ||
        std::fread(w.data(), 4, B, fp) != (size_t)B) { std::fprintf(stderr, "short file\n"); return 1; }
    std::fclose(fp);

    const int n = q + N * q * q;
    cudaDeviceProp prop{};
    OK(cudaGetDeviceProperties(&prop, 0));
    int max_persist = 0, max_window = 0;
    cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, 0);
    cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxAccessPolicyWindowSize, 0);
    const size_t set_aside = (size_t)(0.8 * max_persist);

    int S;
    if (single) S = 1;
    else if (slots_arg == "auto") {
        S = std::min({24, N, (int)kMaxSlots});
        if (set_aside > 0 && B < 5000)
            S = std::min(S, std::max(8, (int)(set_aside / ((size_t)((n + 3) & ~3) * 4))));
    } else S = std::atoi(slots_arg.c_str());

    std::vector<int> sites;
    if (sites_k <= 0 || sites_k >= N) for (int r = 0; r < N; ++r) sites.push_back(r);
    else for (int p = 0; p < sites_k; ++p) sites.push_back((int)((long long)p * N / sites_k));
    const int P = (int)sites.size();

    std::printf("%s | flash-lbfgs %s | %s\n", prop.name, version(), argv[1]);
    std::printf("B %d N %d q %d n %d | sites %d slots %d m %d maxit %d gtol %g l2 %d gram %d interp %d restart %d %s\n", B, N, q, n, P,
                S, m, maxit, gtol, l2, gram, interp, restart, single ? "single" : "batched");

    cudaStream_t stream;
    OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Plm obj;
    obj.setup(msa, w, B, N, q, S, sites);

    Options o;
    o.history = m;
    o.max_iterations = maxit;
    o.gtol = gtol;
    o.direction = gram ? Direction::Gram : Direction::TwoLoop;
    o.interpolate = interp != 0;
    o.restart_on_failure = restart != 0;

    if (l2 && max_persist > 0) OK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, set_aside));

    std::vector<double> walls;
    BatchStats last;
    for (int rep = -1; rep < reps; ++rep) {          /* rep -1: warm-up, not reported */
        const int probs = rep < 0 ? std::min(P, S) : P;
        Options oo = o;
        if (rep < 0) oo.max_iterations = 3;
        obj.profile = rep < 0 ? 0 : profile;
        obj.reset();
        OK(cudaDeviceSynchronize());
        const auto t0 = Clock::now();
        BatchStats st;
        if (!single) {
            BatchedSolver solver(n, S, oo, stream);
            if (l2 && max_persist > 0) {
                cudaStreamAttrValue attr{};
                attr.accessPolicyWindow.base_ptr = solver.directions();
                attr.accessPolicyWindow.num_bytes =
                    std::min({solver.directions_bytes(), set_aside, (size_t)max_window});
                attr.accessPolicyWindow.hitRatio = 1.0f;
                attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
                attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
                OK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
            }
            st = solver.solve(obj, probs);
        } else {
            float *x, *f1, h_f;
            OK(cudaMalloc(&x, (size_t)n * 4));
            OK(cudaMalloc(&f1, 4));
            Solver solver(n, oo, stream);
            st.slots = 1;
            for (int p = 0; p < probs; ++p) {
                Batch b; b.n = n; b.size = 1; b.slot[0] = 0; b.problem[0] = p;
                OK(cudaMemsetAsync(x, 0, (size_t)n * 4, stream));
                const Result r = solver.minimize([&](const float* xx, float* g, cudaStream_t s) {
                    obj.evaluate(b, xx, g, f1, s);
                    OK(cudaMemcpyAsync(&h_f, f1, 4, cudaMemcpyDeviceToHost, s));
                    OK(cudaStreamSynchronize(s));
                    return h_f;
                }, x);
                obj.finalize(b, x, &r, stream);
                st.rounds += r.evaluations; st.evaluations += r.evaluations;
                st.iterations += r.iterations; st.f_sum += r.f;
                st.converged += r.status == Status::Converged;
                st.stalled += r.status == Status::Stalled;
                st.max_iterations += r.status == Status::MaxIterations;
                st.line_search_failed += r.status == Status::LineSearchFailed;
            }
            OK(cudaStreamSynchronize(stream));
            cudaFree(x); cudaFree(f1);
        }
        OK(cudaStreamSynchronize(stream));
        const double wall = ms_since(t0);
        if (rep < 0) continue;
        walls.push_back(wall);
        last = st;
        std::printf("rep %d: %9.1f ms | %7.2f sites/s | rounds %ld evals %ld iters %ld | %.3f ms/round | "
                    "conv %d stall %d maxit %d lsfail %d | f_sum %.6f",
                    rep, wall, 1e3 * probs / wall, st.rounds, st.evaluations, st.iterations,
                    wall / std::max(1L, st.rounds), st.converged, st.stalled, st.max_iterations,
                    st.line_search_failed, st.f_sum);
        if (profile) std::printf(" | objective %.1f ms (%.1f%%)", obj.t_obj, 100.0 * obj.t_obj / wall);
        if (profile >= 2)
            std::printf(" [pack %.1f gemm1 %.1f vgrad %.1f gemm2 %.1f unpack %.1f]", obj.t_stage[0],
                        obj.t_stage[1], obj.t_stage[2], obj.t_stage[3], obj.t_stage[4]);
        std::printf("\n");
        std::fflush(stdout);
    }
    std::sort(walls.begin(), walls.end());
    if (!walls.empty())
        std::printf("median %.1f ms | %.2f sites/s | evals/iter %.3f | iters/site %.1f\n",
                    walls[walls.size() / 2], 1e3 * P / walls[walls.size() / 2],
                    (double)last.evaluations / std::max(1L, last.iterations), (double)last.iterations / P);

    if (!dump.empty()) {
        std::vector<float> fn((size_t)P * N);
        OK(cudaMemcpy(fn.data(), obj.fn, fn.size() * 4, cudaMemcpyDeviceToHost));
        FILE* out = std::fopen(dump.c_str(), "wb");
        const int h[2] = {P, N};
        std::fwrite(h, 4, 2, out);
        for (int p = 0; p < P; ++p) {
            const Result& r = obj.results[p];
            const int ints[3] = {(int)r.status, r.iterations, r.evaluations};
            const float fl[2] = {r.f, r.grad_inf};
            std::fwrite(ints, 4, 3, out);
            std::fwrite(fl, 4, 2, out);
        }
        std::fwrite(fn.data(), 4, fn.size(), out);
        std::fclose(out);
    }
    return 0;
}
