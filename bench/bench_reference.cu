// bench_reference.cu -- the speed of flash-lbfgs against the code it was
// extracted from (tests/reference/): same process, same MINPACK-2 objective,
// runs interleaved, medians. The speed counterpart of test_reference.
//
//   bench_reference [reps=7] [all|single|batched|large]
//
//   single   ref::LBFGS_Unconstrained vs Solver, both two-loop variants:
//            100 iterations from the standard start with every stopping rule
//            off, timed from construction to destruction (massivora builds a
//            solver per site), n = 64^2 .. 1024^2
//   batched  the original batched loop vs BatchedSolver: 15 MINPACK-2
//            problems, default stopping rules, n = 16^2 .. 128^2, 4/8/15 slots
//   large    the same at n = 512^2 and 1024^2, 8 slots
//
// Run it on an idle GPU. A warming GPU slows down as it runs, so every case
// alternates which implementation runs first.
#include <flash_lbfgs/flash_lbfgs.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

#include "check.hpp"
#include "minpack2/minpack2.hpp"
#include "problems.cuh"
#include "reference/batched_ref.cuh"
#include "reference/lbfgs_unconstrained_ref.cuh"

using namespace flash_lbfgs;
using namespace testing;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ---------------------------------------------------------------- single
struct SingleRun { double ms; int iters; };

static SingleRun run_ref(minpack2::Problem<float>& p, float* x, const std::vector<float>& x0,
                         float* grad, cublasHandle_t h, cudaStream_t s, bool fused, int iters) {
    CUDA_OK(cudaMemcpy(x, x0.data(), x0.size() * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaDeviceSynchronize());
    const auto t0 = Clock::now();
    int it;
    {
        ref::LBFGS_Unconstrained lb(x, [&](const float* xx, float* g, cudaStream_t st) { return p(xx, g, st); },
                                    grad, h, p.n(), 8, 0.0f, -1.0f, 0.0f, iters, s);
        lb.force_fused = fused;
        it = lb.optimize().first;
    }
    CUDA_OK(cudaDeviceSynchronize());
    return {ms_since(t0), it};
}

static SingleRun run_lib(minpack2::Problem<float>& p, float* x, const std::vector<float>& x0,
                         cublasHandle_t h, cudaStream_t s, bool fused, int iters) {
    CUDA_OK(cudaMemcpy(x, x0.data(), x0.size() * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaDeviceSynchronize());
    Options o;
    o.max_iterations = iters;
    o.gtol = -1.0f;     // never converge
    o.ftol = 0.0f;      // as the reference run: stall only on an exactly flat f
    o.min_step = 0.0f;
    o.two_loop = fused ? TwoLoop::Fused : TwoLoop::Cooperative;
    const auto t0 = Clock::now();
    int it;
    {
        Solver solver(p.n(), o, s, h);
        it = solver.minimize([&](const float* xx, float* g, cudaStream_t st) { return p(xx, g, st); }, x).iterations;
    }
    CUDA_OK(cudaDeviceSynchronize());
    return {ms_since(t0), it};
}

static void bench_single(int reps, int iters) {
    cudaStream_t s;
    CUDA_OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cublasHandle_t h;
    cublasCreate(&h);
    std::printf("single problem: %d iterations, ms per iteration (median of %d); lib/ref is the\n"
                "median ratio of paired runs, adjacent in time, so slow drift cancels\n", iters, reps);
    std::printf("%-5s %8s | %9s %9s %7s | %9s %9s %7s\n", "prob", "n", "ref coop", "lib coop", "lib/ref",
                "ref fused", "lib fused", "lib/ref");
    for (int nx : {64, 128, 256, 512, 1024}) {
        double gm[4] = {0, 0, 0, 0}, gr[2] = {0, 0};
        for (int k = 0; k < minpack2::kNumKinds; ++k) {
            minpack2::Problem<float> p((minpack2::Kind)k, nx, nx);
            DeviceVec<float> x(p.n()), grad(p.n());
            p.start(x.get(), nullptr);
            const std::vector<float> x0 = x.download();
            double med[4], ratio[2];
            for (int mode = 0; mode < 2; ++mode) {
                const bool fused = mode == 1;
                run_ref(p, x.get(), x0, grad.get(), h, s, fused, iters);   // warm-up
                run_lib(p, x.get(), x0, h, s, fused, iters);
                std::vector<double> tr, tl, rt;
                for (int r = 0; r < reps; ++r) {
                    // alternate which runs first, so a warming GPU favours neither
                    SingleRun a, b;
                    if (r % 2 == 0) {
                        a = run_ref(p, x.get(), x0, grad.get(), h, s, fused, iters);
                        b = run_lib(p, x.get(), x0, h, s, fused, iters);
                    } else {
                        b = run_lib(p, x.get(), x0, h, s, fused, iters);
                        a = run_ref(p, x.get(), x0, grad.get(), h, s, fused, iters);
                    }
                    if (a.iters != iters || b.iters != iters)
                        std::printf("  (%s stopped early: ref %d, lib %d)\n", p.label().c_str(), a.iters, b.iters);
                    tr.push_back(a.ms / a.iters);
                    tl.push_back(b.ms / b.iters);
                    rt.push_back(tl.back() / tr.back());   // the two runs of one pair, adjacent in time
                }
                med[2 * mode] = median(tr);
                med[2 * mode + 1] = median(tl);
                ratio[mode] = median(rt);
            }
            for (int i = 0; i < 4; ++i) gm[i] += std::log(med[i]);
            gr[0] += std::log(ratio[0]);
            gr[1] += std::log(ratio[1]);
            std::printf("%-5s %8d | %9.4f %9.4f %6.3fx | %9.4f %9.4f %6.3fx\n",
                        minpack2::name((minpack2::Kind)k), p.n(), med[0], med[1], ratio[0],
                        med[2], med[3], ratio[1]);
        }
        for (double& v : gm) v = std::exp(v / minpack2::kNumKinds);
        for (double& v : gr) v = std::exp(v / minpack2::kNumKinds);
        std::printf("%-5s %8d | %9.4f %9.4f %6.3fx | %9.4f %9.4f %6.3fx\n\n", "geo", nx * nx, gm[0], gm[1],
                    gr[0], gm[2], gm[3], gr[1]);
    }
    cublasDestroy(h);
    cudaStreamDestroy(s);
}

// ---------------------------------------------------------------- batched
static std::vector<minpack2::Problem<float>> problem_set(int nx) {
    using namespace minpack2;
    std::vector<Problem<float>> v;
    const std::pair<Kind, double> set[] = {
        {DPJB, 0.1}, {DSSC, 1.0}, {DMSA, NAN}, {DODC, 0.005}, {DEPT, 2.0}, {DPJB, 0.2},
        {DSSC, 3.0}, {DODC, 0.008}, {DEPT, 5.0}, {DPJB, 0.3}, {DSSC, 5.0}, {DODC, 0.01},
        {DEPT, 10.0}, {DSSC, 6.0}, {DEPT, 1.0}};
    for (auto& kp : set) v.emplace_back(kp.first, nx, nx, kp.second);
    return v;
}

struct BatchTiming { double ms; long rounds, iterations; };

static BatchTiming batched_ref(std::vector<minpack2::Problem<float>>& probs, int S, int maxeval,
                               cudaStream_t s, float* h_scr) {
    namespace rb = ref::batched::detail;
    const int n = probs[0].n();
    int dev = 0, sm = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
    rb::Solver sv;
    sv.stream = s; sv.num_sm = sm; sv.B = 0; sv.N = (int)probs.size(); sv.q = 0;
    sv.maxeval = maxeval; sv.S = S; sv.n = n;
    const size_t Sn = (size_t)S * n;
    DeviceVec<float> x(Sn), xt(Sn), g(Sn), gt(Sn), dir(Sn), sb(Sn * sv.m), yb(Sn * sv.m),
        rho((size_t)S * sv.m), gamma(S), scratch(sv.scratch_floats()), scr((size_t)S * sv.scr_width());
    sv.x = x.get(); sv.xt = xt.get(); sv.g = g.get(); sv.gt = gt.get(); sv.dir = dir.get();
    sv.sbuf = sb.get(); sv.ybuf = yb.get(); sv.rho = rho.get(); sv.gamma = gamma.get();
    sv.scratch = scratch.get(); sv.scr = scr.get();
    sv.parts = sv.scratch; sv.gh = sv.parts + 3 * S; sv.acc = sv.gh;
    sv.h_scr = h_scr;
    sv.eval_fn = [&](const rb::SlotArgs& ev, const float* xx, float* gg, float* parts, cudaStream_t st) {
        for (int e = 0; e < ev.n; ++e) {
            const size_t off = (size_t)ev.slot[e] * n;
            probs[ev.site[e]].fg(xx + off, parts + 3 * ev.slot[e], gg + off, st);
        }
    };
    sv.load_fn = [&](const rb::SlotArgs& la, float* xx, float* xxt, cudaStream_t st) {
        for (int e = 0; e < la.n; ++e) {
            probs[la.site[e]].start(xx + (size_t)la.slot[e] * n, st);
            probs[la.site[e]].start(xxt + (size_t)la.slot[e] * n, st);
        }
    };
    sv.store_fn = [&](const rb::SlotArgs&, const float*, cudaStream_t) {};
    CUDA_OK(cudaDeviceSynchronize());
    const auto t0 = Clock::now();
    sv.optimize();
    CUDA_OK(cudaStreamSynchronize(s));
    return {ms_since(t0), sv.tally.rounds, sv.tally.iterations};
}

struct LibBatch : BatchObjective {
    std::vector<minpack2::Problem<float>>& probs;
    int n;
    explicit LibBatch(std::vector<minpack2::Problem<float>>& p) : probs(p), n(p[0].n()) {}
    void initialize(const Batch& b, float* xx, cudaStream_t s) override {
        for (int e = 0; e < b.size; ++e) probs[b.problem[e]].start(xx + (size_t)b.slot[e] * n, s);
    }
    void evaluate(const Batch& b, const float* xx, float* g, float* f, cudaStream_t s) override {
        for (int e = 0; e < b.size; ++e) {
            const size_t off = (size_t)b.slot[e] * n;
            probs[b.problem[e]].fg(xx + off, f + b.slot[e], g + off, s);
        }
    }
    void finalize(const Batch&, const float*, const Result*, cudaStream_t) override {}
};

static BatchTiming batched_lib(std::vector<minpack2::Problem<float>>& probs, int S, int maxeval,
                               cudaStream_t s, void* ws, size_t ws_bytes, void* hs, size_t hs_bytes) {
    LibBatch obj(probs);
    Options o;
    o.max_iterations = maxeval;
    CUDA_OK(cudaDeviceSynchronize());
    const auto t0 = Clock::now();
    BatchStats st;
    {
        BatchedSolver solver(probs[0].n(), S, o, s, ws, ws_bytes, hs, hs_bytes);
        st = solver.solve(obj, (int)probs.size());
    }
    CUDA_OK(cudaStreamSynchronize(s));
    return {ms_since(t0), st.rounds, st.iterations};
}

static void bench_batched(int reps, std::vector<int> sizes, std::vector<int> slot_counts, int maxeval) {
    cudaStream_t s;
    CUDA_OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::printf("batched: 15 MINPACK-2 problems, default stopping rules "
                "(median of %d, interleaved)\n", reps);
    std::printf("maxeval %d\n", maxeval);
    std::printf("%6s %5s | %9s %9s %7s | %12s %12s %7s | %s\n", "n", "slots", "ref ms", "lib ms",
                "lib/ref", "ref us/round", "lib us/round", "lib/ref", "rounds ref/lib");
    for (int nx : sizes) {
        for (int S : slot_counts) {
            auto probs = problem_set(nx);
            const int n = probs[0].n();
            float* h_scr = nullptr;
            CUDA_OK(cudaHostAlloc(&h_scr, (size_t)S * 32 * sizeof(float), cudaHostAllocDefault));
            Options o;
            const size_t wsb = BatchedSolver::workspace_bytes(n, S, o);
            const size_t hsb = BatchedSolver::host_workspace_bytes(S, o);
            DeviceVec<char> ws(wsb);
            float* hs = nullptr;
            CUDA_OK(cudaHostAlloc(&hs, hsb, cudaHostAllocDefault));
            batched_ref(probs, S, maxeval, s, h_scr);                       // warm-up
            batched_lib(probs, S, maxeval, s, ws.get(), wsb, hs, hsb);
            std::vector<double> tr, tl, rr, rl, pt, pr;
            long rounds_r = 0, rounds_l = 0;
            for (int r = 0; r < reps; ++r) {
                // alternate which runs first, so a warming GPU favours neither
                BatchTiming a, b;
                if (r % 2 == 0) {
                    a = batched_ref(probs, S, maxeval, s, h_scr);
                    b = batched_lib(probs, S, maxeval, s, ws.get(), wsb, hs, hsb);
                } else {
                    b = batched_lib(probs, S, maxeval, s, ws.get(), wsb, hs, hsb);
                    a = batched_ref(probs, S, maxeval, s, h_scr);
                }
                tr.push_back(a.ms); tl.push_back(b.ms);
                rr.push_back(1e3 * a.ms / a.rounds); rl.push_back(1e3 * b.ms / b.rounds);
                pt.push_back(b.ms / a.ms);
                pr.push_back(rl.back() / rr.back());
                rounds_r = a.rounds; rounds_l = b.rounds;
            }
            const double mr = median(tr), ml = median(tl), ur = median(rr), ul = median(rl);
            std::printf("%6d %5d | %9.2f %9.2f %6.3fx | %12.1f %12.1f %6.3fx | %ld/%ld\n", n, S, mr, ml,
                        median(pt), ur, ul, median(pr), rounds_r, rounds_l);
            cudaFreeHost(h_scr);
            cudaFreeHost(hs);
        }
    }
    cudaStreamDestroy(s);
}

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 7;
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("%s, flash-lbfgs %s\n\n", prop.name, version());
    const std::string mode = argc > 2 ? argv[2] : "all";
    if (mode == "all" || mode == "single") bench_single(reps, 100);
    if (mode == "all" || mode == "batched") bench_batched(reps, {16, 32, 64, 128}, {4, 8, 15}, 300);
    if (mode == "large") bench_batched(reps, {512, 1024}, {8}, 150);
    return 0;
}
