// bench_minpack2.cu -- per-iteration cost of flash_lbfgs::Solver on the
// MINPACK-2 problems.
//
//   bench_minpack2 [--iters 100] [--reps 5] [--sizes 64,128,256,512,1024] [--history 8]
//
// Every run takes exactly --iters L-BFGS iterations from the standard
// starting point (all stopping tolerances driven to zero), so the time
// measures the implementation, not a stopping rule. Wall clock around
// minimize() with the device idle on both sides; one discarded warm-up run,
// then the median of --reps. Solver construction (workspace allocation) is
// outside the timing; the objective's own cost is inside it.
#include <flash_lbfgs/flash_lbfgs.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "minpack2/minpack2.hpp"

using namespace flash_lbfgs;

namespace {

std::vector<int> parse_list(const char* s) {
    std::vector<int> v;
    for (const char* p = s; *p;) {
        v.push_back(std::atoi(p));
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
    }
    return v;
}

double time_run(minpack2::Problem<float>& p, Solver& solver, float* x, int iters, Result* out) {
    p.start(x, nullptr);
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    const Result r = solver.minimize([&](const float* xx, float* g, cudaStream_t s) {
        return p(xx, g, s);
    }, x);
    cudaDeviceSynchronize();
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    if (r.iterations != iters)
        std::fprintf(stderr, "warning: %s stopped after %d iterations (%s)\n", p.label().c_str(),
                     r.iterations, to_string(r.status));
    if (out) *out = r;
    return ms;
}

}  // namespace

int main(int argc, char** argv) {
    int iters = 100, reps = 5, history = 8;
    std::vector<int> sizes = {64, 128, 256, 512, 1024};
    for (int i = 1; i < argc; ++i) {
        auto next = [&]() { return (i + 1 < argc) ? argv[++i] : ""; };
        if (!std::strcmp(argv[i], "--iters")) iters = std::atoi(next());
        else if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(next());
        else if (!std::strcmp(argv[i], "--history")) history = std::atoi(next());
        else if (!std::strcmp(argv[i], "--sizes")) sizes = parse_list(next());
        else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("flash-lbfgs %s on %s, %d iterations, m = %d, median of %d\n\n", version(),
                prop.name, iters, history, reps);
    std::printf("%-5s %9s  %14s %14s  %8s\n", "prob", "n", "coop ms/iter", "fused ms/iter",
                "speedup");

    for (int nx : sizes) {
        std::vector<double> geo_c, geo_f;
        for (int k = 0; k < minpack2::kNumKinds; ++k) {
            minpack2::Problem<float> p((minpack2::Kind)k, nx, nx);
            float* x = nullptr;
            cudaMalloc(&x, (size_t)p.n() * sizeof(float));
            double per[2];
            for (int mode = 0; mode < 2; ++mode) {
                Options o;
                o.history = history;
                o.max_iterations = iters;
                o.gtol = -1.0f;          // never converge
                o.stall_patience = 0;    // never stall
                o.min_step = 0.0f;
                o.two_loop = mode == 0 ? TwoLoop::Cooperative : TwoLoop::Fused;
                Solver solver(p.n(), o);
                time_run(p, solver, x, iters, nullptr);   // warm-up
                std::vector<double> t;
                for (int r = 0; r < reps; ++r) t.push_back(time_run(p, solver, x, iters, nullptr));
                std::sort(t.begin(), t.end());
                per[mode] = t[t.size() / 2] / iters;
            }
            std::printf("%-5s %9d  %14.4f %14.4f  %7.2fx\n", minpack2::name((minpack2::Kind)k), p.n(),
                        per[0], per[1], per[1] / per[0]);
            cudaFree(x);
        }
        std::printf("\n");
    }
    return 0;
}
