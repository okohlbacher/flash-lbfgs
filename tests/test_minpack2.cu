// test_minpack2.cu -- Solver on the MINPACK-2 test problems: every problem, at
// every size, must reach its float64 reference minimum (computed by SciPy's
// L-BFGS-B on the reference Fortran, tests/minpack2/reference_values.hpp) to
// within single-precision accuracy.
#include <flash_lbfgs/flash_lbfgs.hpp>

#include <cstdio>
#include <cstring>

#include "check.hpp"
#include "minpack2/minpack2.hpp"
#include "minpack2/reference_values.hpp"
#include "problems.cuh"

using namespace flash_lbfgs;
using testing::DeviceVec;

namespace {

const minpack2::ReferenceMinimum& reference(minpack2::Kind k, int nx) {
    for (const auto& r : minpack2::kReferenceMinima)
        if (std::strcmp(r.kind, minpack2::name(k)) == 0 && r.nx == nx) return r;
    throw std::runtime_error("no reference minimum");
}

// |f - f*| <= kRelTol * max(|f*|, 0.1): five to six significant digits, which
// is what a float32 objective supports (its own rounding is ~6e-8 relative,
// and a run stops where f no longer decreases measurably).
constexpr double kRelTol = 1e-5;

void solve_all(int nx, TwoLoop mode) {
    std::printf("    %-5s %7s %6s %6s %-18s %16s %16s %9s %9s\n", "prob", "n", "iters", "evals",
                "status", "f", "f*", "rel.err", "|g|inf");
    for (int k = 0; k < minpack2::kNumKinds; ++k) {
        const auto kind = (minpack2::Kind)k;
        minpack2::Problem<float> p(kind, nx, nx);
        DeviceVec<float> x(p.n()), g(p.n());
        p.start(x.get(), nullptr);
        float g0 = 0;
        {
            p(x.get(), g.get(), nullptr);
            g0 = (float)testing::max_abs(g.download());
        }

        Options o;
        o.gtol = 1e-6f;            // below the float32 floor: runs end on the noise nets
        o.max_iterations = 20000;
        o.two_loop = mode;
        Solver solver(p.n(), o);
        const Result r = solver.minimize(
            [&](const float* xx, float* gg, cudaStream_t s) { return p(xx, gg, s); }, x.get());

        const auto& ref = reference(kind, nx);
        const double scale = std::max(std::fabs(ref.f), 0.1);
        const double rel = std::fabs((double)r.f - ref.f) / scale;
        std::printf("    %-5s %7d %6d %6d %-18s %16.9g %16.9g %9.2e %9.2e\n",
                    minpack2::name(kind), p.n(), r.iterations, r.evaluations,
                    to_string(r.status), r.f, ref.f, rel, r.grad_inf);
        CHECK_MSG(r.status != Status::MaxIterations, minpack2::name(kind) << " hit the cap");
        CHECK_MSG(rel <= kRelTol, minpack2::name(kind) << " " << nx << "x" << nx
                                  << ": relative error " << rel);
        // the run got down to the float32 noise floor of these problems, where
        // |g|inf sits between ~2e-6 and ~6e-5 (from 2e-3 .. 1 at the start)
        CHECK_MSG(r.grad_inf <= 1e-4f && r.grad_inf < g0,
                  minpack2::name(kind) << ": |g|inf " << r.grad_inf << " from " << g0);
        // and the Result describes the returned x
        const float f_at_x = p(x.get(), g.get(), nullptr);
        CHECK_EQ(r.f, f_at_x);
    }
}

}  // namespace

TEST(minpack2_32x32)          { solve_all(32, TwoLoop::Auto); }
TEST(minpack2_64x64)          { solve_all(64, TwoLoop::Auto); }
TEST(minpack2_128x128)        { solve_all(128, TwoLoop::Auto); }
TEST(minpack2_256x256)        { solve_all(256, TwoLoop::Auto); }
TEST(minpack2_64x64_fused)    { solve_all(64, TwoLoop::Fused); }
TEST(minpack2_256x256_fused)  { solve_all(256, TwoLoop::Fused); }

TEST(minpack2_starting_points_and_gradients) {
    // The CUDA problems against values that are easy to derive by hand: at the
    // standard start DEPT's x is the distance to the boundary, DODC's its
    // negated square; and a central-difference check of every gradient.
    for (int k = 0; k < minpack2::kNumKinds; ++k) {
        minpack2::Problem<double> p((minpack2::Kind)k, 13, 9);
        DeviceVec<double> x(p.n()), g(p.n()), f(1);
        p.start(x.get(), nullptr);
        std::vector<double> xs = x.download();
        if (k == minpack2::DEPT || k == minpack2::DODC) {
            for (int j = 1; j <= 9; ++j)
                for (int i = 1; i <= 13; ++i) {
                    const double d = std::min(std::min(i, 13 - i + 1) / 14.0,
                                              std::min(j, 9 - j + 1) / 10.0);
                    const double want = (k == minpack2::DEPT) ? d : -d * d;
                    CHECK_NEAR(xs[(j - 1) * 13 + (i - 1)], want, 1e-15);
                }
        }
        p.fg(x.get(), f.get(), g.get(), nullptr);
        const std::vector<double> gx = g.download();
        double worst = 0, gscale = 1e-300;
        for (double v : gx) gscale = std::max(gscale, std::fabs(v));
        const double h = 1e-6;
        for (int t = 0; t < 20; ++t) {
            const int idx = (t * 37) % p.n();
            std::vector<double> xp = xs;
            xp[idx] += h;
            x.upload(xp);
            p.fg(x.get(), f.get(), nullptr, nullptr);
            const double fp = f.download()[0];
            xp[idx] = xs[idx] - h;
            x.upload(xp);
            p.fg(x.get(), f.get(), nullptr, nullptr);
            const double fm = f.download()[0];
            worst = std::max(worst, std::fabs((fp - fm) / (2 * h) - gx[idx]));
        }
        CHECK_MSG(worst / std::max(gscale, 1.0) < 1e-6,
                  minpack2::name((minpack2::Kind)k) << ": FD error " << worst);
    }
}

CHECK_MAIN()
