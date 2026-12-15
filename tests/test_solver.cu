// test_solver.cu -- flash_lbfgs::Solver: stopping rules, the path of the
// iterates against an fp64 CPU implementation, the two two-loop variants,
// workspaces, handles and concurrent use.
#include <flash_lbfgs/flash_lbfgs.hpp>

#include <functional>
#include <stdexcept>
#include <thread>

#include "check.hpp"
#include "problems.cuh"

using namespace flash_lbfgs;
using namespace testing;

namespace {

Objective bind(GpuProblem& p) {
    return [&p](const float* x, float* g, cudaStream_t s) { return p(x, g, s); };
}

Result solve(GpuProblem& p, const Options& o, std::vector<float>* x_out = nullptr,
             cudaStream_t stream = nullptr) {
    DeviceVec<float> x(p.start());
    Solver solver(p.n(), o, stream);
    Result r = solver.minimize(bind(p), x.get());
    if (x_out) *x_out = x.download();
    return r;
}

// Every point the objective is evaluated at, copied to the host.
struct Recorder {
    GpuProblem& p;
    std::vector<std::vector<float>> points;
    float operator()(const float* x, float* g, cudaStream_t s) {
        points.push_back(download(x, p.n(), s));
        return p(x, g, s);
    }
};

}  // namespace

TEST(version_is_set) {
    CHECK(std::string(version()) == FLASH_LBFGS_VERSION_STRING);
    CHECK(std::string(to_string(Status::Converged)) == "converged");
    CHECK(std::string(to_string(Status::LineSearchFailed)) == "line_search_failed");
}

TEST(converges_on_a_quadratic) {
    Quadratic q(1000, 10.0f);
    Options o;
    o.gtol = 1e-5f;
    o.max_iterations = 500;
    std::vector<float> x;
    const Result r = solve(q, o, &x);
    CHECK_EQ(r.status, Status::Converged);
    CHECK(r.grad_inf <= o.gtol);
    CHECK(r.iterations > 0 && r.iterations < 100);
    CHECK(r.evaluations >= r.iterations + 1);
    double err = 0;
    for (size_t i = 0; i < x.size(); ++i) err = std::max(err, std::fabs((double)x[i] - q.c_host[i]));
    CHECK_MSG(err < 1e-4, "max |x - x*| = " << err);
    CHECK_NEAR(r.f, 0.0, 1e-8);
}

TEST(result_describes_the_returned_point) {
    // f and grad_inf in the Result are those of the x left in the buffer,
    // whatever the stopping rule.
    for (int max_it : {0, 1, 7, 20}) {
        Rosenbrock p(64);
        Options o;
        o.max_iterations = max_it;
        o.gtol = -1.0f;   // never converge: stop on the iteration cap
        std::vector<float> x;
        const Result r = solve(p, o, &x);
        DeviceVec<float> dx(x), g(64);
        const float f = p(dx.get(), g.get(), nullptr);
        CHECK_EQ(r.f, f);                               // bitwise: deterministic objective
        CHECK_EQ(r.grad_inf, (float)max_abs(g.download()));
        CHECK_EQ(r.iterations, max_it);
        CHECK_EQ(r.status, Status::MaxIterations);
    }
}

TEST(zero_iterations_evaluates_once_and_keeps_x0) {
    Rosenbrock p(10);
    Options o;
    o.max_iterations = 0;
    std::vector<float> x;
    const Result r = solve(p, o, &x);
    CHECK_EQ(r.status, Status::MaxIterations);
    CHECK_EQ(r.iterations, 0);
    CHECK_EQ(r.evaluations, 1);
    CHECK(bitwise_equal(x, p.start()));
}

TEST(converged_at_the_start_takes_no_step) {
    Quadratic q(50, 3.0f);
    DeviceVec<float> x(q.c_host);   // already the minimiser
    Solver solver(50);
    const Result r = solver.minimize(bind(q), x.get());
    CHECK_EQ(r.status, Status::Converged);
    CHECK_EQ(r.iterations, 0);
    CHECK_EQ(r.evaluations, 1);
    CHECK_EQ(r.grad_inf, 0.0f);
}

// grad f reported with the wrong sign: every "descent" direction goes uphill,
// no step satisfies Armijo, and x must come back untouched.
class WrongGradient : public Quadratic {
public:
    WrongGradient() : Quadratic(100, 5.0f) {}
    void fg(const float* x, float* g, float* f, cudaStream_t s) override {
        Quadratic::fg(x, g, f, s);
        k_scale<<<1, 128, 0, s>>>(g, -1.0f, n_);
    }
};

TEST(line_search_failure_keeps_the_last_point) {
    WrongGradient p;
    Options o;
    std::vector<float> x;
    const Result r = solve(p, o, &x);
    CHECK_EQ(r.status, Status::LineSearchFailed);
    CHECK_EQ(r.iterations, 0);
    CHECK_EQ(r.evaluations, 1 + o.max_linesearch);
    CHECK(bitwise_equal(x, p.start()));
}

TEST(line_search_stops_below_min_step) {
    WrongGradient p;
    Options o;
    o.max_linesearch = 50;
    o.min_step = 0.01f;   // first step min(1, 1/|g|inf); halving reaches 0.01 in a few tries
    const Result r = solve(p, o);
    CHECK_EQ(r.status, Status::LineSearchFailed);
    CHECK(r.evaluations < 1 + 50);
}

__global__ void k_one(float* f) { *f = 1.0f; }

// f = 1 + tiny * |x|^2 / 2 rounds to 1 in float: every step is "accepted"
// (1 <= 1 + c1*step*g.d rounds to 1 <= 1) and f never moves.
class Flat : public GpuProblem {
public:
    Flat() : GpuProblem(32) {}
    void fg(const float* x, float* g, float* f, cudaStream_t s) override {
        k_quadratic<<<1, 32, 0, s>>>(x, ones_.get(), zeros_.get(), g, terms_.get(), n_);
        k_scale<<<1, 32, 0, s>>>(g, 1e-12f, n_);
        k_one<<<1, 1, 0, s>>>(f);
    }
    std::vector<float> start() const override { return std::vector<float>(n_, 1.0f); }

private:
    DeviceVec<float> ones_{std::vector<float>(32, 1.0f)}, zeros_{std::vector<float>(32, 0.0f)};
};

TEST(stall_net_stops_flat_runs) {
    Flat p;
    Options o;
    o.gtol = -1.0f;   // never converge
    const Result r = solve(p, o);
    CHECK_EQ(r.status, Status::Stalled);
    CHECK_EQ(r.iterations, o.stall_patience);
    o.stall_patience = 0;   // disabled: runs to the cap
    o.max_iterations = 20;
    const Result r2 = solve(p, o);
    CHECK_EQ(r2.status, Status::MaxIterations);
    CHECK_EQ(r2.iterations, 20);
}

TEST(options_are_validated) {
    auto rejects = [](Options o) {
        try { Solver s(10, o); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    Options o;
    o.history = 0;          CHECK(rejects(o)); o = Options();
    o.max_linesearch = 0;   CHECK(rejects(o)); o = Options();
    o.backtrack = 1.0f;     CHECK(rejects(o)); o = Options();
    o.armijo_c1 = 0.0f;     CHECK(rejects(o)); o = Options();
    o.ftol = -1.0f;         CHECK(rejects(o)); o = Options();
    o.gtol = NAN;           CHECK(rejects(o)); o = Options();
    CHECK(!rejects(o));
    bool threw = false;
    try { Solver s(0); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { Solver::workspace_bytes((1 << 30) + 1); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    CHECK(Solver::workspace_bytes(1 << 30) > 0);
}

/* g = g0 + eps * (g - g0) */
__global__ void k_shrink_change(float* g, const float* g0, float eps, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = g0[i] + eps * (g[i] - g0[i]);
}

// The gradient is wrong once, at the first trial point: it reports 1e-6 of
// the true change from x0. The pair stored for that step then shows almost
// no curvature, H stretches the next direction about 1e5-fold, and ten
// halvings cannot bring the step back.
class OnceWrongGradient : public Quadratic {
public:
    OnceWrongGradient() : Quadratic(200, 10.0f), g0_(200) {}
    void fg(const float* x, float* g, float* f, cudaStream_t s) override {
        Quadratic::fg(x, g, f, s);
        if (calls == 0)
            CUDA_OK(cudaMemcpyAsync(g0_.get(), g, n_ * sizeof(float), cudaMemcpyDeviceToDevice, s));
        if (calls == 1) k_shrink_change<<<(n_ + 255) / 256, 256, 0, s>>>(g, g0_.get(), 1e-6f, n_);
    }

private:
    DeviceVec<float> g0_;
};

TEST(restart_and_interpolation_recover_from_a_bad_pair) {
    {
        OnceWrongGradient p;
        const Result r = solve(p, Options());
        CHECK_EQ(r.status, Status::LineSearchFailed);
        CHECK_EQ(r.iterations, 1);
    }
    for (int which = 0; which < 2; ++which) {
        OnceWrongGradient p;
        Options o;
        if (which == 0) o.restart_on_failure = true;
        else            o.interpolate = true;
        std::vector<float> x;
        const Result r = solve(p, o, &x);
        CHECK_MSG(r.status == Status::Converged, (which ? "interpolate: " : "restart: ") << to_string(r.status)
                  << " after " << r.iterations << " iterations");
        double err = 0;
        for (int i = 0; i < p.n(); ++i) err = std::max(err, (double)std::fabs(x[i] - p.c_host[i]));
        CHECK_MSG(err < 1e-3, "max |x - x*| = " << err);
    }
}

// grad f with the wrong sign from evaluation `from` on
class WrongGradientFrom : public Quadratic {
public:
    explicit WrongGradientFrom(int from) : Quadratic(100, 5.0f), from_(from) {}
    void fg(const float* x, float* g, float* f, cudaStream_t s) override {
        Quadratic::fg(x, g, f, s);
        if (calls >= from_) k_scale<<<1, 128, 0, s>>>(g, -1.0f, n_);
    }

private:
    int from_;
};

TEST(restart_drops_the_history_once) {
    Options o;
    o.two_loop = TwoLoop::Fused;
    o.restart_on_failure = true;
    {   // no history at the first iteration: nothing to drop
        WrongGradientFrom p(0);
        const Result r = solve(p, o);
        CHECK_EQ(r.status, Status::LineSearchFailed);
        CHECK_EQ(r.evaluations, 1 + o.max_linesearch);
    }
    // Uphill once the gradient turns: the search with history fails, the one
    // along -g fails too, and then the run ends.
    WrongGradientFrom a(2), b(2);
    o.restart_on_failure = false;
    const Result ra = solve(a, o);
    o.restart_on_failure = true;
    const Result rb = solve(b, o);
    CHECK_EQ(ra.status, Status::LineSearchFailed);
    CHECK_EQ(rb.status, Status::LineSearchFailed);
    CHECK(ra.iterations >= 1);
    CHECK_EQ(rb.iterations, ra.iterations);
    CHECK_EQ(rb.evaluations, ra.evaluations + o.max_linesearch);
}

__global__ void k_fill_nan(float* g, int n, int every) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && i % every == 0) g[i] = __int_as_float(0x7fffffff);
}

// A NaN in the gradient must not pass for convergence.
class NanGradient : public Quadratic {
public:
    explicit NanGradient(int every) : Quadratic(100, 5.0f), every_(every) {}
    void fg(const float* x, float* g, float* f, cudaStream_t s) override {
        Quadratic::fg(x, g, f, s);
        k_fill_nan<<<1, 128, 0, s>>>(g, n_, every_);
    }

private:
    int every_;
};

TEST(nan_gradient_is_not_convergence) {
    for (int every : {1, 7, 1000}) {   // all, some, only g[0]
        NanGradient p(every);
        const Result r = solve(p, Options());
        CHECK_MSG(r.status != Status::Converged, "NaN in every " << every << "th entry");
    }
}

TEST(iterates_follow_the_fp64_algorithm) {
    // The first evaluated points of the GPU solver and of the CPU reference
    // (same algorithm, float64) agree to float rounding. A wrong two-loop,
    // gamma, guard or step rule would separate them at the first iteration
    // that uses it. With interpolation over 6 iterations only: the float32
    // and float64 paths drift apart by ~1e-5 by the eighth evaluation, and an
    // interpolated step, computed from f(alpha), amplifies that drift.
    for (bool interp : {false, true})
    for (TwoLoop mode : {TwoLoop::Cooperative, TwoLoop::Fused}) {
        const int its = interp ? 6 : 12;
        Rosenbrock p(40);
        Recorder rec{p, {}};
        Options o;
        o.max_iterations = its;
        o.two_loop = mode;
        o.interpolate = interp;
        DeviceVec<float> x(p.start());
        Solver solver(p.n(), o);
        const Result r = solver.minimize(std::ref(rec), x.get());

        CpuOptions co;
        co.max_iterations = its;
        co.interpolate = interp;
        auto cpu_f = [](const std::vector<double>& x, std::vector<double>& g) {
            double f = 0;
            for (size_t k = 0; 2 * k + 1 < x.size(); ++k) {
                const double a = x[2 * k], b = x[2 * k + 1], u = b - a * a, v = 1 - a;
                g[2 * k] = -400 * a * u - 2 * v;
                g[2 * k + 1] = 200 * u;
                f += 100 * u * u + v * v;
            }
            return f;
        };
        const std::vector<float> s0 = p.start();
        const std::vector<double> x0(s0.begin(), s0.end());
        const CpuResult c = cpu_lbfgs(cpu_f, x0, co);
        CHECK_EQ(r.iterations, c.iterations);
        CHECK_EQ((size_t)r.evaluations, c.evaluated.size());
        if (interp) CHECK(r.evaluations > r.iterations + 1);   // an interpolated step was taken
        const size_t k = std::min(rec.points.size(), c.evaluated.size());
        double worst = 0;
        for (size_t e = 0; e < k; ++e)
            for (size_t i = 0; i < c.evaluated[e].size(); ++i)
                worst = std::max(worst, std::fabs(rec.points[e][i] - c.evaluated[e][i]) /
                                            std::max(1.0, std::fabs(c.evaluated[e][i])));
        CHECK_MSG(worst < 1e-4, "worst relative difference of the evaluated points " << worst);
        // Rosenbrock's f is steep: points that agree to 1e-4 give f to ~1e-3
        CHECK_NEAR(r.f, c.f, 1e-3 * std::max(1.0, std::fabs(c.f)));
    }
}

TEST(cooperative_and_fused_agree) {
    for (int n : {100, 5000, 200000}) {
        Quadratic q(n, 100.0f);
        Options o;
        o.gtol = 1e-4f;
        o.max_iterations = 300;
        std::vector<float> xc, xf;
        o.two_loop = TwoLoop::Cooperative;
        const Result rc = solve(q, o, &xc);
        o.two_loop = TwoLoop::Fused;
        const Result rf = solve(q, o, &xf);
        CHECK_EQ(rc.status, Status::Converged);
        CHECK_EQ(rf.status, Status::Converged);
        CHECK_MSG(std::abs(rc.iterations - rf.iterations) <= 2,
                  rc.iterations << " vs " << rf.iterations);
        CHECK_MSG(max_abs_diff(xc, xf) < 1e-4, "max |xc - xf| = " << max_abs_diff(xc, xf));
    }
}

TEST(fused_path_is_deterministic) {
    Rosenbrock p(1000);
    Options o;
    o.two_loop = TwoLoop::Fused;
    o.max_iterations = 200;
    std::vector<float> a, b;
    const Result ra = solve(p, o, &a);
    const Result rb = solve(p, o, &b);
    CHECK(bitwise_equal(a, b));
    CHECK_EQ(ra.iterations, rb.iterations);
    CHECK_EQ(ra.f, rb.f);
}

TEST(caller_workspace_gives_the_same_bits) {
    Rosenbrock p(512);
    Options o;
    o.two_loop = TwoLoop::Fused;
    o.history = 5;
    std::vector<float> owned;
    const Result r1 = solve(p, o, &owned);

    const size_t bytes = Solver::workspace_bytes(p.n(), o);
    DeviceVec<char> ws(bytes);
    DeviceVec<float> x(p.start());
    Solver solver(p.n(), o, nullptr, nullptr, ws.get(), bytes);
    const Result r2 = solver.minimize(bind(p), x.get());
    CHECK(bitwise_equal(owned, x.download()));
    CHECK_EQ(r1.iterations, r2.iterations);

    bool threw = false;
    try { Solver s(p.n(), o, nullptr, nullptr, ws.get(), bytes - 1); }
    catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

TEST(solver_is_reusable) {
    Rosenbrock p(200);
    Options o;
    o.two_loop = TwoLoop::Fused;
    std::vector<float> first;
    const Result r0 = solve(p, o, &first);
    Solver solver(p.n(), o);
    for (int rep = 0; rep < 3; ++rep) {
        DeviceVec<float> x(p.start());
        const Result r = solver.minimize(bind(p), x.get());
        CHECK(bitwise_equal(first, x.download()));
        CHECK_EQ(r.iterations, r0.iterations);
    }
}

TEST(shared_handle_is_restored) {
    cudaStream_t s1, s2;
    CUDA_OK(cudaStreamCreate(&s1));
    CUDA_OK(cudaStreamCreate(&s2));
    cublasHandle_t h;
    CHECK(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS);
    cublasSetStream(h, s2);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
    Rosenbrock p(100);
    DeviceVec<float> x(p.start());
    cublasPointerMode_t seen = CUBLAS_POINTER_MODE_DEVICE;
    {
    Solver solver(p.n(), Options(), s1, h);   // must not outlive s1 or h
    // the objective may use the handle in any mode
    auto obj = [&](const float* xx, float* g, cudaStream_t s) {
        cudaStream_t hs;
        cublasGetStream(h, &hs);
        CHECK(hs == s1);
        cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
        float nrm = 0;
        cublasSnrm2(h, p.n(), xx, 1, &nrm);
        return p(xx, g, s);
    };
    solver.minimize(obj, x.get());
    }
    cudaStream_t now;
    cublasGetStream(h, &now);
    cublasGetPointerMode(h, &seen);
    CHECK(now == s2);
    CHECK(seen == CUBLAS_POINTER_MODE_HOST);
    cublasDestroy(h);
    cudaStreamDestroy(s1);
    cudaStreamDestroy(s2);
}

TEST(objective_exceptions_propagate) {
    Rosenbrock p(10);
    DeviceVec<float> x(p.start());
    Solver solver(p.n());
    int calls = 0;
    bool caught = false;
    try {
        solver.minimize([&](const float* xx, float* g, cudaStream_t s) {
            if (++calls == 3) throw std::runtime_error("boom");
            return p(xx, g, s);
        }, x.get());
    } catch (const std::runtime_error& e) {
        caught = std::string(e.what()) == "boom";
    }
    CHECK(caught);
    // and the solver still works afterwards
    DeviceVec<float> x2(p.start());
    const Result r = solver.minimize(bind(p), x2.get());
    CHECK(r.iterations > 0);
}

TEST(exception_leaves_the_last_accepted_point) {
    // After one accepted step the caller's buffer is the one the line search
    // writes trial points into. An objective that throws during the second
    // line search must still leave the accepted point in x.
    Rosenbrock p(10);
    Options o;
    o.two_loop = TwoLoop::Fused;        // bitwise reproducible
    o.max_iterations = 1;
    DeviceVec<float> x1(p.start());
    Solver one(p.n(), o);
    const Result r1 = one.minimize(bind(p), x1.get());
    CHECK_EQ(r1.iterations, 1);

    o.max_iterations = 100;
    DeviceVec<float> x(p.start());
    Solver solver(p.n(), o);
    int calls = 0;
    bool caught = false;
    try {
        solver.minimize([&](const float* xx, float* g, cudaStream_t s) {
            if (++calls == r1.evaluations + 1) throw std::runtime_error("boom");
            return p(xx, g, s);
        }, x.get());
    } catch (const std::runtime_error&) {
        caught = true;
    }
    CHECK(caught);
    CHECK(bitwise_equal(x.download(), x1.download()));
}

TEST(objective_runs_in_the_callers_pointer_mode) {
    for (cublasPointerMode_t mode : {CUBLAS_POINTER_MODE_HOST, CUBLAS_POINTER_MODE_DEVICE}) {
        cublasHandle_t h;
        CHECK(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS);
        cublasSetPointerMode(h, mode);
        Rosenbrock p(100);
        DeviceVec<float> x(p.start());
        int calls = 0, other = 0;
        {
            Solver solver(p.n(), Options(), nullptr, h);
            solver.minimize([&](const float* xx, float* g, cudaStream_t s) {
                cublasPointerMode_t seen;
                cublasGetPointerMode(h, &seen);
                ++calls;
                if (seen != mode) ++other;
                return p(xx, g, s);
            }, x.get());
        }
        CHECK(calls > 2);
        CHECK_EQ(other, 0);
        cublasPointerMode_t after;
        cublasGetPointerMode(h, &after);
        CHECK(after == mode);
        cublasDestroy(h);
    }
}

TEST(concurrent_solvers_on_separate_streams) {
    // Several threads, each with its own stream, solver and objective -- the
    // way an application runs many independent problems on one GPU. Results
    // must equal the sequential ones.
    const int T = 4;
    Options o;
    o.two_loop = TwoLoop::Fused;
    o.max_iterations = 150;
    std::vector<std::vector<float>> seq(T), par(T);
    for (int t = 0; t < T; ++t) {
        Rosenbrock p(2000 + 2 * t);
        solve(p, o, &seq[t]);
    }
    std::vector<std::thread> threads;
    for (int t = 0; t < T; ++t)
        threads.emplace_back([&, t] {
            cudaStream_t s;
            CUDA_OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
            Rosenbrock p(2000 + 2 * t);
            DeviceVec<float> x(p.start());
            {
                Solver solver(p.n(), o, s);
                solver.minimize(bind(p), x.get());
            }
            par[t] = x.download();
            cudaStreamDestroy(s);
        });
    for (auto& th : threads) th.join();
    for (int t = 0; t < T; ++t) CHECK(bitwise_equal(seq[t], par[t]));
}

TEST(rosenbrock_reaches_the_minimum) {
    Rosenbrock p(10000);
    Options o;
    o.gtol = 1e-4f;
    o.max_iterations = 5000;
    std::vector<float> x;
    const Result r = solve(p, o, &x);
    CHECK_MSG(r.status == Status::Converged || r.status == Status::Stalled,
              to_string(r.status));
    double err = 0;
    for (float v : x) err = std::max(err, std::fabs(v - 1.0));
    CHECK_MSG(err < 1e-3, "max |x - 1| = " << err);
}

CHECK_MAIN()
