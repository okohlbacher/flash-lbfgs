// test_batched.cu -- flash_lbfgs::BatchedSolver: agreement with Solver on a
// mix of MINPACK-2 problems, the slot lifecycle (refill, compaction, move),
// the row layout (alignment, zero padding), the fp16 history, bookkeeping,
// edge cases.
#include <flash_lbfgs/flash_lbfgs.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>

#include "check.hpp"
#include "minpack2/minpack2.hpp"
#include "problems.cuh"

using namespace flash_lbfgs;
using namespace testing;

namespace {

// A set of MINPACK-2 problems of one size, solved through BatchObjective.
// Each entry is evaluated by its own problem's kernels, one after another.
struct Minpack2Batch : BatchObjective {
    int n = 0;
    std::vector<minpack2::Problem<float>> probs;
    std::vector<std::vector<float>> x_out, g_out;
    std::vector<Result> res;
    std::vector<int> finalized;
    bool dense = true;          // evaluate() always saw slots 0 .. size-1
    bool aligned = true;        // every row 16-byte aligned
    bool padding_zero = true;   // the rows' padding stayed zero
    int  max_size = 0;
    long evaluate_calls = 0;

    Minpack2Batch(int nx, const std::vector<std::pair<minpack2::Kind, double>>& set) {
        for (auto& kp : set) probs.emplace_back(kp.first, nx, nx, kp.second);
        n = probs[0].n();
        x_out.resize(probs.size());
        g_out.resize(probs.size());
        res.resize(probs.size());
        finalized.assign(probs.size(), 0);
    }
    int count() const { return (int)probs.size(); }

    void check_row(const float* p) {
        if (reinterpret_cast<uintptr_t>(p) % 16 != 0) aligned = false;
    }
    // the full padded row: the problem's n entries, then zeros
    std::vector<float> take_row(const float* p, cudaStream_t s) {
        std::vector<float> v = download(p, padded_size(n), s);
        for (int i = n; i < padded_size(n); ++i)
            if (v[i] != 0.0f) padding_zero = false;
        v.resize(n);
        return v;
    }

    void initialize(const Batch& b, cudaStream_t s) override {
        CHECK_EQ(b.n, n);
        for (int e = 0; e < b.size; ++e) {
            check_row(b.x[e]);
            CHECK(b.g[e] == nullptr);
            probs[b.problem[e]].start(b.x[e], s);
        }
    }
    void evaluate(const Batch& b, float* f, cudaStream_t s) override {
        ++evaluate_calls;
        max_size = std::max(max_size, b.size);
        for (int e = 0; e < b.size; ++e) {
            if (b.slot[e] != e) dense = false;
            check_row(b.x[e]);
            check_row(b.g[e]);
            probs[b.problem[e]].fg(b.x[e], f + e, b.g[e], s);
        }
    }
    void finalize(const Batch& b, const Result* r, cudaStream_t s) override {
        for (int e = 0; e < b.size; ++e) {
            const int p = b.problem[e];
            x_out[p] = take_row(b.x[e], s);
            g_out[p] = take_row(b.g[e], s);
            res[p] = r[e];
            ++finalized[p];
        }
    }
};

std::vector<std::pair<minpack2::Kind, double>> mixed_set() {
    using namespace minpack2;
    return {{DPJB, 0.1}, {DSSC, 1.0}, {DMSA, NAN}, {DODC, 0.005}, {DEPT, 2.0},
            {DPJB, 0.2}, {DSSC, 3.0}, {DODC, 0.008}, {DEPT, 5.0},
            {DPJB, 0.3}, {DSSC, 5.0}, {DODC, 0.01},  {DEPT, 10.0}};
}

Result solve_single(minpack2::Problem<float>& p, const Options& o, std::vector<float>* x_out) {
    DeviceVec<float> x(p.n());
    p.start(x.get(), nullptr);
    Solver solver(p.n(), o);
    const Result r = solver.minimize(
        [&](const float* xx, float* g, cudaStream_t s) { return p(xx, g, s); }, x.get());
    *x_out = x.download();
    return r;
}

void check_bookkeeping(const Minpack2Batch& obj, const BatchStats& st) {
    long evals = 0, iters = 0;
    double fsum = 0;
    int per_status[4] = {0, 0, 0, 0};
    for (int p = 0; p < obj.count(); ++p) {
        CHECK_EQ(obj.finalized[p], 1);
        evals += obj.res[p].evaluations;
        iters += obj.res[p].iterations;
        fsum += obj.res[p].f;
        ++per_status[(int)obj.res[p].status];
    }
    CHECK_EQ(st.evaluations, evals);
    CHECK_EQ(st.iterations, iters);
    CHECK_NEAR(st.f_sum, fsum, 1e-9 * std::max(1.0, std::fabs(fsum)));
    CHECK_EQ(st.converged, per_status[0]);
    CHECK_EQ(st.stalled, per_status[1]);
    CHECK_EQ(st.max_iterations, per_status[2]);
    CHECK_EQ(st.line_search_failed, per_status[3]);
    CHECK_EQ(st.rounds, obj.evaluate_calls);
    CHECK(obj.dense);
    CHECK(obj.aligned);
    CHECK(obj.padding_zero);
}

}  // namespace

TEST(batched_matches_single_on_minpack2) {
    // 13 problems through 5 slots, so slots are refilled and compacted many
    // times. Run to the float32 noise floor (gtol below it), every problem
    // must reach the minimum Solver reaches, to the accuracy test_minpack2
    // demands against the float64 minima. (Stopping earlier, at a gtol both
    // reach, is not a sharper test: two runs whose reductions sum in another
    // order stop at different points of the |g| <= gtol ball, and on a slow
    // problem such as DPJB that ball spans ~1e-5 in f.)
    Minpack2Batch obj(48, mixed_set());
    Options o;
    o.gtol = 1e-6f;
    o.max_iterations = 5000;
    BatchedSolver solver(obj.n, 5, o);
    const BatchStats st = solver.solve(obj, obj.count());
    check_bookkeeping(obj, st);
    CHECK_EQ(st.slots, 5);
    CHECK_EQ(obj.max_size, 5);
    CHECK_EQ(st.max_iterations, 0);

    std::printf("    %-18s %-18s %6s %6s %16s %16s %9s\n", "problem", "status", "iters", "single",
                "f batched", "f single", "rel.diff");
    for (int p = 0; p < obj.count(); ++p) {
        std::vector<float> xs;
        const Result rs = solve_single(obj.probs[p], o, &xs);
        const Result& rb = obj.res[p];
        const double scale = std::max(std::fabs((double)rs.f), 0.1);
        const double rel = std::fabs((double)rb.f - rs.f) / scale;
        std::printf("    %-18s %-18s %6d %6d %16.9g %16.9g %9.2e\n", obj.probs[p].label().c_str(),
                    to_string(rb.status), rb.iterations, rs.iterations, rb.f, rs.f, rel);
        CHECK(rs.status != Status::MaxIterations);
        CHECK_MSG(rel <= 1e-5, obj.probs[p].label() << ": " << rb.f << " vs " << rs.f);
        // Both solvers stall at the float32 floor, where |g|inf is noise: on
        // DPJB at this size it reaches 2.6e-4 for either (over 12 runs; at
        // n > 1024 the reductions are not run-to-run deterministic).
        CHECK(rb.grad_inf <= 5e-4f);
    }
}

TEST(batched_follows_single_over_a_short_horizon) {
    // BatchedSolver and Solver differ only in the summation order of their
    // reductions. The first step (steepest descent) is identical; the next
    // ones, the first to use the history, gamma and rho, agree to rounding.
    // Further out the difference grows at a rate set by the conditioning
    // (fastest on DPJB: ~1e-4 relative after 15 steps), so the check is made
    // where an algorithmic difference would be large and rounding is not.
    for (int its : {1, 3}) {
        Minpack2Batch obj(48, mixed_set());
        Options o;
        o.gtol = -1.0f;
        o.max_iterations = its;
        BatchedSolver solver(obj.n, 4, o);
        solver.solve(obj, obj.count());
        double worst = 0;
        for (int p = 0; p < obj.count(); ++p) {
            std::vector<float> xs;
            const Result rs = solve_single(obj.probs[p], o, &xs);
            CHECK_EQ(obj.res[p].status, Status::MaxIterations);
            CHECK_EQ(obj.res[p].evaluations, rs.evaluations);
            if (its == 1) CHECK(bitwise_equal(obj.x_out[p], xs));
            worst = std::max(worst, max_abs_diff(obj.x_out[p], xs) / std::max(1.0, max_abs(xs)));
        }
        std::printf("    after %d iterations: worst relative difference in x %.2e\n", its, worst);
        CHECK(worst < 5e-6);
    }
}

TEST(batched_results_describe_the_returned_points) {
    // Short runs, so problems stop on every rule; f and |g|inf in each Result
    // must be those of the x handed to finalize(), and the g handed with it
    // the gradient there.
    Minpack2Batch obj(23, mixed_set());
    Options o;
    o.max_iterations = 25;
    o.gtol = 5e-3f;
    BatchedSolver solver(obj.n, 4, o);
    const BatchStats st = solver.solve(obj, obj.count());
    check_bookkeeping(obj, st);
    CHECK(st.max_iterations > 0);
    CHECK(st.converged > 0);
    DeviceVec<float> x(obj.n), g(obj.n);
    for (int p = 0; p < obj.count(); ++p) {
        x.upload(obj.x_out[p]);
        const float f = obj.probs[p](x.get(), g.get(), nullptr);
        const std::vector<float> gh = g.download();
        CHECK_EQ(obj.res[p].f, f);
        CHECK_EQ(obj.res[p].grad_inf, (float)max_abs(gh));
        CHECK(bitwise_equal(obj.g_out[p], gh));
        if (obj.res[p].status == Status::MaxIterations) CHECK_EQ(obj.res[p].iterations, 25);
        if (obj.res[p].status == Status::Converged) CHECK(obj.res[p].grad_inf <= o.gtol);
    }
}

TEST(batched_zero_iterations) {
    Minpack2Batch obj(15, mixed_set());
    Options o;
    o.max_iterations = 0;
    BatchedSolver solver(obj.n, 3, o);
    const BatchStats st = solver.solve(obj, obj.count());
    check_bookkeeping(obj, st);
    CHECK_EQ(st.max_iterations, obj.count());
    DeviceVec<float> x0(obj.n), g(obj.n);
    for (int p = 0; p < obj.count(); ++p) {
        obj.probs[p].start(x0.get(), nullptr);
        const float f0 = obj.probs[p](x0.get(), g.get(), nullptr);
        CHECK(bitwise_equal(obj.x_out[p], x0.download()));
        CHECK_EQ(obj.res[p].evaluations, 1);
        CHECK_EQ(obj.res[p].iterations, 0);
        CHECK_EQ(obj.res[p].f, f0);
        CHECK_EQ(obj.res[p].grad_inf, (float)max_abs(g.download()));
    }
}

TEST(batched_slot_counts) {
    // one slot (sequential), more slots than problems, and no problems at all
    for (int slots : {1, 2, 13, 20, kMaxSlots}) {
        Minpack2Batch obj(16, mixed_set());
        Options o;
        o.gtol = 1e-3f;
        o.max_iterations = 400;
        BatchedSolver solver(obj.n, slots, o);
        const BatchStats st = solver.solve(obj, obj.count());
        check_bookkeeping(obj, st);
        CHECK_EQ(obj.max_size, std::min(slots, obj.count()));
        CHECK_EQ(st.converged, obj.count());
    }
    Minpack2Batch obj(16, mixed_set());
    BatchedSolver solver(obj.n, 4);
    const BatchStats st = solver.solve(obj, 0);
    CHECK_EQ(st.rounds, 0);
    CHECK_EQ(obj.evaluate_calls, 0);
    bool threw = false;
    try { BatchedSolver bad(obj.n, kMaxSlots + 1); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

TEST(batched_solver_is_reusable_and_deterministic_at_small_n) {
    // n <= 1024: one block per slot, so every reduction is deterministic
    Options o;
    o.gtol = 1e-4f;
    o.max_iterations = 500;
    Minpack2Batch a(32, mixed_set()), b(32, mixed_set());
    BatchedSolver solver(a.n, 6, o);
    const BatchStats sa = solver.solve(a, a.count());
    const BatchStats sb = solver.solve(b, b.count());
    CHECK_EQ(sa.rounds, sb.rounds);
    CHECK_EQ(sa.iterations, sb.iterations);
    for (int p = 0; p < a.count(); ++p) CHECK(bitwise_equal(a.x_out[p], b.x_out[p]));
}

TEST(batched_caller_workspace) {
    Options o;
    o.gtol = 1e-4f;
    const int n = Minpack2Batch(32, mixed_set()).n;
    const size_t bytes = BatchedSolver::workspace_bytes(n, 4, o);
    DeviceVec<char> ws(bytes);
    Minpack2Batch a(32, mixed_set()), b(32, mixed_set());
    const size_t hbytes = BatchedSolver::host_workspace_bytes(4, o);
    float* host = nullptr;
    CUDA_OK(cudaHostAlloc(&host, hbytes, cudaHostAllocDefault));
    {
        BatchedSolver owned(n, 4, o);
        BatchedSolver borrowed(n, 4, o, nullptr, ws.get(), bytes, host, hbytes);
        owned.solve(a, a.count());
        borrowed.solve(b, b.count());
    }
    cudaFreeHost(host);
    for (int p = 0; p < a.count(); ++p) CHECK(bitwise_equal(a.x_out[p], b.x_out[p]));
    BatchedSolver borrowed(n, 4, o, nullptr, ws.get(), bytes);   // own host staging
    CHECK(borrowed.directions() != nullptr);
    CHECK_EQ(borrowed.directions_bytes(), (size_t)4 * n * sizeof(float));
    CHECK_EQ(BatchedSolver(1023, 4, o).directions_bytes(), (size_t)4 * 1024 * sizeof(float));
}

TEST(batched_fp16_history) {
    // An approximation: not the float32 iterates, but the same minima to
    // within what rounding the history to half precision costs.
    Options o;
    o.gtol = 1e-4f;
    o.max_iterations = 3000;
    Options h = o;
    h.fp16_history = true;
    Minpack2Batch a(31, mixed_set()), b(31, mixed_set());
    BatchedSolver(a.n, 5, o).solve(a, a.count());
    const BatchStats st = BatchedSolver(b.n, 5, h).solve(b, b.count());
    check_bookkeeping(b, st);
    CHECK_EQ(st.max_iterations, 0);
    double worst = 0;
    bool any_differs = false;
    for (int p = 0; p < a.count(); ++p) {
        const double rel = std::fabs((double)a.res[p].f - b.res[p].f) /
                           std::max(std::fabs((double)a.res[p].f), 0.1);
        worst = std::max(worst, rel);
        if (!bitwise_equal(a.x_out[p], b.x_out[p])) any_differs = true;
    }
    std::printf("    fp16 history vs float32: worst relative difference in f %.2e\n", worst);
    CHECK(worst < 1e-4);
    CHECK(any_differs);     // the option is in effect

    // the s and y histories halve (each 256-byte aligned); the rest is the same
    const size_t hist = (size_t)5 * o.history * padded_size(a.n);
    auto aligned = [](size_t b) { return (b + 255) / 256 * 256; };
    CHECK_EQ(BatchedSolver::workspace_bytes(a.n, 5, o) - BatchedSolver::workspace_bytes(a.n, 5, h),
             2 * (aligned(hist * 4) - aligned(hist * 2)));
    bool threw = false;
    try { Solver bad(a.n, h); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

// ---------------------------------------------------------------------------
// One fused kernel for the whole batch -- the intended use: the Batch goes to
// the kernel by value. f = 1/2 sum_i d_i (x_i - c_{p,i})^2, the minimiser
// c_{p,i} = sin(p + i) differs per problem.
// ---------------------------------------------------------------------------

__global__ void k_batch_quadratic(Batch b, float* __restrict__ f) {
    __shared__ double sh[256];
    const int e = blockIdx.y, p = b.problem[e];
    const float* xs = b.x[e];
    float* gs = b.g[e];
    double acc = 0;
    for (int i = threadIdx.x; i < b.n; i += 256) {
        const float d = 1.0f + 0.01f * (float)i;
        const float r = xs[i] - sinf((float)(p + i));
        gs[i] = d * r;
        acc += 0.5 * (double)d * r * r;
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) f[e] = (float)sh[0];
}

struct QuadraticBatch : BatchObjective {
    // uses the default initialize(): every problem starts at zero
    int n;
    std::map<int, std::vector<float>> solutions;
    std::vector<int> owner;           // problem held by each slot, tracked through move()
    bool owner_ok = true, started_at_zero = true;
    std::vector<char> seen;
    QuadraticBatch(int n_, int slots, int problems) : n(n_), owner(slots, -1), seen(problems, 0) {}

    void initialize(const Batch& b, cudaStream_t s) override {
        BatchObjective::initialize(b, s);
        for (int e = 0; e < b.size; ++e) owner[b.slot[e]] = b.problem[e];
    }
    void evaluate(const Batch& b, float* f, cudaStream_t s) override {
        for (int e = 0; e < b.size; ++e) {
            if (owner[b.slot[e]] != b.problem[e]) owner_ok = false;
            if (!seen[b.problem[e]]) {   // first evaluation: the starting point
                seen[b.problem[e]] = 1;
                if (max_abs(download(b.x[e], padded_size(n), s)) != 0.0) started_at_zero = false;
            }
        }
        k_batch_quadratic<<<dim3(1, b.size), 256, 0, s>>>(b, f);
    }
    void finalize(const Batch& b, const Result*, cudaStream_t s) override {
        for (int e = 0; e < b.size; ++e) {
            solutions[b.problem[e]] = download(b.x[e], n, s);
            owner[b.slot[e]] = -1;
        }
    }
    void move(int from, int to, cudaStream_t) override {
        owner[to] = owner[from];
        owner[from] = -1;
    }
};

TEST(batched_fused_objective_and_move_hook) {
    const int n = 301, slots = 7, P = 40;
    QuadraticBatch obj(n, slots, P);
    Options o;
    o.gtol = 1e-5f;
    BatchedSolver solver(n, slots, o);
    const BatchStats st = solver.solve(obj, P);
    CHECK_EQ(st.converged, P);
    CHECK(obj.owner_ok);
    CHECK(obj.started_at_zero);
    CHECK_EQ((int)obj.solutions.size(), P);
    double worst = 0;
    for (auto& kv : obj.solutions)
        for (int i = 0; i < n; ++i)
            worst = std::max(worst, std::fabs(kv.second[i] - std::sin((double)(kv.first + i))));
    CHECK_MSG(worst < 1e-4, "max |x - x*| = " << worst);
}

// The same quadratic as one matrix: gather_x stacks the rows, a kernel works
// on row e of the (size, n) matrices, scatter_g hands the gradients back.
// Same arithmetic per entry, so the same bits as the row-wise version.
__global__ void k_matrix_quadratic(Batch b, const float* __restrict__ X, float* __restrict__ G,
                                   float* __restrict__ f) {
    __shared__ double sh[256];
    const int e = blockIdx.y, p = b.problem[e];
    double acc = 0;
    for (int i = threadIdx.x; i < b.n; i += 256) {
        const float d = 1.0f + 0.01f * (float)i;
        const float r = X[(size_t)e * b.n + i] - sinf((float)(p + i));
        G[(size_t)e * b.n + i] = d * r;
        acc += 0.5 * (double)d * r * r;
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) f[e] = (float)sh[0];
}

struct MatrixQuadratic : QuadraticBatch {
    DeviceVec<float> X, G;
    MatrixQuadratic(int n_, int slots, int problems)
        : QuadraticBatch(n_, slots, problems), X((size_t)slots * n_), G((size_t)slots * n_) {}
    void evaluate(const Batch& b, float* f, cudaStream_t s) override {
        gather_x(b, X.get(), n, s);
        k_matrix_quadratic<<<dim3(1, b.size), 256, 0, s>>>(b, X.get(), G.get(), f);
        scatter_g(b, G.get(), n, s);
    }
};

TEST(batched_gather_scatter) {
    const int n = 301, slots = 7, P = 40;
    QuadraticBatch rows(n, slots, P);
    MatrixQuadratic matrix(n, slots, P);
    Options o;
    o.gtol = 1e-5f;
    const BatchStats a = BatchedSolver(n, slots, o).solve(rows, P);
    const BatchStats b = BatchedSolver(n, slots, o).solve(matrix, P);
    CHECK_EQ(a.rounds, b.rounds);
    CHECK_EQ(b.converged, P);
    for (int p = 0; p < P; ++p) CHECK(bitwise_equal(rows.solutions[p], matrix.solutions[p]));
    bool threw = false;
    Batch empty;
    empty.n = 10;
    try { gather_x(empty, nullptr, 9, nullptr); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

TEST(batched_objective_exceptions_propagate) {
    struct Throwing : QuadraticBatch {
        using QuadraticBatch::QuadraticBatch;
        int calls = 0;
        void evaluate(const Batch& b, float* f, cudaStream_t s) override {
            if (++calls == 4) throw std::runtime_error("boom");
            QuadraticBatch::evaluate(b, f, s);
        }
    } obj(64, 3, 10);
    BatchedSolver solver(64, 3);
    bool caught = false;
    try { solver.solve(obj, 10); } catch (const std::runtime_error& e) { caught = std::string(e.what()) == "boom"; }
    CHECK(caught);
    QuadraticBatch fresh(64, 3, 10);
    const BatchStats st = solver.solve(fresh, 10);
    CHECK_EQ(st.converged, 10);
}

TEST(batched_dimension_is_limited_to_2_to_the_30) {
    bool threw = false;
    try { BatchedSolver::workspace_bytes((1 << 30) + 1, 1); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    CHECK(BatchedSolver::workspace_bytes(1 << 30, 1) > 0);
}

// g = g0 + eps * (g - g0), g0 the gradient of k_batch_quadratic at x = 0
__global__ void k_shrink_change(float* g, int p, int n, float eps) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float g0 = (1.0f + 0.01f * (float)i) * (0.0f - sinf((float)(p + i)));
        g[i] = g0 + eps * (g[i] - g0);
    }
}

// Each problem's gradient is wrong once, at its first trial point: it
// reports 1e-6 of the true change from x0. The pair stored for that step
// shows almost no curvature, H stretches the next direction about 1e5-fold,
// and ten halvings cannot bring the step back.
struct OnceWrongGradientBatch : QuadraticBatch {
    std::vector<int> evals;
    OnceWrongGradientBatch(int n_, int slots, int problems)
        : QuadraticBatch(n_, slots, problems), evals(problems, 0) {}
    void evaluate(const Batch& b, float* f, cudaStream_t s) override {
        QuadraticBatch::evaluate(b, f, s);
        for (int e = 0; e < b.size; ++e)
            if (evals[b.problem[e]]++ == 1) k_shrink_change<<<1, 256, 0, s>>>(b.g[e], b.problem[e], b.n, 1e-6f);
    }
};

TEST(batched_restart_and_interpolation_recover_from_a_bad_pair) {
    const int n = 301, slots = 3, P = 7;
    {
        OnceWrongGradientBatch obj(n, slots, P);
        const BatchStats st = BatchedSolver(n, slots, Options()).solve(obj, P);
        CHECK_EQ(st.line_search_failed, P);
        CHECK_EQ(st.iterations, P);   // one accepted step each
    }
    for (int which = 0; which < 2; ++which) {
        OnceWrongGradientBatch obj(n, slots, P);
        Options o;
        if (which == 0) o.restart_on_failure = true;
        else            o.interpolate = true;
        const BatchStats st = BatchedSolver(n, slots, o).solve(obj, P);
        CHECK_MSG(st.converged == P, (which ? "interpolate: " : "restart: ") << st.converged << " of " << P
                  << " converged, " << st.line_search_failed << " line searches failed");
        double worst = 0;
        for (auto& kv : obj.solutions)
            for (int i = 0; i < n; ++i)
                worst = std::max(worst, std::fabs(kv.second[i] - std::sin((double)(kv.first + i))));
        CHECK_MSG(worst < 1e-3, "max |x - x*| = " << worst);
    }
}

// With interpolation, restarts or both, every problem still reaches the
// minimum Solver reaches with the same options (run to the float32 noise
// floor, as in batched_matches_single_on_minpack2).
TEST(batched_line_search_options_match_single) {
    for (int which = 0; which < 3; ++which) {
        Options o;
        o.gtol = 1e-6f;
        o.max_iterations = 5000;
        o.interpolate = which != 1;
        o.restart_on_failure = which != 0;
        Minpack2Batch obj(48, mixed_set());
        BatchedSolver solver(obj.n, 5, o);
        const BatchStats st = solver.solve(obj, obj.count());
        check_bookkeeping(obj, st);
        double worst = 0;
        for (int p = 0; p < obj.count(); ++p) {
            std::vector<float> x;
            const Result r = solve_single(obj.probs[p], o, &x);
            const double scale = std::max(std::fabs((double)r.f), 0.1);
            worst = std::max(worst, std::fabs((double)obj.res[p].f - r.f) / scale);
        }
        std::printf("    interpolate %d, restart %d: worst relative difference in f %.2e\n",
                    (int)o.interpolate, (int)o.restart_on_failure, worst);
        CHECK(worst < 1e-5);
    }
}

TEST(batched_nan_gradient_is_not_convergence) {
    // fmaxf drops a NaN, so ||g||_inf of an all-NaN gradient came out 0: it
    // must not be reported as Converged.
    struct NanBatch : BatchObjective {
        std::vector<Result> res;
        explicit NanBatch(int problems) : res(problems) {}
        void evaluate(const Batch& b, float* f, cudaStream_t s) override {
            for (int e = 0; e < b.size; ++e)   // 0xFFFFFFFF: NaN; the padding stays zero
                CUDA_OK(cudaMemsetAsync(b.g[e], 0xFF, (size_t)b.n * sizeof(float), s));
            CUDA_OK(cudaMemsetAsync(f, 0, (size_t)b.size * sizeof(float), s));
        }
        void finalize(const Batch& b, const Result* r, cudaStream_t) override {
            for (int e = 0; e < b.size; ++e) res[b.problem[e]] = r[e];
        }
    };
    for (bool restart : {false, true}) {
        Options o;
        o.restart_on_failure = restart;
        NanBatch obj(4);
        BatchedSolver solver(301, 3, o);
        const BatchStats st = solver.solve(obj, 4);
        CHECK_EQ(st.converged, 0);
        for (const Result& r : obj.res) {
            CHECK(r.status == Status::LineSearchFailed);
            CHECK(r.grad_inf != r.grad_inf);   // reported as NaN
        }
    }
}

CHECK_MAIN()
