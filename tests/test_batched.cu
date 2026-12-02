// test_batched.cu -- flash_lbfgs::BatchedSolver: agreement with Solver on a
// mix of MINPACK-2 problems, the slot lifecycle (refill, compaction, move),
// bookkeeping, edge cases.
#include <flash_lbfgs/flash_lbfgs.hpp>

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
    std::vector<std::vector<float>> x_out;
    std::vector<Result> res;
    std::vector<int> finalized;
    bool dense = true;          // evaluate() always saw slots 0 .. size-1
    int  max_size = 0;
    long evaluate_calls = 0;

    Minpack2Batch(int nx, const std::vector<std::pair<minpack2::Kind, double>>& set) {
        for (auto& kp : set) probs.emplace_back(kp.first, nx, nx, kp.second);
        n = probs[0].n();
        x_out.resize(probs.size());
        res.resize(probs.size());
        finalized.assign(probs.size(), 0);
    }
    int count() const { return (int)probs.size(); }

    void initialize(const Batch& b, float* x, cudaStream_t s) override {
        CHECK_EQ(b.n, n);
        for (int e = 0; e < b.size; ++e) probs[b.problem[e]].start(x + (size_t)b.slot[e] * n, s);
    }
    void evaluate(const Batch& b, const float* x, float* g, float* f, cudaStream_t s) override {
        ++evaluate_calls;
        max_size = std::max(max_size, b.size);
        for (int e = 0; e < b.size; ++e) {
            if (b.slot[e] != e) dense = false;
            const size_t off = (size_t)b.slot[e] * n;
            probs[b.problem[e]].fg(x + off, f + b.slot[e], g + off, s);
        }
    }
    void finalize(const Batch& b, const float* x, const Result* r, cudaStream_t s) override {
        for (int e = 0; e < b.size; ++e) {
            const int p = b.problem[e];
            x_out[p] = download(x + (size_t)b.slot[e] * n, n, s);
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
        CHECK(rb.grad_inf <= 1e-4f);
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
    // must be those of the x handed to finalize().
    Minpack2Batch obj(24, mixed_set());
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
        CHECK_EQ(obj.res[p].f, f);
        CHECK_EQ(obj.res[p].grad_inf, (float)max_abs(g.download()));
        if (obj.res[p].status == Status::MaxIterations) CHECK_EQ(obj.res[p].iterations, 25);
        if (obj.res[p].status == Status::Converged) CHECK(obj.res[p].grad_inf <= o.gtol);
    }
}

TEST(batched_zero_iterations) {
    Minpack2Batch obj(16, mixed_set());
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
}

// ---------------------------------------------------------------------------
// One fused kernel for the whole batch -- the intended use: the Batch goes to
// the kernel by value. f = 1/2 sum_i d_i (x_i - c_{p,i})^2, the minimiser
// c_{p,i} = sin(p + i) differs per problem.
// ---------------------------------------------------------------------------

__global__ void k_batch_quadratic(Batch b, const float* __restrict__ x, float* __restrict__ g,
                                  float* __restrict__ f) {
    __shared__ double sh[256];
    const int e = blockIdx.y, s = b.slot[e], p = b.problem[e];
    const float* xs = x + (size_t)s * b.n;
    float* gs = g + (size_t)s * b.n;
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
    if (threadIdx.x == 0) f[s] = (float)sh[0];
}

struct QuadraticBatch : BatchObjective {
    // uses the default initialize(): every problem starts at zero
    int n;
    std::map<int, std::vector<float>> solutions;
    std::vector<int> owner;           // problem held by each slot, tracked through move()
    bool owner_ok = true, started_at_zero = true;
    std::vector<char> seen;
    QuadraticBatch(int n_, int slots, int problems) : n(n_), owner(slots, -1), seen(problems, 0) {}

    void initialize(const Batch& b, float* x, cudaStream_t s) override {
        BatchObjective::initialize(b, x, s);
        for (int e = 0; e < b.size; ++e) owner[b.slot[e]] = b.problem[e];
    }
    void evaluate(const Batch& b, const float* x, float* g, float* f, cudaStream_t s) override {
        for (int e = 0; e < b.size; ++e) {
            if (owner[b.slot[e]] != b.problem[e]) owner_ok = false;
            if (!seen[b.problem[e]]) {   // first evaluation: the starting point
                seen[b.problem[e]] = 1;
                if (max_abs(download(x + (size_t)b.slot[e] * n, n, s)) != 0.0) started_at_zero = false;
            }
        }
        k_batch_quadratic<<<dim3(1, b.size), 256, 0, s>>>(b, x, g, f);
    }
    void finalize(const Batch& b, const float* x, const Result*, cudaStream_t s) override {
        for (int e = 0; e < b.size; ++e) {
            solutions[b.problem[e]] = download(x + (size_t)b.slot[e] * n, n, s);
            owner[b.slot[e]] = -1;
        }
    }
    void move(int from, int to, cudaStream_t) override {
        owner[to] = owner[from];
        owner[from] = -1;
    }
};

TEST(batched_fused_objective_and_move_hook) {
    const int n = 300, slots = 7, P = 40;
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

TEST(batched_objective_exceptions_propagate) {
    struct Throwing : QuadraticBatch {
        using QuadraticBatch::QuadraticBatch;
        int calls = 0;
        void evaluate(const Batch& b, const float* x, float* g, float* f, cudaStream_t s) override {
            if (++calls == 4) throw std::runtime_error("boom");
            QuadraticBatch::evaluate(b, x, g, f, s);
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

TEST(gram_direction_matches_two_loop_on_minpack2) {
    // Direction::Gram is the same recursion on inner products: to the float32
    // noise floor it must reach the minima Direction::TwoLoop reaches, in a
    // comparable number of iterations, for a full, a short and a one-pair
    // history and for the 16-pair kernels.
    for (int m : {8, 3, 1, 12}) {
        Options o;
        o.gtol = 1e-6f;
        o.max_iterations = 5000;
        o.history = m;
        Minpack2Batch a(48, mixed_set()), b(48, mixed_set());
        BatchedSolver ref(a.n, 5, o);
        const BatchStats sa = ref.solve(a, a.count());
        o.direction = Direction::Gram;
        BatchedSolver gram(b.n, 5, o);
        const BatchStats sb = gram.solve(b, b.count());
        check_bookkeeping(b, sb);
        std::printf("    m = %2d: iterations %ld (two-loop) vs %ld (Gram)\n", m, sa.iterations, sb.iterations);
        CHECK_EQ(sb.max_iterations, 0);
        CHECK(sb.iterations <= sa.iterations * 1.25 + 50);
        for (int p = 0; p < a.count(); ++p) {
            const double scale = std::max(std::fabs((double)a.res[p].f), 0.1);
            const double rel = std::fabs((double)b.res[p].f - a.res[p].f) / scale;
            CHECK_MSG(rel <= 1e-5, a.probs[p].label() << " m=" << m << ": " << b.res[p].f << " vs " << a.res[p].f);
            // Run into the float32 noise floor, Gram stalls at a gradient a few
            // times larger than the two-loop's (1.5e-4 against 6e-5 on DPJB): its
            // inner products cancel where the two-loop works on the vector.
            CHECK_MSG(b.res[p].grad_inf <= 3e-4f, a.probs[p].label() << " m=" << m << ": |g|inf " << b.res[p].grad_inf
                      << " (" << to_string(b.res[p].status) << ", " << b.res[p].iterations << " it) vs two-loop "
                      << a.res[p].grad_inf << " (" << to_string(a.res[p].status) << ", " << a.res[p].iterations << " it)");
        }
    }
}

TEST(batched_nan_gradient_is_not_convergence) {
    // fmaxf drops a NaN, so ||g||_inf of an all-NaN gradient is 0: it must
    // not be reported as Converged.
    struct NanBatch : BatchObjective {
        int n;
        std::vector<Result> res;
        NanBatch(int n_, int problems) : n(n_), res(problems) {}
        void evaluate(const Batch& b, const float*, float* g, float* f, cudaStream_t s) override {
            CUDA_OK(cudaMemsetAsync(g, 0xFF, (size_t)b.size * n * sizeof(float), s));   // 0xFFFFFFFF: NaN
            CUDA_OK(cudaMemsetAsync(f, 0, (size_t)b.size * sizeof(float), s));
        }
        void finalize(const Batch& b, const float*, const Result* r, cudaStream_t) override {
            for (int e = 0; e < b.size; ++e) res[b.problem[e]] = r[e];
        }
    };
    for (Direction d : {Direction::TwoLoop, Direction::Gram}) {
        Options o;
        o.direction = d;
        NanBatch obj(300, 4);
        BatchedSolver solver(300, 3, o);
        const BatchStats st = solver.solve(obj, 4);
        CHECK_EQ(st.converged, 0);
        for (const Result& r : obj.res) CHECK(r.status == Status::LineSearchFailed);
    }
}

CHECK_MAIN()
