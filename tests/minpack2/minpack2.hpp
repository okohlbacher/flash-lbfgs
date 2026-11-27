// minpack2.hpp -- five large-scale unconstrained problems of the MINPACK-2
// test collection (Averick, Carter, More' & Xue, ANL/MCS-TM-150, 1992) on the
// GPU, for the tests, the examples and the benchmark.
//
//   DPJB  pressure in a journal bearing       (dpjbfg.f)            ecc = 0.1, b = 10
//   DSSC  steady-state combustion             (dsscfg.f)            lambda = 5
//   DMSA  minimal surface area                (dmsafg.f, dmsabc.f)
//   DODC  optimal design with composites      (dodcfg.f, dodcps.f)  lambda = 0.008
//   DEPT  elastic-plastic torsion             (deptfg.f)            c = 5
//
// Each discretises a variational problem on an nx x ny interior grid, so
// n = nx * ny. f and grad f are bitwise reproducible run to run (no atomics;
// a fixed-shape reduction in double), which the tests use to compare
// optimiser trajectories bit for bit.
#pragma once

#include <cuda_runtime_api.h>

#include <cmath>
#include <string>

namespace minpack2 {

enum Kind { DPJB = 0, DSSC = 1, DMSA = 2, DODC = 3, DEPT = 4 };
constexpr int kNumKinds = 5;

const char* name(Kind kind);

// The parameter a problem takes (ecc, lambda, lambda, c; DMSA has none) and
// its reference value.
double reference_parameter(Kind kind);

template <class R>
class Problem {
public:
    // param: NaN selects the reference parameter.
    Problem(Kind kind, int nx, int ny, double param = NAN);
    ~Problem();
    Problem(const Problem&) = delete;
    Problem& operator=(const Problem&) = delete;
    Problem(Problem&& o) noexcept;

    Kind   kind() const { return kind_; }
    int    nx() const { return nx_; }
    int    ny() const { return ny_; }
    int    n() const { return nx_ * ny_; }
    double parameter() const { return param_; }
    std::string label() const;

    // The collection's standard starting point (task 'XS'), into d_x.
    void start(R* d_x, cudaStream_t stream) const;

    // Queue f(x) into *d_f (device; skipped if null) and grad f(x) into d_g
    // (device; skipped if null) on `stream`.
    void fg(const R* d_x, float* d_f, R* d_g, cudaStream_t stream) const;
    void fg(const R* d_x, double* d_f, R* d_g, cudaStream_t stream) const;

    // f and grad f with f returned to the host: the signature of
    // flash_lbfgs::Objective. Synchronises `stream`.
    R operator()(const R* d_x, R* d_g, cudaStream_t stream) const;

private:
    struct Data;
    Kind  kind_;
    int   nx_, ny_;
    double param_;
    Data* d_ = nullptr;
};

}  // namespace minpack2
