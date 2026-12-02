// flash_lbfgs/types.hpp -- options, results and errors shared by both solvers.
#pragma once

#include <iosfwd>
#include <stdexcept>
#include <string>

namespace flash_lbfgs {

// Why a minimisation stopped.
enum class Status : int {
    Converged        = 0,  // ||grad f(x)||_inf <= Options::gtol
    Stalled          = 1,  // f flat for Options::stall_patience consecutive iterations
    MaxIterations    = 2,  // Options::max_iterations accepted steps were taken
    LineSearchFailed = 3,  // no trial step met the Armijo condition
};

// "converged", "stalled", "max_iterations" or "line_search_failed".
const char* to_string(Status status) noexcept;
std::ostream& operator<<(std::ostream& os, Status status);

// How Solver runs the two-loop recursion. Both give the same direction up to
// floating-point summation order.
enum class TwoLoop : int {
    Auto        = 0,  // Cooperative when the device supports it, Fused otherwise
    Cooperative = 1,  // one cooperative kernel per direction (falls back to Fused
                      // where cooperative launch is unavailable)
    Fused       = 2,  // one cuBLAS dot plus one fused update kernel per step
};

// How BatchedSolver computes the search direction d = -H*g. Both give the
// same direction up to floating-point rounding.
enum class Direction : int {
    // The two-loop recursion on the vectors: 2m+1 passes over a problem's
    // history per iteration. Bit-compatible with the code the library was
    // extracted from.
    TwoLoop = 0,
    // The same recursion on the Gram matrix of the history (the "vector-free"
    // form): one pass computes the new inner products while it stores the new
    // correction pair, the host solves for the 2m+1 coefficients in double
    // precision, a second pass forms d and the next trial point. About half
    // the memory traffic of TwoLoop at m = 8, and 3 kernel launches per
    // iteration instead of 2m+5. Needs history <= 16. The inner products
    // cancel where the two-loop works on the vector itself, so a run driven
    // into the float32 noise floor stalls at a gradient a few times larger;
    // at tolerances above the floor the two take the same number of steps.
    Gram = 1,
};

// Algorithm settings. The defaults are the ones massivora's plmDCA uses.
struct Options {
    // Number of (s, y) correction pairs kept, m. Memory is 2*m vectors.
    int history = 8;

    // Maximum number of accepted steps. 0 evaluates f once at x0 and stops.
    int max_iterations = 100;

    // Primary stopping rule: stop when ||grad f||_inf <= gtol. The infinity
    // norm does not grow with the problem size, so one value transfers across
    // problems of different dimension.
    float gtol = 1e-3f;

    // Stall safety net: an iteration is "flat" when
    //     |f_prev - f| <= ftol * (|f| + 1),
    // and stall_patience flat iterations in a row stop the run. It exists to
    // stop runs that reached the noise floor of a single-precision objective.
    // stall_patience <= 0 disables it.
    float ftol = 1e-9f;
    int   stall_patience = 5;

    // Backtracking Armijo line search. The first iteration tries
    // min(1, 1/||g||_inf), every later one the unit step; each failure
    // multiplies the step by `backtrack`. The search fails after
    // `max_linesearch` evaluations or once the step drops below `min_step`.
    float armijo_c1      = 1e-4f;
    float backtrack      = 0.5f;
    int   max_linesearch = 10;
    float min_step       = 1e-9f;

    // On a rejected trial step t, take the minimiser of the quadratic through
    // f(0), f'(0) and f(t) as the next step, clamped to [0.1 t, backtrack t],
    // instead of backtrack * t. Reaches an acceptable step in fewer
    // evaluations when the first step is far too long, as the steepest-
    // descent step of iteration 0 usually is.
    bool interpolate = false;

    // When a line search fails with correction pairs in memory, drop them and
    // search once more along the steepest-descent direction (with the scaled
    // first step of iteration 0) before giving up with LineSearchFailed. A
    // bad early pair otherwise ends the run where it stands.
    bool restart_on_failure = false;

    // Solver only; BatchedSolver always uses its own batched kernels.
    TwoLoop two_loop = TwoLoop::Auto;

    // BatchedSolver only.
    Direction direction = Direction::TwoLoop;
};

// Throws std::invalid_argument naming the first setting out of range.
void validate(const Options& options);

// Outcome of one minimisation.
struct Result {
    Status status      = Status::MaxIterations;
    int    iterations  = 0;     // accepted steps
    int    evaluations = 0;     // objective evaluations, the one at x0 included
    float  f           = 0.0f;  // f at the returned point
    float  grad_inf    = 0.0f;  // ||grad f||_inf at the returned point
};

// A CUDA or cuBLAS call failed. The message names the call.
class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The device could not provide the memory a solver needs.
class OutOfMemory : public Error {
public:
    using Error::Error;
};

}  // namespace flash_lbfgs
