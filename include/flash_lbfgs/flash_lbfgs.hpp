// flash_lbfgs/flash_lbfgs.hpp -- the whole public API.
//
//   Solver         one problem, objective as a callback
//   BatchedSolver  many problems of one dimension, advanced in lockstep
//
// The headers are host-only C++17 (they need cuda_runtime_api.h and
// cublas_v2.h for the stream and handle types, nothing else), so they can be
// included from .cpp files compiled without nvcc.
#pragma once

#include "flash_lbfgs/batched.hpp"
#include "flash_lbfgs/solver.hpp"
#include "flash_lbfgs/types.hpp"
#include "flash_lbfgs/version.hpp"
