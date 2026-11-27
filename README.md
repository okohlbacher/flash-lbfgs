# flash-lbfgs

L-BFGS for objectives that live on an NVIDIA GPU. It solves one problem at a
time (`Solver`), or many independent problems of the same size in lockstep so
that their objectives can be evaluated together (`BatchedSolver`).

- **Everything stays on the device.** The iterate, the gradients, the search
  direction and the correction history are all device arrays. Per iteration the
  host reads back three scalars: ‖∇f‖∞, the directional derivative and f at
  each trial point.
- **Few, fused kernel launches.** In the two-loop recursion each dot product
  is fused with the update that consumes it, so a step costs one kernel launch,
  not four. Where the device supports it, the whole recursion runs as a single
  cooperative kernel. On a 4096-variable problem an iteration takes ~0.12 ms
  on an H100, 2–6× less than the other GPU L-BFGS implementations we measured
  (see [Performance](https://flash-lbfgs.readthedocs.io/en/latest/performance.html)).
- **Batched solving.** `BatchedSolver` keeps up to 64 problems in flight and
  gives your objective all of their trial points at once, as rows of one
  matrix. You can then evaluate them with one wide GEMM instead of 64 narrow
  ones. Finished problems are retired and replaced by the next ones in the
  queue, without stopping the others.
- **Tested against MINPACK-2.** On the five large-scale unconstrained problems
  of the MINPACK-2 collection, every run reaches the float64 reference minimum
  to 6–7 significant digits (worst relative error 1.2e-6). Numerics-pinning
  tests hold the results bit for bit to the code the library was extracted
  from.

```cpp
#include <flash_lbfgs/flash_lbfgs.hpp>

flash_lbfgs::Solver solver(n);                        // n variables
flash_lbfgs::Result r = solver.minimize(
    [&](const float* x, float* g, cudaStream_t s) {   // x, g: device arrays
        my_gradient<<<grid, block, 0, s>>>(x, g, n);  // write ∇f(x) into g
        return my_objective(x, s);                    // return f(x) to the host
    },
    d_x);                                             // x0 in, minimiser out
// r.status, r.iterations, r.f, r.grad_inf
```

## Requirements

- CUDA 11.0 or newer with cuBLAS. The default build targets compute
  capabilities 8.0, 8.6 and 9.0 (A100, RTX 30xx/A10, H100); set
  `-DCMAKE_CUDA_ARCHITECTURES=...` for other GPUs. The single-kernel two-loop
  recursion needs cooperative launch (compute capability 6.0+); without it the
  solver uses the fused multi-kernel path.
- CMake 3.22 or newer, a C++17 compiler.

The library is single precision. The iterate and every vector are `float`.
How your objective accumulates f is up to you.

## Building and installing

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure     # needs a GPU
cmake --install build --prefix /your/prefix    # optional
```

To use the library from your own CMake project, either install it and use
`find_package`, or pull it in as a subproject:

```cmake
find_package(flash_lbfgs 0.1 REQUIRED)               # an installed copy
# or
include(FetchContent)
FetchContent_Declare(flash_lbfgs
  GIT_REPOSITORY https://github.com/okohlbacher/flash-lbfgs.git
  GIT_TAG v0.1.0)
FetchContent_MakeAvailable(flash_lbfgs)

target_link_libraries(my_target PRIVATE flash_lbfgs::flash_lbfgs)
```

The public headers are plain C++17. They need only `cuda_runtime_api.h` and
`cublas_v2.h`, so files that include them can be compiled without `nvcc`.

## Documentation

| | |
|---|---|
| [Getting started](https://flash-lbfgs.readthedocs.io/en/latest/) | building, linking, a first program, a first batched program |
| [API reference](https://flash-lbfgs.readthedocs.io/en/latest/api.html) | every type and function, with the stream, memory and threading rules |
| [The algorithm](https://flash-lbfgs.readthedocs.io/en/latest/algorithm.html) | exactly what the solvers compute, step by step, and how the batched solver schedules work |
| [Writing a batched objective](https://flash-lbfgs.readthedocs.io/en/latest/batched.html) | the `BatchObjective` contract, kernel patterns, choosing the number of slots |
| [Testing](https://flash-lbfgs.readthedocs.io/en/latest/testing.html) | the test suite: MINPACK-2, unit tests, numerics pinning, the Fortran cross-check |
| [Performance](https://flash-lbfgs.readthedocs.io/en/latest/performance.html) | where the speed comes from, and measurements |

## Examples

- [`examples/rosenbrock.cu`](examples/rosenbrock.cu): `Solver` on the
  extended Rosenbrock function with 2^20 variables.
- [`examples/batched_logistic.cu`](examples/batched_logistic.cu): 40
  one-vs-rest logistic regressions trained 16 at a time with
  `BatchedSolver`. The objective evaluates every active model with two GEMMs.

## Origin

flash-lbfgs was extracted from the GPU plmDCA optimiser of
[massivora](https://github.com/KohlbacherLab/massivora), which still uses it
for both of its plmDCA GPU paths: `Solver` for the per-site path, and
`BatchedSolver` for the path that optimises many sites in lockstep. The
test suite includes the original massivora code (`tests/reference/`) and
requires the library to reproduce it bit for bit wherever the results are
deterministic.

## License

MIT, see [LICENSE](LICENSE).
