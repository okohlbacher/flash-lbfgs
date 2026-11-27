Getting started
===============

Build
-----

.. code-block:: bash

   git clone https://github.com/okohlbacher/flash-lbfgs.git
   cd flash-lbfgs
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - CMake option
     - default
     -
   * - ``CMAKE_CUDA_ARCHITECTURES``
     - ``80;86;90``
     - GPUs to compile for; a parent project's value wins
   * - ``FLASH_LBFGS_BUILD_TESTS``
     - ON if top level
     - the test suite (``ctest``), needs a GPU to run
   * - ``FLASH_LBFGS_BUILD_EXAMPLES``
     - ON if top level
     - ``examples/``
   * - ``FLASH_LBFGS_BUILD_BENCH``
     - OFF
     - ``bench/bench_minpack2``
   * - ``FLASH_LBFGS_FORTRAN_CHECK``
     - OFF
     - also check the CUDA MINPACK-2 problems against the reference Fortran (needs ``gfortran``; set ``MINPACK2_SOURCE_DIR`` to a local ``tprobs/`` directory, or it downloads one)
   * - ``FLASH_LBFGS_INSTALL``
     - ON if top level
     - generate install rules
   * - ``BUILD_SHARED_LIBS``
     - OFF
     - build ``libflash_lbfgs.so`` instead of the static library

The library is compiled position-independent, so the static archive can be
linked into shared objects such as Python extension modules.

Use it from CMake
-----------------

**Installed copy.**

.. code-block:: bash

   cmake --install build --prefix $HOME/.local

.. code-block:: cmake

   find_package(flash_lbfgs 0.1 REQUIRED)     # add the prefix to CMAKE_PREFIX_PATH if needed
   target_link_libraries(my_app PRIVATE flash_lbfgs::flash_lbfgs)

**As a subproject.** As a subproject, flash-lbfgs builds no tests or
examples and generates no install rules.

.. code-block:: cmake

   include(FetchContent)
   FetchContent_Declare(flash_lbfgs
     GIT_REPOSITORY https://github.com/okohlbacher/flash-lbfgs.git
     GIT_TAG v0.1.0)
   FetchContent_MakeAvailable(flash_lbfgs)
   target_link_libraries(my_app PRIVATE flash_lbfgs::flash_lbfgs)

To build against a local checkout without editing anything, configure with
``-DFETCHCONTENT_SOURCE_DIR_FLASH_LBFGS=/path/to/flash-lbfgs``.
``add_subdirectory(flash-lbfgs)`` works too.

The target carries its include directories and links ``CUDA::cudart`` and
``CUDA::cublas``. Every source of the library is a ``.cu`` file, so linking it
does not change your target's linker language.

A first program
---------------

Minimise :math:`f(x) = \tfrac{1}{2} \sum_i d_i (x_i - c_i)^2`:

.. code-block:: cpp

   #include <flash_lbfgs/flash_lbfgs.hpp>
   #include <cstdio>

   __global__ void quadratic(const float* x, const float* d, const float* c,
                             float* g, float* f, int n) {
       int i = blockIdx.x * blockDim.x + threadIdx.x;
       if (i >= n) return;
       float r = x[i] - c[i];
       g[i] = d[i] * r;
       atomicAdd(f, 0.5f * d[i] * r * r);
   }

   int main() {
       const int n = 1 << 16;
       float *x, *d, *c, *f;
       // ... allocate and fill x (the starting point), d and c on the device ...
       cudaDeviceSynchronize();        // x0 must be in place before the solver reads it

       auto objective = [&](const float* xx, float* g, cudaStream_t s) -> float {
           cudaMemsetAsync(f, 0, sizeof(float), s);
           quadratic<<<(n + 255) / 256, 256, 0, s>>>(xx, d, c, g, f, n);
           float fh;
           cudaMemcpyAsync(&fh, f, sizeof(float), cudaMemcpyDeviceToHost, s);
           cudaStreamSynchronize(s);
           return fh;
       };

       flash_lbfgs::Options opt;
       opt.gtol = 1e-5f;
       flash_lbfgs::Solver solver(n, opt);
       flash_lbfgs::Result r = solver.minimize(objective, x);
       std::printf("%s after %d iterations: f = %g\n",
                   flash_lbfgs::to_string(r.status), r.iterations, r.f);
   }

Things to know:

- **The objective writes the gradient into** ``g``, a buffer the solver owns,
  and **returns f to the host**. It may queue its kernels on the stream it is
  given rather than finish them. The gradient only has to be complete once
  that stream's work is.
- **x holds the starting point on entry and the last accepted point on
  return.** The solver never frees or reallocates it.
- **Order your setup before the solver's stream.** The solver works on the
  stream you give it (the legacy default stream if none). A non-blocking
  stream does not wait for work on the legacy stream, and ``cudaMemcpy`` from
  pageable memory may return before the data has landed. Synchronise, or put
  the setup on the same stream.
- **Check** ``r.status``. ``Converged`` means :math:`\lVert \nabla f \rVert_\infty \le` ``gtol``. ``Stalled`` and
  ``LineSearchFailed`` usually mean the run reached the precision a
  single-precision objective allows, which happens if ``gtol`` is below that
  floor. See :doc:`the algorithm <algorithm>` (stopping rules).

The complete, compilable version of a similar program is
`examples/rosenbrock.cu <https://github.com/okohlbacher/flash-lbfgs/blob/main/examples/rosenbrock.cu>`_.

A first batched program
-----------------------

Use ``BatchedSolver`` when you have many problems of the same dimension and
their objectives are cheaper to evaluate together. You subclass
``BatchObjective``:

.. code-block:: cpp

   struct MyProblems : flash_lbfgs::BatchObjective {
       // f and the gradient of every active problem. x, g: (slots, n) device
       // arrays; entry e of the batch is problem b.problem[e], stored in row
       // b.slot[e] (always == e here). Write f into f[b.slot[e]].
       void evaluate(const flash_lbfgs::Batch& b, const float* x, float* g, float* f,
                     cudaStream_t s) override {
           my_batched_kernel<<<dim3(blocks, b.size), 256, 0, s>>>(b, x, g, f);
       }
       // A problem has finished: copy its solution out of row b.slot[e].
       void finalize(const flash_lbfgs::Batch& b, const float* x,
                     const flash_lbfgs::Result* results, cudaStream_t s) override {
           for (int e = 0; e < b.size; ++e)
               cudaMemcpyAsync(solutions + (size_t)b.problem[e] * b.n,
                               x + (size_t)b.slot[e] * b.n, b.n * sizeof(float),
                               cudaMemcpyDeviceToDevice, s);
       }
       // initialize(): starting points; the default is zero.
   };

   MyProblems obj;
   flash_lbfgs::BatchedSolver solver(n, /*slots=*/16);
   flash_lbfgs::BatchStats st = solver.solve(obj, /*problems=*/1000);

``Batch`` is plain data that fits in a kernel parameter, so it can be passed to
your kernel by value. :doc:`Writing a batched objective <batched>` covers the
contract in detail. `examples/batched_logistic.cu <https://github.com/okohlbacher/flash-lbfgs/blob/main/examples/batched_logistic.cu>`_
is a complete program that evaluates every active model with two cuBLAS GEMMs.

Run the tests
-------------

.. code-block:: bash

   cmake -S . -B build -DFLASH_LBFGS_BUILD_TESTS=ON
   cmake --build build -j
   ctest --test-dir build --output-on-failure

Each test binary also runs on its own and takes a name filter:
``build/tests/test_minpack2 256`` runs the :math:`256 \times 256` cases. See
:doc:`testing`.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   algorithm
   api
   batched
   performance
   testing
