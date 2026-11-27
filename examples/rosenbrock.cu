// rosenbrock.cu -- minimise the extended Rosenbrock function with
// flash_lbfgs::Solver.
//
//   f(x) = sum_k 100 (x_{2k+1} - x_{2k}^2)^2 + (1 - x_{2k})^2,   minimum 0 at x = 1
//
// The objective is one kernel that writes the gradient and accumulates f in a
// device scalar; the callback returns f to the host.
#include <flash_lbfgs/flash_lbfgs.hpp>

#include <cstdio>
#include <vector>

#define CHECK_CUDA(x)                                                              \
    do {                                                                           \
        cudaError_t e_ = (x);                                                      \
        if (e_ != cudaSuccess) {                                                   \
            std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_));          \
            return 1;                                                              \
        }                                                                          \
    } while (0)

__global__ void rosenbrock(const float* x, float* g, float* f, int n) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (2 * k + 1 >= n) return;
    const float a = x[2 * k], b = x[2 * k + 1];
    const float u = b - a * a, v = 1.0f - a;
    g[2 * k]     = -400.0f * a * u - 2.0f * v;
    g[2 * k + 1] = 200.0f * u;
    atomicAdd(f, 100.0f * u * u + v * v);
}

int main() {
    const int n = 1 << 20;

    std::vector<float> x0(n);
    for (int i = 0; i < n; ++i) x0[i] = (i % 2 == 0) ? -1.2f : 1.0f;

    float *x, *f;
    CHECK_CUDA(cudaMalloc(&x, n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&f, sizeof(float)));
    CHECK_CUDA(cudaMemcpy(x, x0.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaDeviceSynchronize());   // the copy has landed before the solver reads x

    // f(x) and grad f(x): queue the kernel on the solver's stream, then
    // bring f back. The solver owns the gradient buffer g.
    flash_lbfgs::Objective objective = [&](const float* xx, float* g, cudaStream_t s) {
        cudaMemsetAsync(f, 0, sizeof(float), s);
        rosenbrock<<<(n / 2 + 255) / 256, 256, 0, s>>>(xx, g, f, n);
        float fh = 0.0f;
        cudaMemcpyAsync(&fh, f, sizeof(float), cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        return fh;
    };

    flash_lbfgs::Options opt;
    opt.gtol = 1e-4f;           // stop when ||grad f||_inf <= 1e-4
    opt.max_iterations = 1000;

    flash_lbfgs::Solver solver(n, opt);
    const flash_lbfgs::Result r = solver.minimize(objective, x);

    std::vector<float> xs(n);
    CHECK_CUDA(cudaMemcpy(xs.data(), x, n * sizeof(float), cudaMemcpyDeviceToHost));
    std::printf("flash-lbfgs %s, n = %d\n", flash_lbfgs::version(), n);
    std::printf("status %s after %d iterations (%d evaluations)\n",
                flash_lbfgs::to_string(r.status), r.iterations, r.evaluations);
    std::printf("f = %.3e, ||grad f||_inf = %.3e, x[0..3] = %.6f %.6f %.6f %.6f\n",
                r.f, r.grad_inf, xs[0], xs[1], xs[2], xs[3]);

    cudaFree(x);
    cudaFree(f);
    return r.status == flash_lbfgs::Status::MaxIterations ? 1 : 0;
}
