// batched_logistic.cu -- many independent L2-regularised logistic regressions
// with flash_lbfgs::BatchedSolver: one model per class, one-vs-rest, all
// sharing the same feature matrix.
//
//   f_c(w) = (1/m) sum_i log(1 + exp(-y_ci a_i.w)) + (lambda/2) |w|^2,
//   y_ci = +1 if sample i has class c, else -1.
//
// The mean (not the sum) over the m samples keeps f of order one, so a gtol
// of 1e-4 is well above what float32 can resolve.
//
// The point of the batched solver: all active models are evaluated together.
// gather_x stacks their weight vectors into a (size, d) matrix W, so the
// scores of every model on every sample are one GEMM, Z = W A^T, instead of
// one GEMV per model -- the feature matrix is read once per round, not once
// per model. The gradients come out as one matrix too, and scatter_g hands
// them back.
#include <cublas_v2.h>
#include <flash_lbfgs/flash_lbfgs.hpp>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using flash_lbfgs::Batch;

// Per entry e (blockIdx.y): turn the scores Z[e, :] into the mean loss and
// the residuals R[e, i] = -y sigma(-y z) / m that the gradient GEMM consumes.
__global__ void k_loss(Batch b, const float* __restrict__ Z, const int* __restrict__ label,
                       float* __restrict__ R, float* __restrict__ f, int m) {
    __shared__ float sh[256];
    const int e = blockIdx.y, c = b.problem[e];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        const float y = (label[i] == c) ? 1.0f : -1.0f;
        const float t = -y * Z[(size_t)e * m + i];
        acc += (t > 0.0f) ? t + log1pf(expf(-t)) : log1pf(expf(t));   // log(1 + e^t)
        R[(size_t)e * m + i] = -y / (1.0f + expf(-t)) / (float)m;
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) f[e] = sh[0] / (float)m;
}

// Add the regulariser, on each entry's own rows: f += lambda/2 |w|^2,
// g += lambda w.
__global__ void k_l2(Batch b, float* __restrict__ f, float lambda) {
    __shared__ float sh[256];
    const int e = blockIdx.y;
    const float* w = b.x[e];
    float* g = b.g[e];
    float acc = 0.0f;
    for (int j = threadIdx.x; j < b.n; j += blockDim.x) {
        g[j] += lambda * w[j];
        acc += w[j] * w[j];
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) f[e] += 0.5f * lambda * sh[0];
}

struct OneVsRest : flash_lbfgs::BatchObjective {
    cublasHandle_t handle;
    const float* A;        // (m, d) features, row-major
    const int*   label;    // (m,)
    float*       W;        // (slots, d) the active models, stacked
    float*       G;        // (slots, d) their gradients
    float*       Z;        // (slots, m) scores
    float*       R;        // (slots, m) residuals
    int          m, d;
    float        lambda;
    std::vector<std::vector<float>> weights;   // the fitted models
    std::vector<flash_lbfgs::Result> results;

    void evaluate(const Batch& b, float* f, cudaStream_t s) override {
        const float one = 1.0f, zero = 0.0f;
        cublasSetStream(handle, s);
        flash_lbfgs::gather_x(b, W, d, s);          // row e of W = model of entry e
        // Z (size x m) = W (size x d) A^T  -- column-major: Z^T = A W^T
        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, b.size, d, &one, A, d, W, d, &zero, Z, m);
        k_loss<<<dim3(1, b.size), 256, 0, s>>>(b, Z, label, R, f, m);
        // G (size x d) = R (size x m) A  -- column-major: G^T = A^T R^T
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, d, b.size, m, &one, A, d, R, m, &zero, G, d);
        flash_lbfgs::scatter_g(b, G, d, s);
        k_l2<<<dim3(1, b.size), 256, 0, s>>>(b, f, lambda);
    }

    void finalize(const Batch& b, const flash_lbfgs::Result* r, cudaStream_t s) override {
        for (int e = 0; e < b.size; ++e) {
            std::vector<float>& w = weights[b.problem[e]];
            w.resize(d);
            cudaMemcpyAsync(w.data(), b.x[e], d * sizeof(float), cudaMemcpyDeviceToHost, s);
            results[b.problem[e]] = r[e];
        }
        cudaStreamSynchronize(s);
    }
    // initialize(): the default, every model starts at w = 0.
};

int main() {
    const int m = 20000, d = 256, classes = 40, slots = 16;

    // Synthetic data: class c is centred on a random direction mu_c.
    std::mt19937 rng(1);
    std::normal_distribution<float> N01(0.0f, 1.0f);
    std::vector<float> mu((size_t)classes * d), A((size_t)m * d);
    std::vector<int> label(m);
    for (float& v : mu) v = N01(rng);
    for (int i = 0; i < m; ++i) {
        label[i] = i % classes;
        for (int j = 0; j < d; ++j)
            A[(size_t)i * d + j] = 0.3f * mu[(size_t)label[i] * d + j] + N01(rng);
    }

    OneVsRest obj;
    obj.m = m; obj.d = d; obj.lambda = 1e-3f;
    obj.weights.resize(classes);
    obj.results.resize(classes);
    cublasCreate(&obj.handle);
    float *dA, *dW, *dG, *dZ, *dR;
    int* dlabel;
    cudaMalloc(&dA, A.size() * sizeof(float));
    cudaMalloc(&dlabel, m * sizeof(int));
    cudaMalloc(&dW, (size_t)slots * d * sizeof(float));
    cudaMalloc(&dG, (size_t)slots * d * sizeof(float));
    cudaMalloc(&dZ, (size_t)slots * m * sizeof(float));
    cudaMalloc(&dR, (size_t)slots * m * sizeof(float));
    cudaMemcpy(dA, A.data(), A.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dlabel, label.data(), m * sizeof(int), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    obj.A = dA; obj.label = dlabel; obj.W = dW; obj.G = dG; obj.Z = dZ; obj.R = dR;

    flash_lbfgs::Options opt;
    opt.gtol = 1e-4f;
    opt.max_iterations = 500;
    flash_lbfgs::BatchedSolver solver(d, slots, opt);
    const flash_lbfgs::BatchStats st = solver.solve(obj, classes);

    // Training accuracy of the one-vs-rest classifier.
    int correct = 0;
    for (int i = 0; i < m; ++i) {
        int best = 0;
        float best_z = -INFINITY;
        for (int c = 0; c < classes; ++c) {
            float z = 0.0f;
            for (int j = 0; j < d; ++j) z += obj.weights[c][j] * A[(size_t)i * d + j];
            if (z > best_z) { best_z = z; best = c; }
        }
        correct += (best == label[i]);
    }
    std::printf("%d models, %d at a time: %ld rounds, %ld iterations, %d converged, "
                "%d stalled, %d at the cap, %d line-search failures\n",
                classes, slots, st.rounds, st.iterations, st.converged, st.stalled,
                st.max_iterations, st.line_search_failed);
    std::printf("model 0: %s after %d iterations, f = %.4f\n",
                flash_lbfgs::to_string(obj.results[0].status), obj.results[0].iterations,
                obj.results[0].f);
    std::printf("training accuracy %.1f%%\n", 100.0 * correct / m);

    cudaFree(dA); cudaFree(dlabel); cudaFree(dW); cudaFree(dG); cudaFree(dZ); cudaFree(dR);
    cublasDestroy(obj.handle);
    return st.converged == classes ? 0 : 1;
}
