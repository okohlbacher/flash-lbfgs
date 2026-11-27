#!/usr/bin/env python3
"""Regenerate tests/reference/*.cuh from massivora's pre-extraction sources.

The numerics-pinning tests compare flash_lbfgs bit for bit with the code it
was extracted from. This script takes that code straight from a massivora
checkout, at the commit before the extraction, and makes only the edits
needed to drive it from a callback instead of the pseudo-likelihood
objective. Every edit is an exact string replacement that must match once, so
the script fails loudly rather than producing a reference that silently
differs from the original. Edited spots are marked [REF] in the output.

    python3 tools/extract_reference.py /path/to/massivora [commit]
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "tests", "reference")


def git_show(repo, commit, path):
    return subprocess.run(["git", "-C", repo, "show", f"{commit}:{path}"], check=True,
                          capture_output=True, text=True).stdout


class Edit:
    def __init__(self, text):
        self.text = text

    def rep(self, old, new):
        n = self.text.count(old)
        if n != 1:
            raise SystemExit(f"extract_reference: expected one match, found {n}:\n{old[:200]}")
        self.text = self.text.replace(old, new)


def between(src, start, end, include_end=False):
    i = src.index(start)
    j = src.index(end, i)
    return src[i:j + (len(end) if include_end else 0)]


# --------------------------------------------------------------------------
# LBFGS_Unconstrained (optimizers.cuh)
# --------------------------------------------------------------------------
def single(repo, commit):
    path = "src/massivora/bindings_src/optimizers.cuh"
    src = git_show(repo, commit, path)
    e = Edit(between(src, "/* =========================================================================\n"
                          " * Fused helper kernels for the unconstrained L-BFGS.", "#endif"))
    e.rep("""    /* ---------- problem geometry ---------- */
    int n_params, param_blks;
    int B, N, q, q_pad, r;
    float lambdaH, lambdaJ;

    /* ---------- borrowed device pointers (caller owns lifetime) ----------  */
    __half*             x_pad;          /* (n_params,)   fp16 in/out          */
    const __half*       MSA_pad_flat;   /* (B, N*q_pad)  fp16                 */
    const signed char*  MSA;            /* (B, N)        int8                 */
    const float*        W;              /* (B,)          fp32                 */
    float*              pll_out;        /* (4,)          fp32 scratch         */
    float*              grad_pad;       /* (n_params,)   fp32 scratch (∇f)    */
    __half*             vgrad_pad;      /* (B, q_pad)    fp16 scratch         */
    float*              energies_fp32;  /* (B, q_pad)    fp32 scratch         */
    cublasHandle_t      handle;
    cudaStream_t        stream_;
""", """    /* ---------- problem geometry ---------- */
    int n_params, param_blks;

    /* ---------- borrowed (caller owns lifetime) ---------- [REF: generic] */
    float*              x_user;         /* (n_params,)   fp32 in/out          */
    Objective           fun;            /* f and ∇f; returns f on the host    */
    float               f_last = 0.0f;  /* f of the last evaluate()           */
    float*              grad_pad;       /* (n_params,)   fp32 scratch (∇f)    */
    cublasHandle_t      handle;
    cudaStream_t        stream_;
    bool                force_fused = false;   /* [REF] TwoLoop::Fused        */
""")
    e.rep("""    LBFGS_Unconstrained(__half*             x_pad_,
          const __half*       MSA_pad_flat_,
          const signed char*  MSA_,
          const float*        W_,
          float* pll_out_, float* grad_pad_,
          __half* vgrad_pad_, float* energies_fp32_,
          cublasHandle_t      handle_,
          int n, int B_, int N_, int q_, int q_pad_, int r_,
          float lambdaH_, float lambdaJ_,
          int m_corr_, float eps_f_, float eps_g_, float eps_x_,
          int max_iter_, cudaStream_t stream)
        : n_params(n), param_blks((n + 255) / 256),
          B(B_), N(N_), q(q_), q_pad(q_pad_), r(r_),
          lambdaH(lambdaH_), lambdaJ(lambdaJ_),
          x_pad(x_pad_), MSA_pad_flat(MSA_pad_flat_),
          MSA(MSA_), W(W_),
          pll_out(pll_out_), grad_pad(grad_pad_),
          vgrad_pad(vgrad_pad_), energies_fp32(energies_fp32_),
          handle(handle_), stream_(stream),
          m_corr(m_corr_ > 0 ? m_corr_ : 1),
          eps_f(eps_f_), eps_g(eps_g_), eps_x(eps_x_),
          max_iteration(max_iter_) {}""", """    /* [REF] */
    LBFGS_Unconstrained(float* x_user_, Objective fun_, float* grad_pad_,
          cublasHandle_t      handle_,
          int n,
          int m_corr_, float eps_f_, float eps_g_, float eps_x_,
          int max_iter_, cudaStream_t stream)
        : n_params(n), param_blks((n + 255) / 256),
          x_user(x_user_), fun(std::move(fun_)), grad_pad(grad_pad_),
          handle(handle_), stream_(stream),
          m_corr(m_corr_ > 0 ? m_corr_ : 1),
          eps_f(eps_f_), eps_g(eps_g_), eps_x(eps_x_),
          max_iteration(max_iter_) {}""")
    e.rep("""    void evaluate(const float* x_in) {
        float2half_copy<<<param_blks, 256, 0, stream_>>>(x_in, x_pad, n_params);
        broadcast_hr_to_energies<<<(B * q_pad + 255) / 256, 256, 0, stream_>>>(
            x_pad, energies_fp32, q_pad, B * q_pad);

        cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
        cublasSetStream(handle, stream_);
        cudaFillPllGradients(
            MSA_pad_flat, x_pad, MSA, W,
            r, B, N, q, q_pad, lambdaH, lambdaJ,
            pll_out, grad_pad, vgrad_pad, energies_fp32,
            handle, stream_);
        cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE);
    }""", """    void evaluate(const float* x_in) {
        /* [REF] the PLL objective replaced by the callback */
        cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
        cublasSetStream(handle, stream_);
        f_last = fun(x_in, grad_pad, stream_);
        ++nfev;
        cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE);
    }
    int nfev = 0;   /* [REF] */""")
    e.rep("            if (coop) {", "            if (coop && !force_fused) {   /* [REF] */")
    e.rep("""        /* x_fp32 <- x_pad (fp16 working buffer, the caller's initial guess) */
        half2float_copy<<<param_blks, 256, 0, stream_>>>(x_pad, x_fp32, n_params);""",
          """        /* x_fp32 <- the caller's initial guess [REF: fp32, no fp16 round trip] */
        cudaMemcpyAsync(x_fp32, x_user, nbytes, cudaMemcpyDeviceToDevice, stream_);""")
    e.rep("        float f_cur = read_scalar(&pll_out[1]);", "        float f_cur = f_last;   /* [REF] */")
    e.rep("                f_trial = read_scalar(&pll_out[1]);", "                f_trial = f_last;   /* [REF] */")
    e.rep("""        /* write the final fp32 solution back to the caller's fp16 buffer */
        float2half_copy<<<param_blks, 256, 0, stream_>>>(x_fp32, x_pad, n_params);""",
          """        /* write the final fp32 solution back to the caller's buffer [REF] */
        cudaMemcpyAsync(x_user, x_fp32, nbytes, cudaMemcpyDeviceToDevice, stream_);
        cudaStreamSynchronize(stream_);""")
    head = f'''// lbfgs_unconstrained_ref.cuh -- REFERENCE for the numerics-pinning tests.
// Generated by tools/extract_reference.py; do not edit.
//
// massivora's LBFGS_Unconstrained as it was before it became this library
// (massivora {commit}, {path}). The edits, marked [REF], replace the
// pseudo-likelihood objective with a callback and the caller's fp16
// parameter buffer with an fp32 one. Kernels, constants and the order of every
// floating-point operation are the original's.
//
// flash_lbfgs::Solver must reproduce it bit for bit wherever the result is
// deterministic: on the Fused path always, on the Cooperative path when the
// cooperative grid is one block (n <= 256).
#pragma once

#include <cooperative_groups.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <functional>
#include <utility>

namespace ref {{

namespace cg = cooperative_groups;
using Objective = std::function<float(const float* x, float* g, cudaStream_t stream)>;

'''
    return head + e.text.rstrip() + "\n\n}  // namespace ref\n"


# --------------------------------------------------------------------------
# The batched L-BFGS (plm_dca_cuda.cuh)
# --------------------------------------------------------------------------
def batched(repo, commit):
    path = "src/massivora/bindings_src/plm_dca_cuda.cuh"
    src = git_show(repo, commit, path)
    errors = between(src, "#define PLM_CUDA(x)", "#define PLM_CUBLAS(x)")
    consts = between(src, "constexpr int kMaxSlots = 64;", "/* =========================================================================\n * Setup / slot lifecycle")
    k_load = between(src, "/* x = x_trial = 0: every site starts from zero", "__device__ __forceinline__ float round_fp16")
    vec_ops = between(src, "/* =========================================================================\n * Batched L-BFGS vector ops",
                      "/* =========================================================================\n * Sequence reweighting")
    stats = between(src, "struct Stats {", "struct Config {")
    solver = between(src, "struct SlotState {", "}  // namespace detail\n\n// ---------------------------------------------------------------------------\n// Session")
    round_up = between(src, "inline int round_up(int v, int k)", "\n", include_end=True)

    e = Edit(solver)
    e.rep("""    void evaluate(int n_active);""", """    void evaluate(int n_active);
    /* [REF] the objective and the slot lifecycle as callbacks */
    std::function<void(const SlotArgs&, const float* xt, float* gt, float* parts, cudaStream_t)> eval_fn;
    std::function<void(const SlotArgs&, float* x, float* xt, cudaStream_t)> load_fn;
    std::function<void(const SlotArgs&, const float* x, cudaStream_t)> store_fn;""")
    e.rep(between(solver, "inline void Solver::evaluate(int n_active) {", "/* Move an active slot's optimizer state"),
          """inline void Solver::evaluate(int n_active) {
    SlotArgs ev{};
    for (int s = 0; s < n_active; ++s) add(ev, s);
    PLM_CUDA(cudaMemsetAsync(scratch, 0, scratch_floats() * sizeof(float), stream));
    /* [REF] the PLL objective replaced by the callback: f of slot s into parts[3s] */
    eval_fn(ev, xt, gt, parts, stream);
}

""")
    e.rep("""    {
        const long long total = (long long)B * K;
        const int blocks = (int)std::min<long long>((total + 255) / 256, 65535LL * 16);
        k_onehot<<<blocks, 256, 0, stream>>>(MSA, X, B, N, q, K);
    }
""", "    /* [REF] no one-hot MSA */\n")
    e.rep("        k_load<<<vec_grid(la), kThreads, 0, stream>>>(la, x, xt, n);",
          "        load_fn(la, x, xt, stream);   /* [REF] */")
    e.rep("                k_load<<<vec_grid(load), kThreads, 0, stream>>>(load, x, xt, n);",
          "                load_fn(load, x, xt, stream);   /* [REF] */")
    e.rep("            const float f = p[0] + (lambdaH * p[1] + 0.5f * lambdaJ * p[2]);",
          "            const float f = p[0];   /* [REF] the objective reports f directly */")
    e.rep("            k_store<<<vec_grid(done), kThreads, 0, stream>>>(done, x, J, n, q);",
          "            store_fn(done, x, stream);   /* [REF] */")

    head = f'''// batched_ref.cuh -- REFERENCE for the numerics-pinning tests.
// Generated by tools/extract_reference.py; do not edit.
//
// massivora's batched multi-site L-BFGS as it was before it became this
// library (massivora {commit}, {path}): the slot table, reductions, batched
// vector kernels and detail::Solver. The edits, marked [REF], replace the
// pseudo-likelihood objective (pack, GEMMs, residuals, unpack) and the
// load/store of a site's parameters with callbacks. Kernels, constants and the
// order of every floating-point operation are the original's.
//
// flash_lbfgs::BatchedSolver must reproduce it bit for bit wherever the
// result is deterministic: when every per-slot reduction is a single block
// (n <= 1024) and the objective is deterministic.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ref {{
namespace batched {{

inline void cuda_check(cudaError_t e, const char* what, int line) {{
    if (e == cudaSuccess) return;
    throw std::runtime_error(std::string("batched_ref: ") + what + ": " + cudaGetErrorString(e) +
                             " (line " + std::to_string(line) + ")");
}}
#define PLM_CUDA(x) ::ref::batched::cuda_check((x), #x, __LINE__)

namespace detail {{

'''
    body = consts + k_load + vec_ops + round_up + "\n}  // namespace detail\n\n" + stats + \
        "namespace detail {\n\n" + e.text
    tail = "}  // namespace detail\n}  // namespace batched\n}  // namespace ref\n\n#undef PLM_CUDA\n#undef PLM_GRID_STRIDE\n"
    return head + body.rstrip() + "\n\n" + tail


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    repo = sys.argv[1]
    commit = sys.argv[2] if len(sys.argv) > 2 else "582d927"
    os.makedirs(OUT, exist_ok=True)
    for name, text in (("lbfgs_unconstrained_ref.cuh", single(repo, commit)),
                       ("batched_ref.cuh", batched(repo, commit))):
        with open(os.path.join(OUT, name), "w") as f:
            f.write(text)
        print("wrote", os.path.normpath(os.path.join(OUT, name)))


if __name__ == "__main__":
    main()
