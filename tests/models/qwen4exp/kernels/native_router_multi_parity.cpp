// tests/models/qwen4exp/kernels/native_router_multi_parity.cpp - the fused small-window router
// (native_router_bf16_pair_plan_multi, native_router.cu: BF16 router GEMV + shared-expert gate GEMV + resident plan in
// one launch) against the two-launch reference it is contracted to be bit-exact with: bf16_gemv_fp32_mmvf_pair (the
// logits and the gate) followed by native_router_plan (the ids, the weights and the plan).  T = 2..8 over many
// iterations, random activations, every expert resident; the ids, the weights and the plan are poisoned before every
// launch on both sides, so a launch whose last block never runs - the g_hip_route_pair_done counter not reset cleanly,
// the Phase 1-3 fix at native_router.cu:1090 - leaves poison behind and fails the compare.
//
//     build/native_router_multi_parity [iters]
//
// The dispatch picks hip_router_bf16_pair_plan_multi_gfx11_kernel on gfx11 (n_in == 2048, n_tok >= 3) and the generic
// hip_router_bf16_pair_plan_multi_kernel elsewhere; both are the same contract, and this exercises whichever the
// device's arch selects through the public entry point.
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/kernels/bf16_gemv.hpp"

#include <basalt/gpu/runtime.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = basalt::kernels;

#define CK(x)                                              \
    do {                                                   \
        cudaError_t e_ = (x);                              \
        if (e_ != cudaSuccess) {                           \
            std::printf("native_router_multi_parity: CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); \
            std::exit(1);                                  \
        }                                                  \
    } while (0)

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 1000;
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("native_router_multi_parity: no GPU device, skipped\n");
        return 77;
    }
    constexpr int NE = 256, KK = 8, NIN = 2048, TMAX = 8;
    const long long capx = (long long) TMAX * KK;   // at most 8 tokens * 8 picks = 64 entries
    const size_t plan_words = (size_t) (((4 + (capx + 1) + 2 * capx) + 1) & ~1ll) + 4 * capx + 8;
    std::mt19937 rng(20260401);
    std::normal_distribution<float> nrm(0.f, 1.f);
    auto bf16 = [](float x) {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
    };
    auto upload = [](const void* h, size_t bytes) {
        void* d = nullptr;
        cudaMalloc(&d, bytes);
        cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice);
        return d;
    };

    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    // the weights once; the activations change every iteration
    std::vector<uint16_t> w0((size_t) NE * NIN), w1((size_t) NIN);
    for (auto& v : w0) v = bf16(nrm(rng) * 0.05f);
    for (auto& v : w1) v = bf16(nrm(rng) * 0.05f);
    uint16_t *d_w0 = (uint16_t*) upload(w0.data(), w0.size() * 2), *d_w1 = (uint16_t*) upload(w1.data(), w1.size() * 2);
    std::vector<int32_t> res(NE);
    for (int e = 0; e < NE; ++e) res[e] = e;   // every expert resident, in its own slot
    int32_t* d_res = (int32_t*) upload(res.data(), res.size() * 4);
    const uint8_t* cache_base = (const uint8_t*) (uintptr_t) 0x10000000ull;

    float *d_x = nullptr, *d_logits = nullptr, *d_gate = nullptr, *d_lref = nullptr, *d_gref = nullptr, *d_wts = nullptr,
          *d_wref = nullptr;
    int32_t *d_ids = nullptr, *d_iref = nullptr, *d_plan = nullptr, *d_planref = nullptr;
    uint32_t *d_err = nullptr, *d_errref = nullptr;
    CK(cudaMalloc(&d_x, (size_t) TMAX * NIN * 4));
    CK(cudaMalloc(&d_logits, (size_t) TMAX * NE * 4));
    CK(cudaMalloc(&d_gate, (size_t) TMAX * 4));
    CK(cudaMalloc(&d_lref, (size_t) TMAX * NE * 4));
    CK(cudaMalloc(&d_gref, (size_t) TMAX * 4));
    CK(cudaMalloc(&d_ids, (size_t) TMAX * KK * 4));
    CK(cudaMalloc(&d_iref, (size_t) TMAX * KK * 4));
    CK(cudaMalloc(&d_wts, (size_t) TMAX * KK * 4));
    CK(cudaMalloc(&d_wref, (size_t) TMAX * KK * 4));
    CK(cudaMalloc(&d_plan, plan_words * 4));
    CK(cudaMalloc(&d_planref, plan_words * 4));
    CK(cudaMalloc(&d_err, 4));
    CK(cudaMalloc(&d_errref, 4));

    long bad = 0, runs = 0;
    std::vector<float> x((size_t) TMAX * NIN);
    std::vector<float> lg((size_t) TMAX * NE), lr((size_t) TMAX * NE), gt(TMAX), gr(TMAX);
    std::vector<int32_t> id((size_t) TMAX * KK), ir((size_t) TMAX * KK);
    std::vector<float> wt((size_t) TMAX * KK), wr((size_t) TMAX * KK);
    std::vector<int32_t> pl(plan_words), pr(plan_words);
    for (int it = 0; it < iters; ++it) {
        const int T = 2 + it % (TMAX - 1);   // 2..8
        for (size_t i = 0; i < (size_t) T * NIN; ++i) x[i] = nrm(rng);
        CK(cudaMemcpy(d_x, x.data(), (size_t) T * NIN * 4, cudaMemcpyHostToDevice));
        // poison the reset-sensitive outputs on both sides: a launch whose last block never runs leaves them poison
        CK(cudaMemset(d_ids, 0x5a, (size_t) T * KK * 4));
        CK(cudaMemset(d_wts, 0x5a, (size_t) T * KK * 4));
        CK(cudaMemset(d_plan, 0x5a, plan_words * 4));
        CK(cudaMemset(d_iref, 0x5a, (size_t) T * KK * 4));
        CK(cudaMemset(d_wref, 0x5a, (size_t) T * KK * 4));
        CK(cudaMemset(d_planref, 0x5a, plan_words * 4));
        CK(cudaMemset(d_err, 0, 4));
        CK(cudaMemset(d_errref, 0, 4));
        K::ResidentPlanArgs pa;
        pa.res = d_res; pa.n_expert = NE; pa.cache_base = cache_base; pa.blob = 4096; pa.plan = d_plan;
        pa.capx = capx; pa.plan_err = d_err;
        K::ResidentPlanArgs prf;
        prf.res = d_res; prf.n_expert = NE; prf.cache_base = cache_base; prf.blob = 4096; prf.plan = d_planref;
        prf.capx = capx; prf.plan_err = d_errref;
        // the fused launch under test
        K::native_router_bf16_pair_plan_multi(d_x, d_w0, d_logits, NE, d_w1, d_gate, NIN, T, d_ids, d_wts, KK, true, pa, s);
        // the reference: the pair GEMV (logits + gate), then the plan over those logits
        K::bf16_gemv_fp32_mmvf_pair(d_x, NIN, d_w0, d_lref, NE, NE, d_w1, d_gref, 1, 1, NIN, T, s);
        K::native_router_plan(d_lref, d_iref, d_wref, T, NE, KK, true, prf, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(lr.data(), d_lref, (size_t) T * NE * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(lg.data(), d_logits, (size_t) T * NE * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gr.data(), d_gref, (size_t) T * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gt.data(), d_gate, (size_t) T * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ir.data(), d_iref, (size_t) T * KK * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(id.data(), d_ids, (size_t) T * KK * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wr.data(), d_wref, (size_t) T * KK * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wt.data(), d_wts, (size_t) T * KK * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(pr.data(), d_planref, plan_words * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(pl.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost));
        uint32_t e0 = 0, e1 = 0;
        CK(cudaMemcpy(&e0, d_err, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&e1, d_errref, 4, cudaMemcpyDeviceToHost));
        ++runs;
        bad += std::memcmp(lg.data(), lr.data(), (size_t) T * NE * 4) != 0
               || std::memcmp(gt.data(), gr.data(), (size_t) T * 4) != 0
               || id != ir || wt != wr || pl != pr || e0 != e1;
    }
    std::printf("native_router_multi_parity: %ld runs (T=2..8), %ld mismatches (must be 0)\n", runs, bad);
    return bad == 0 ? 0 : 1;
}