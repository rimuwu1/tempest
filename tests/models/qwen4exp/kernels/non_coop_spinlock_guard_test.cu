// tests/models/qwen4exp/kernels/non_coop_spinlock_guard_test.cu - the Phase 1-3 guards keep the T == 1 fused reads off
// the non-cooperative cross-block spinlocks Windows HIP cannot make resident.  On Windows the hc_fp8_mix fused T == 1
// path is compiled out (#if !defined(_WIN32)) and shared_expert's t1 refuses (#if defined(_WIN32)); dec_moe_vram
// returns 0 blocks when cudaDevAttrCooperativeLaunch is 0.  A plain launch of a kernel whose blocks spin on each
// other's done[] counters (atomic < gridDim.x) has no residency guarantee, so any other work in flight - here a
// stream filling the SMs with a bounded busy kernel - would leave it deadlocking the queue.  This runs hc_fp8_mix and
// shared_expert at T == 1 beside that competing stream for 1,000 iterations: a guard that failed shows up as a hang.
//
//     build/non_coop_spinlock_guard_test
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <basalt/gpu/runtime.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace K = basalt::kernels;
using Clock = std::chrono::steady_clock;

#define CK(x)                                                      \
    do {                                                           \
        cudaError_t e_ = (x);                                      \
        if (e_ != cudaSuccess) {                                   \
            std::printf("non_coop_spinlock_guard_test: CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); \
            std::exit(1);                                          \
        }                                                          \
    } while (0)

// Occupies the SMs for a bounded time so a non-resident spin kernel could not finish; acc never hits 12345, so the
// loop is kept and nothing is written.
__global__ void hog_kernel(float* out, int iters) {
    float acc = 0.f;
    for (int i = 0; i < iters; ++i) acc = acc * 1.0000001f + 0.0000001f;
    if (threadIdx.x == 0 && acc == 12345.f) out[0] = acc;
}

namespace {
template <class V>
V* upload(const std::vector<V>& v) {
    V* d = nullptr;
    cudaMalloc(&d, v.size() * sizeof(V));
    cudaMemcpy(d, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice);
    return d;
}
uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("non_coop_spinlock_guard_test: no GPU device, skipped\n");
        return 77;
    }
    int coop = 0, sms = 0;
    CK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, 0));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
#if defined(_WIN32)
    const bool windows = true;
#else
    const bool windows = false;
#endif
    std::printf("non_coop_spinlock_guard_test: %s HIP, cooperative launch %s, %d SMs; guards: hc_fp8_mix fused T==1 "
                "%s, shared_expert t1 %s, dec_moe_vram %s\n",
                windows ? "Windows" : "non-Windows", coop ? "yes" : "no", sms,
                windows ? "compiled out" : "live", windows ? "refuses" : "live",
                coop ? "live (coop != 0)" : "refuses (coop == 0)");

    std::mt19937 rng(7);
    std::normal_distribution<float> ndist(0.f, 1.f);
    // ---- hc_fp8_mix at T == 1: synthetic E4M3 copies (hc_fp8_mix_parity's setup, one token) ----
    constexpr int H = 2048, S = 4, KT = H * S, R = 256;
    auto codes = [&](size_t n) {
        std::vector<uint8_t> c(n);
        for (auto& b : c) b = (uint8_t) ((rng() & 0x7f) % 0x78 | ((rng() & 1) << 7));
        return c;
    };
    auto scales = [&](size_t n) {
        std::vector<uint16_t> s(n);
        for (auto& v : s) v = bf16(0.002f + 0.001f * (rng() % 8));
        return s;
    };
    const std::vector<uint8_t> dc = codes((size_t) R * KT), uc = codes((size_t) KT * R);
    const std::vector<uint16_t> ds = scales(R), us = scales(KT);
    uint8_t* d_dc = upload(dc);
    uint8_t* d_uc = upload(uc);
    uint16_t* d_ds = upload(ds);
    uint16_t* d_us = upload(us);
    uint16_t *w_down = nullptr, *w_up = nullptr;   // the registry keys copies by the BF16 matrices' addresses
    CK(cudaMalloc(&w_down, 256));
    CK(cudaMalloc(&w_up, 256));
    K::hc_fp8_mix_register(w_down, d_dc, d_ds);
    K::hc_fp8_mix_register(w_up, d_uc, d_us);
    std::vector<float> Rin((size_t) KT), gain(KT);
    for (auto& v : Rin) v = ndist(rng);
    for (auto& g : gain) g = 1.f + ndist(rng) * 0.1f;
    float* d_R = upload(Rin);
    float* d_gain = upload(gain);
    float *d_Ro = nullptr, *d_mixed = nullptr;
    uint8_t* d_xq = nullptr;
    CK(cudaMalloc(&d_Ro, (size_t) KT * 4));
    CK(cudaMalloc(&d_mixed, (size_t) H * 4));
    CK(cudaMalloc(&d_xq, (size_t) (H / 32) * 36));
    K::HcFusedArgs a;
    a.T = 1;
    a.n_embd = H;
    a.R = d_R;
    a.R_out = d_Ro;
    a.w_norm = d_gain;
    a.w_down = w_down;
    a.w_up = w_up;
    a.mixed = d_mixed;
    a.xq = d_xq;

    // ---- shared_expert at T == 1: synthetic int8-row projections (krater_moe_parity's setup) ----
    constexpr int N = 2048, F = 512;
    auto i8 = [&](int rows, int n, float s) {
        std::vector<uint8_t> w((size_t) rows * n + rows * 4);
        for (size_t i = 0; i < (size_t) rows * n; ++i) w[i] = (uint8_t) (int8_t) (rng() % 256 - 128);
        for (int r = 0; r < rows; ++r) {
            const float v = s * (1.f + 0.3f * ndist(rng));
            std::memcpy(&w[(size_t) rows * n + 4 * r], &v, 4);
        }
        return upload(w);
    };
    K::NativeSharedWeights sw;
    sw.gate_type = sw.up_type = sw.down_type = K::kNativeI8Row;
    sw.gate_data = i8(F, N, 0.0004f);
    sw.up_data = i8(F, N, 0.0004f);
    sw.down_data = i8(N, F, 0.001f);
    std::vector<float> x1((size_t) N, 0.5f);
    float* dx = upload(x1);
    uint8_t* xq_sh = nullptr;
    CK(cudaMalloc(&xq_sh, (size_t) (N / 32) * 36));
    float *sg = nullptr, *sgate = nullptr, *sup = nullptr, *sout = nullptr;
    CK(cudaMalloc(&sg, 4));
    CK(cudaMalloc(&sgate, (size_t) F * 4));
    CK(cudaMalloc(&sup, (size_t) F * 4));
    CK(cudaMalloc(&sout, (size_t) N * 4));

    cudaStream_t sM, sC;
    CK(cudaStreamCreateWithFlags(&sM, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&sC, cudaStreamNonBlocking));
    CK(cudaMemset(sg, 0, 4));
    K::native_quantize_q8_1(dx, xq_sh, N, 1, sM);   // the shared expert reads x's q8_1 rows
    CK(cudaStreamSynchronize(sM));
    sw.q8_1 = xq_sh;
    sw.x_q8_ready = true;
    float* d_hog = nullptr;
    CK(cudaMalloc(&d_hog, 4));
    if (!K::hc_fp8_mix_read(a, sM)) {
        std::printf("non_coop_spinlock_guard_test: hc_fp8_mix has no copy for the synthetic matrices\n");
        return 1;
    }
    CK(cudaStreamSynchronize(sM));

    // ---- 1,000 iterations: the two T == 1 reads beside an SM-filling competing stream ----
    int hangs = 0;
    const int iters = 1000;
    for (int i = 0; i < iters && hangs == 0; ++i) {
        hog_kernel<<<sms * 4, 256, 0, sC>>>(d_hog, 200000);   // the competing stream occupies the SMs
        K::hc_fp8_mix_read(a, sM);
        K::shared_expert_multi(1, dx, sw, nullptr, sgate, sup, sg, sout, N, F, sM);
        const auto t0 = Clock::now();
        while (cudaStreamQuery(sM) == cudaErrorNotReady) {
            if (std::chrono::duration<double>(Clock::now() - t0).count() > 5.0) {
                ++hangs;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    CK(cudaStreamSynchronize(sC));   // drain the competing stream
    std::printf("non_coop_spinlock_guard_test: %d iterations beside a competing stream, %d hangs (must be 0)\n", iters,
                hangs);
    return hangs == 0 ? 0 : 1;
}