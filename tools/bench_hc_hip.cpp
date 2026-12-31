// tools/bench_hc_hip.cpp - Standalone HIP micro-benchmark & strict CPU FP64/FP32 oracle
// for Qwen4-35B-A3B hyper-connection FP8 mix read (src/models/qwen4exp/kernels/hc_fp8_mix.cu).
//
// Shape constants verified against:
//   - include/basalt/models/qwen4exp/shape.hpp:28  (kA3b: embd=2048, lr=256)
//   - src/models/qwen4exp/kernels/hc_fp8_mix.cu:39-42 (kHipWidth=2048, kHipStreams=4, kHipRank=256)
//
// Standalone build command (Windows, VS 18 vcvars64.bat + .rocm-win devel SDK):
//   hipcc -x hip -O3 -DNDEBUG -std=c++20 --offload-arch=gfx1201 \
//     -DBASALT_BACKEND_HIP=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 \
//     -Iinclude -Iinclude/basalt/gpu/hip_shim -Isrc \
//     --rocm-path=<ROCM> --rocm-device-lib-path=<ROCM>/lib/llvm/amdgcn/bitcode \
//     -isystem <ROCM>/include [-isystem <MSVC/SDK dirs on Windows>] \
//     tools/bench_hc_hip.cpp src/models/qwen4exp/kernels/hc_fp8_mix.cu \
//     -o bench_hc_hip.exe
//
// Usage:
//   bench_hc_hip.exe [--shapes 1,4,8,16] [--iters 100] [--warmup 60] [--json] [--verify-only] [--free-vram]

#include "basalt/gpu/runtime.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// hc_fp8_mix.cu references native_quantize_q8_1 only when a.xq != nullptr; this bench passes a.xq = nullptr.
namespace basalt::kernels {
void native_quantize_q8_1(const float*, void*, int, int, void*) {}
}  // namespace basalt::kernels

using basalt::kernels::HcFusedArgs;
using basalt::kernels::hc_fp8_mix_read;
using basalt::kernels::hc_fp8_mix_register;

namespace {

constexpr auto kShape = basalt::models::qwen4exp::kA3b;
constexpr int kEmbd = kShape.embd;         // 2048
constexpr int kStreams = 4;                // hc = 4
constexpr int kTotal = kEmbd * kStreams;   // 8192
constexpr int kRank = kShape.lr;           // 256
constexpr float kEps = 1e-6f;

constexpr double kTolROutAbs = 1e-4;
constexpr double kTolInjectAbs = 2e-2;
constexpr double kTolMixedAbs = 2.5e-2;
constexpr double kMinMixedCos = 0.9998;

#define HIP_CHECK(expr)                                                                     \
    do {                                                                                    \
        hipError_t _e = (expr);                                                             \
        if (_e != hipSuccess) {                                                             \
            std::fprintf(stderr, "HIP error %s:%d: %s (%d)\n", __FILE__, __LINE__,          \
                         hipGetErrorString(_e), (int) _e);                                  \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        const double u = (double) (next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return (float) (lo + (hi - lo) * u);
    }
    uint8_t random_finite_e4m3() {
        const uint64_t r = next_u64();
        const uint32_t sign = (uint32_t) ((r >> 63) & 1u);
        // Keep exponent in [2..10] so magnitudes stay in [0.0156, 3.75] without FP16/BF16 overflow.
        const uint32_t exp = 2u + (uint32_t) ((r >> 8) % 9u);
        const uint32_t mant = (uint32_t) ((r >> 16) & 7u);
        return (uint8_t) ((sign << 7) | (exp << 3) | mant);
    }
};

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float e4m3_to_f32(uint8_t c) {
    const uint32_t e = (c >> 3) & 0xfu;
    const uint32_t m = c & 0x7u;
    if (e == 0u) {
        const float v = (float) m * (1.0f / 512.0f);
        return (c & 0x80u) ? -v : v;
    }
    const uint32_t bits = ((uint32_t) (c & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

struct HostWeights {
    std::vector<uint8_t> down_codes;    // [kRank][kTotal]
    std::vector<uint16_t> down_scales;  // [kRank] (bf16)
    std::vector<uint8_t> up_codes;      // [kTotal][kRank]
    std::vector<uint16_t> up_scales;    // [kTotal] (bf16)
    std::vector<uint16_t> w_inject;     // [kStreams][kTotal] (bf16)
    std::vector<float> w_norm;          // [kTotal]
};

HostWeights make_weights(uint64_t seed) {
    Rng rng(seed);
    HostWeights w;
    w.down_codes.resize((size_t) kRank * kTotal);
    for (uint8_t& c : w.down_codes) c = rng.random_finite_e4m3();
    w.down_scales.resize(kRank);
    for (uint16_t& s : w.down_scales) s = f32_to_bf16(rng.uniform(0.02f, 0.08f));
    w.up_codes.resize((size_t) kTotal * kRank);
    for (uint8_t& c : w.up_codes) c = rng.random_finite_e4m3();
    w.up_scales.resize(kTotal);
    for (uint16_t& s : w.up_scales) s = f32_to_bf16(rng.uniform(0.04f, 0.15f));
    w.w_inject.resize((size_t) kStreams * kTotal);
    for (uint16_t& v : w.w_inject) v = f32_to_bf16(rng.uniform(-0.05f, 0.05f));
    w.w_norm.resize(kTotal);
    for (float& v : w.w_norm) v = rng.uniform(0.5f, 1.5f);
    return w;
}

struct HostInputs {
    std::vector<float> R;         // [T][kTotal]
    std::vector<float> bo_prev;   // [T][kEmbd]
    std::vector<float> inj_prev;  // [T][kStreams]
};

HostInputs make_inputs(int T, uint64_t seed) {
    Rng rng(seed);
    HostInputs in;
    in.R.resize((size_t) T * kTotal);
    for (float& v : in.R) v = rng.uniform(-0.8f, 0.8f);
    in.bo_prev.resize((size_t) T * kEmbd);
    for (float& v : in.bo_prev) v = rng.uniform(-0.5f, 0.5f);
    in.inj_prev.resize((size_t) T * kStreams);
    for (float& v : in.inj_prev) v = rng.uniform(-2.0f, 2.0f);
    return in;
}

struct CpuRef {
    std::vector<float> R_out;       // [T][kTotal]
    std::vector<float> inject_out;  // [T][kStreams]
    std::vector<float> mixed;       // [T][kEmbd]
};

CpuRef run_cpu_ref(const HostWeights& w, const HostInputs& in, int T) {
    CpuRef out;
    out.R_out.resize((size_t) T * kTotal);
    out.inject_out.resize((size_t) T * kStreams);
    out.mixed.resize((size_t) T * kEmbd);

    std::vector<double> xn_f((size_t) T * kTotal);
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < kStreams; ++s) {
            const size_t row = (size_t) t * kStreams + s;
            const double gate = 2.0 / (1.0 + std::exp(-0.25 * (double) in.inj_prev[row]));
            double sum_sq = 0.0;
            for (int d = 0; d < kEmbd; ++d) {
                const double r_new = (double) in.R[row * kEmbd + d] + (double) in.bo_prev[(size_t) t * kEmbd + d] * gate;
                out.R_out[row * kEmbd + d] = (float) r_new;
                sum_sq += r_new * r_new;
            }
            const double inv = 1.0 / std::sqrt(sum_sq / (double) kEmbd + (double) kEps);
            for (int d = 0; d < kEmbd; ++d) {
                const float xval = (float) ((double) out.R_out[row * kEmbd + d] * inv * (double) w.w_norm[(size_t) s * kEmbd + d]);
                xn_f[row * kEmbd + d] = (double) bf16_to_f32(f32_to_bf16(xval));
            }
        }
    }

    std::vector<double> lo((size_t) T * kRank);
    for (int t = 0; t < T; ++t) {
        const double* xt = xn_f.data() + (size_t) t * kTotal;
        for (int s = 0; s < kStreams; ++s) {
            const uint16_t* wi = w.w_inject.data() + (size_t) s * kTotal;
            double acc = 0.0;
            for (int k = 0; k < kTotal; ++k) acc += (double) bf16_to_f32(wi[k]) * xt[k];
            out.inject_out[(size_t) t * kStreams + s] = (float) acc;
        }
        for (int r = 0; r < kRank; ++r) {
            const uint8_t* dc = w.down_codes.data() + (size_t) r * kTotal;
            double acc = 0.0;
            for (int k = 0; k < kTotal; ++k) acc += (double) e4m3_to_f32(dc[k]) * xt[k];
            const double z = acc * ((double) bf16_to_f32(w.down_scales[r]) * 0.25);
            lo[(size_t) t * kRank + r] = z / (1.0 + std::exp(-z));
        }
    }

    for (int t = 0; t < T; ++t) {
        const double* lt = lo.data() + (size_t) t * kRank;
        const double* xt = xn_f.data() + (size_t) t * kTotal;
        for (int d = 0; d < kEmbd; ++d) {
            double gsum = 0.0;
            for (int s = 0; s < kStreams; ++s) {
                const int n = s * kEmbd + d;
                const uint8_t* uc = w.up_codes.data() + (size_t) n * kRank;
                double acc = 0.0;
                for (int r = 0; r < kRank; ++r) acc += (double) e4m3_to_f32(uc[r]) * lt[r];
                const double sig = 1.0 / (1.0 + std::exp(-(acc * (double) bf16_to_f32(w.up_scales[n]))));
                gsum += xt[n] * sig;
            }
            out.mixed[(size_t) t * kEmbd + d] = (float) (0.25 * gsum);
        }
    }
    return out;
}

size_t bytes_moved_for_T(int T) {
    size_t b = 0;
    b += (size_t) T * kTotal * sizeof(float);               // read R
    b += (size_t) T * kTotal * sizeof(float);               // write R_out
    b += (size_t) T * kEmbd * sizeof(float);                // read bo_prev
    b += (size_t) T * kStreams * sizeof(float);             // read inj_prev
    b += (size_t) kTotal * sizeof(float);                   // read w_norm
    b += (size_t) kRank * kTotal * sizeof(uint8_t);         // read down_codes
    b += (size_t) kRank * sizeof(uint16_t);                 // read down_scales
    b += (size_t) kStreams * kTotal * sizeof(uint16_t);     // read w_inject
    b += (size_t) kTotal * kRank * sizeof(uint8_t);         // read up_codes
    b += (size_t) kTotal * sizeof(uint16_t);                // read up_scales
    b += (size_t) T * kStreams * sizeof(float);             // write inject_out
    b += (size_t) T * kEmbd * sizeof(float);                // write mixed
    return b;
}

struct OracleMetrics {
    bool pass = false;
    bool finite = true;
    double max_r_err = 0.0;
    double max_inj_err = 0.0;
    double max_mixed_err = 0.0;
    double cos_mixed = 0.0;
    std::string fail_reason;
};

struct ShapeResult {
    int T = 0;
    double median_us = 0.0;
    double min_us = 0.0;
    double max_us = 0.0;
    size_t bytes = 0;
    double gbps = 0.0;
    OracleMetrics oracle;
};

template <typename T>
T* dalloc(size_t count) {
    T* p = nullptr;
    HIP_CHECK(hipMalloc(&p, count * sizeof(T)));
    return p;
}

struct DevWeights {
    uint8_t* down_codes = nullptr;
    uint16_t* down_scales = nullptr;
    uint8_t* up_codes = nullptr;
    uint16_t* up_scales = nullptr;
    uint16_t* w_inject = nullptr;
    float* w_norm = nullptr;

    void init(const HostWeights& w) {
        down_codes = dalloc<uint8_t>(w.down_codes.size());
        down_scales = dalloc<uint16_t>(w.down_scales.size());
        up_codes = dalloc<uint8_t>(w.up_codes.size());
        up_scales = dalloc<uint16_t>(w.up_scales.size());
        w_inject = dalloc<uint16_t>(w.w_inject.size());
        w_norm = dalloc<float>(w.w_norm.size());
        HIP_CHECK(hipMemcpy(down_codes, w.down_codes.data(), w.down_codes.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(down_scales, w.down_scales.data(), w.down_scales.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(up_codes, w.up_codes.data(), w.up_codes.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(up_scales, w.up_scales.data(), w.up_scales.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(w_inject, w.w_inject.data(), w.w_inject.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(w_norm, w.w_norm.data(), w.w_norm.size() * sizeof(float), hipMemcpyHostToDevice));
        hc_fp8_mix_register(down_codes, down_codes, down_scales);
        hc_fp8_mix_register(up_codes, up_codes, up_scales);
    }

    void free_all() {
        HIP_CHECK(hipFree(down_codes));
        HIP_CHECK(hipFree(down_scales));
        HIP_CHECK(hipFree(up_codes));
        HIP_CHECK(hipFree(up_scales));
        HIP_CHECK(hipFree(w_inject));
        HIP_CHECK(hipFree(w_norm));
    }
};

OracleMetrics verify_shape(const HostWeights& hw, const DevWeights& dw, int T, uint64_t seed) {
    OracleMetrics m;
    const HostInputs in = make_inputs(T, seed);
    const CpuRef ref = run_cpu_ref(hw, in, T);

    float* d_R = dalloc<float>(in.R.size());
    float* d_R_out = dalloc<float>(in.R.size());
    float* d_bo = dalloc<float>(in.bo_prev.size());
    float* d_inj_prev = dalloc<float>(in.inj_prev.size());
    float* d_inj_out = dalloc<float>((size_t) T * kStreams);
    float* d_mixed = dalloc<float>((size_t) T * kEmbd);

    HIP_CHECK(hipMemcpy(d_R, in.R.data(), in.R.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_bo, in.bo_prev.data(), in.bo_prev.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_inj_prev, in.inj_prev.data(), in.inj_prev.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_R_out, 0, in.R.size() * sizeof(float)));
    HIP_CHECK(hipMemset(d_inj_out, 0, (size_t) T * kStreams * sizeof(float)));
    HIP_CHECK(hipMemset(d_mixed, 0, (size_t) T * kEmbd * sizeof(float)));

    HcFusedArgs a{};
    a.T = T;
    a.n_embd = kEmbd;
    a.R = d_R;
    a.R_out = d_R_out;
    a.apply = true;
    a.bo_prev = d_bo;
    a.inj_prev = d_inj_prev;
    a.w_norm = dw.w_norm;
    a.w_down = reinterpret_cast<const uint16_t*>(dw.down_codes);
    a.w_up = reinterpret_cast<const uint16_t*>(dw.up_codes);
    a.w_inject = dw.w_inject;
    a.eps = kEps;
    a.inject_out = d_inj_out;
    a.mixed = d_mixed;
    a.xq = nullptr;

    if (!hc_fp8_mix_read(a, nullptr)) {
        m.fail_reason = "hc_fp8_mix_read returned false";
        HIP_CHECK(hipFree(d_R));
        HIP_CHECK(hipFree(d_R_out));
        HIP_CHECK(hipFree(d_bo));
        HIP_CHECK(hipFree(d_inj_prev));
        HIP_CHECK(hipFree(d_inj_out));
        HIP_CHECK(hipFree(d_mixed));
        return m;
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> h_R_out(in.R.size());
    std::vector<float> h_inj_out((size_t) T * kStreams);
    std::vector<float> h_mixed((size_t) T * kEmbd);
    HIP_CHECK(hipMemcpy(h_R_out.data(), d_R_out, h_R_out.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_inj_out.data(), d_inj_out, h_inj_out.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_mixed.data(), d_mixed, h_mixed.size() * sizeof(float), hipMemcpyDeviceToHost));

    for (size_t i = 0; i < h_R_out.size(); ++i) {
        if (!std::isfinite(h_R_out[i])) { m.finite = false; m.fail_reason = "non-finite R_out"; break; }
        m.max_r_err = std::max(m.max_r_err, std::fabs((double) h_R_out[i] - (double) ref.R_out[i]));
    }
    if (m.finite) {
        for (size_t i = 0; i < h_inj_out.size(); ++i) {
            if (!std::isfinite(h_inj_out[i])) { m.finite = false; m.fail_reason = "non-finite inject_out"; break; }
            m.max_inj_err = std::max(m.max_inj_err, std::fabs((double) h_inj_out[i] - (double) ref.inject_out[i]));
        }
    }
    double dot = 0.0, na = 0.0, nb = 0.0;
    if (m.finite) {
        for (size_t i = 0; i < h_mixed.size(); ++i) {
            if (!std::isfinite(h_mixed[i])) { m.finite = false; m.fail_reason = "non-finite mixed"; break; }
            const double g = (double) h_mixed[i];
            const double r = (double) ref.mixed[i];
            m.max_mixed_err = std::max(m.max_mixed_err, std::fabs(g - r));
            dot += g * r;
            na += g * g;
            nb += r * r;
        }
    }
    m.cos_mixed = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;

    HIP_CHECK(hipFree(d_R));
    HIP_CHECK(hipFree(d_R_out));
    HIP_CHECK(hipFree(d_bo));
    HIP_CHECK(hipFree(d_inj_prev));
    HIP_CHECK(hipFree(d_inj_out));
    HIP_CHECK(hipFree(d_mixed));

    if (!m.finite) return m;
    if (m.max_r_err > kTolROutAbs) m.fail_reason = "R_out err exceeds tolerance";
    else if (m.max_inj_err > kTolInjectAbs) m.fail_reason = "inject_out err exceeds tolerance";
    else if (m.max_mixed_err > kTolMixedAbs) m.fail_reason = "mixed err exceeds tolerance";
    else if (m.cos_mixed < kMinMixedCos) m.fail_reason = "mixed cosine similarity below threshold";
    else m.pass = true;
    return m;
}

ShapeResult bench_shape(const HostWeights& hw, const DevWeights& dw, int T, int warmup, int iters, uint64_t seed) {
    ShapeResult res;
    res.T = T;
    res.bytes = bytes_moved_for_T(T);
    res.oracle = verify_shape(hw, dw, T, seed);
    if (!res.oracle.pass) return res;

    const HostInputs in = make_inputs(T, seed ^ 0x9e3779b97f4a7c15ull);
    float* d_R = dalloc<float>(in.R.size());
    float* d_R_out = dalloc<float>(in.R.size());
    float* d_bo = dalloc<float>(in.bo_prev.size());
    float* d_inj_prev = dalloc<float>(in.inj_prev.size());
    float* d_inj_out = dalloc<float>((size_t) T * kStreams);
    float* d_mixed = dalloc<float>((size_t) T * kEmbd);

    HIP_CHECK(hipMemcpy(d_R, in.R.data(), in.R.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_bo, in.bo_prev.data(), in.bo_prev.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_inj_prev, in.inj_prev.data(), in.inj_prev.size() * sizeof(float), hipMemcpyHostToDevice));

    HcFusedArgs a{};
    a.T = T;
    a.n_embd = kEmbd;
    a.R = d_R;
    a.R_out = d_R_out;
    a.apply = true;
    a.bo_prev = d_bo;
    a.inj_prev = d_inj_prev;
    a.w_norm = dw.w_norm;
    a.w_down = reinterpret_cast<const uint16_t*>(dw.down_codes);
    a.w_up = reinterpret_cast<const uint16_t*>(dw.up_codes);
    a.w_inject = dw.w_inject;
    a.eps = kEps;
    a.inject_out = d_inj_out;
    a.mixed = d_mixed;
    a.xq = nullptr;

    hipEvent_t ev_s = nullptr, ev_e = nullptr;
    HIP_CHECK(hipEventCreate(&ev_s));
    HIP_CHECK(hipEventCreate(&ev_e));

    for (int i = 0; i < warmup; ++i) {
        if (!hc_fp8_mix_read(a, nullptr)) {
            res.oracle.pass = false;
            res.oracle.fail_reason = "hc_fp8_mix_read returned false during warmup";
            break;
        }
    }
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<double> samples_us;
    samples_us.reserve(iters);
    if (res.oracle.pass) {
        for (int i = 0; i < iters; ++i) {
            HIP_CHECK(hipEventRecord(ev_s, nullptr));
            hc_fp8_mix_read(a, nullptr);
            HIP_CHECK(hipEventRecord(ev_e, nullptr));
            HIP_CHECK(hipEventSynchronize(ev_e));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, ev_s, ev_e));
            samples_us.push_back((double) ms * 1000.0);
        }
        std::sort(samples_us.begin(), samples_us.end());
        res.min_us = samples_us.front();
        res.max_us = samples_us.back();
        res.median_us = (samples_us.size() & 1)
                            ? samples_us[samples_us.size() / 2]
                            : 0.5 * (samples_us[samples_us.size() / 2 - 1] + samples_us[samples_us.size() / 2]);
        res.gbps = (double) res.bytes / (res.median_us * 1e-6) / 1e9;
    }

    HIP_CHECK(hipEventDestroy(ev_s));
    HIP_CHECK(hipEventDestroy(ev_e));
    HIP_CHECK(hipFree(d_R));
    HIP_CHECK(hipFree(d_R_out));
    HIP_CHECK(hipFree(d_bo));
    HIP_CHECK(hipFree(d_inj_prev));
    HIP_CHECK(hipFree(d_inj_out));
    HIP_CHECK(hipFree(d_mixed));
    return res;
}

std::vector<int> parse_shapes(const char* s) {
    std::vector<int> out;
    const char* p = s;
    while (*p) {
        char* end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end == p) break;
        if (v >= 1 && v <= 512) out.push_back((int) v);
        p = end;
        if (*p == ',') ++p;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> shapes = {1, 4, 8, 16};
    int iters = 100;
    int warmup = 60;
    bool json = false;
    bool verify_only = false;
    bool free_vram_only = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--shapes") == 0 && i + 1 < argc) shapes = parse_shapes(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = std::max(0, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--json") == 0) json = true;
        else if (std::strcmp(argv[i], "--verify-only") == 0) verify_only = true;
        else if (std::strcmp(argv[i], "--free-vram") == 0) free_vram_only = true;
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 1;
        }
    }
    if (shapes.empty()) {
        std::fprintf(stderr, "No valid shapes specified (valid range 1..512)\n");
        return 1;
    }

    size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    if (free_vram_only) {
        if (json) {
            std::printf("{\"free_vram_mib\":%.1f,\"total_vram_mib\":%.1f}\n",
                        (double) free_b / (1024.0 * 1024.0), (double) total_b / (1024.0 * 1024.0));
        } else {
            std::printf("VRAM free=%.1f MiB / total=%.1f MiB\n",
                        (double) free_b / (1024.0 * 1024.0), (double) total_b / (1024.0 * 1024.0));
        }
        return 0;
    }

    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));

    const HostWeights hw = make_weights(0x20261231ull);
    DevWeights dw{};
    dw.init(hw);

    std::vector<ShapeResult> results;
    bool all_pass = true;
    for (int T : shapes) {
        const uint64_t seed = 0x20261231ull + (uint64_t) T * 1009ull;
        ShapeResult r;
        if (verify_only) {
            r.T = T;
            r.bytes = bytes_moved_for_T(T);
            r.oracle = verify_shape(hw, dw, T, seed);
        } else {
            r = bench_shape(hw, dw, T, warmup, iters, seed);
        }
        if (!r.oracle.pass) all_pass = false;
        results.push_back(r);
        if (!r.oracle.pass) break;
    }

    dw.free_all();

    if (json) {
        std::printf("{\n");
        std::printf("  \"arch\": \"%s\",\n", prop.gcnArchName);
        std::printf("  \"device\": \"%s\",\n", prop.name);
        std::printf("  \"iters\": %d,\n", iters);
        std::printf("  \"warmup\": %d,\n", warmup);
        std::printf("  \"free_vram_mib\": %.1f,\n", (double) free_b / (1024.0 * 1024.0));
        std::printf("  \"total_vram_mib\": %.1f,\n", (double) total_b / (1024.0 * 1024.0));
        std::printf("  \"shape\": {\"name\":\"kA3b_hc_fp8_mix\",\"n_embd\":%d,\"hc\":%d,\"hc_lr\":%d,\"eps\":%.8g},\n",
                    kEmbd, kStreams, kRank, (double) kEps);
        std::printf("  \"oracle_pass\": %s,\n", all_pass ? "true" : "false");
        std::printf("  \"results\": [\n");
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            std::printf("    {\"T\":%d,\"oracle_pass\":%s,\"finite\":%s,\"median_us\":%.4f,\"min_us\":%.4f,\"max_us\":%.4f,\"bytes\":%zu,\"gbps\":%.2f,\"max_r_err\":%.3e,\"max_inj_err\":%.3e,\"max_mixed_err\":%.3e,\"cos_mixed\":%.8f,\"fail_reason\":\"%s\"}%s\n",
                        r.T, r.oracle.pass ? "true" : "false", r.oracle.finite ? "true" : "false",
                        r.median_us, r.min_us, r.max_us, r.bytes, r.gbps,
                        r.oracle.max_r_err, r.oracle.max_inj_err, r.oracle.max_mixed_err,
                        r.oracle.cos_mixed, r.oracle.fail_reason.c_str(),
                        (i + 1 < results.size()) ? "," : "");
        }
        std::printf("  ]\n}\n");
    } else {
        std::printf("Device: %s (%s) | free=%.1f/%.1f MiB\n",
                    prop.name, prop.gcnArchName,
                    (double) free_b / (1024.0 * 1024.0), (double) total_b / (1024.0 * 1024.0));
        std::printf("Shape: Qwen4-35B-A3B hc_fp8_mix (n_embd=%d hc=%d hc_lr=%d eps=%.1e) warmup=%d iters=%d\n",
                    kEmbd, kStreams, kRank, (double) kEps, warmup, iters);
        for (const auto& r : results) {
            std::printf("  T=%d oracle=%s | median=%.3f us (min=%.3f max=%.3f) | bytes=%zu | eff_bw=%.2f GB/s\n",
                        r.T, r.oracle.pass ? "PASS" : "FAIL",
                        r.median_us, r.min_us, r.max_us, r.bytes, r.gbps);
            std::printf("       errs: R_out=%.2e inject=%.2e mixed=%.2e cos=%.7f%s%s\n",
                        r.oracle.max_r_err, r.oracle.max_inj_err, r.oracle.max_mixed_err, r.oracle.cos_mixed,
                        r.oracle.fail_reason.empty() ? "" : " | REASON: ",
                        r.oracle.fail_reason.c_str());
        }
        std::printf("Overall oracle: %s\n", all_pass ? "PASS" : "FAIL");
    }

    return all_pass ? 0 : 2;
}
