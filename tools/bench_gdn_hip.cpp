// tools/bench_gdn_hip.cpp - Standalone HIP micro-benchmark & strict CPU FP32 oracle for Qwen4-35B-A3B GDN decode.
//
// Shape constants verified against:
//   - include/basalt/models/qwen4exp/shape.hpp:28  (kA3b{2048, 16, 32, 128, 512, 256})
//   - src/models/qwen4exp/decode/verify/common.hpp:13 (constexpr float EPS = 1e-6f)
//   - Swift-Qwen4-35B-A3B-NVFP4.basalt meta.gguf_kv["qwen4exp.ssm.output_gate_activation"] = "sigmoid"
//
// Standalone build command (Windows, VS 18 vcvars64.bat + .rocm-win devel SDK):
//   hipcc -x hip -O3 -DNDEBUG -std=c++20 --offload-arch=gfx1201 \
//     -DBASALT_BACKEND_HIP=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 \
//     -Iinclude -Iinclude/basalt/gpu/hip_shim -Isrc \
//     --rocm-path=<ROCM> --rocm-device-lib-path=<ROCM>/lib/llvm/amdgcn/bitcode \
//     -isystem <ROCM>/include [-isystem <MSVC/SDK dirs on Windows>] \
//     tools/bench_gdn_hip.cpp src/models/qwen4exp/kernels/gdn_dec_hip.cu \
//     -o bench_gdn_hip.exe
//
// Usage:
//   bench_gdn_hip.exe [--shapes 1,4,8] [--iters 60] [--warmup 10] [--layers 30] [--json] [--verify-only] [--free-vram]

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/models/qwen4exp/kernels/gdn_dec_hip.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using basalt::kernels::DecRecArgs;
using basalt::kernels::GdnGate;
using basalt::kernels::Q81Fm;
using basalt::kernels::dec_gdn_rec_hip;
using basalt::kernels::dec_gdn_rec_hip_supported;

static_assert(sizeof(Q81Fm) == 36, "Q81Fm must be 4-byte half2 ds + 32-byte int8 qs");

namespace {

// Verified Qwen4-35B-A3B (kA3b) constants from shape.hpp:28 & verify/common.hpp:13.
constexpr auto kShape = basalt::models::qwen4exp::kA3b;
constexpr int kStateDim = 128;
constexpr int kDConv = 4;
constexpr int kHistLen = kDConv - 1;
constexpr int kEmbd = kShape.embd;         // 2048
constexpr int kHk = 16;                    // shape.hpp:16
constexpr int kHv = kShape.gdn_v;          // 32
constexpr int kC = kShape.conv();          // 2*128*16 + 128*32 = 8192
constexpr int kValueDim = kShape.value();  // 128*32 = 4096
constexpr float kEps = 1e-6f;              // verify/common.hpp:13
constexpr GdnGate kGateAct = GdnGate::Sigmoid;

constexpr size_t kStateFloats = (size_t) kStateDim * kHv * kStateDim;  // 2,097,152 B = 2 MiB
constexpr size_t kHistFloats = (size_t) kC * kHistLen;                 //    98,304 B = 96 KiB
constexpr size_t kStateHistFloats = kStateFloats + kHistFloats;

// Tight CPU FP32 vs GPU HIP tolerances (hard-fail before timing on any NaN/Inf or mismatch).
constexpr double kTolStateAbs = 1e-4;
constexpr double kTolHistAbs = 1e-6;
constexpr double kTolHAbs = 1e-4;
constexpr double kTolGateAbs = 1e-4;
constexpr double kTolBetaAbs = 1e-4;
constexpr double kTolYqVsFp32Abs = 2.5e-2;
constexpr double kTolYqVsQ81Abs = 2.5e-2;
constexpr double kTolDsSumAbs = 1e-2;
constexpr double kMinYqCos = 0.9999;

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

uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t) (sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7bffu);  // clamp to finite half max
    uint32_t out = sign | ((uint32_t) exp << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (out & 1u))) ++out;
    return (uint16_t) out;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03ffu;
            out = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

void unpack_q81_ds(const Q81Fm& b, float& d, float& sum) {
    uint16_t raw[2] = {0, 0};
    std::memcpy(raw, &b.ds, 4);
    d = f16_to_f32(raw[0]);
    sum = f16_to_f32(raw[1]);
}

float cpu_q81_quant_dequant(const float* v32, float& d_out, float& sum_out) {
    float amax = 0.0f, sum = 0.0f;
    for (int i = 0; i < 32; ++i) {
        amax = std::fmax(amax, std::fabs(v32[i]));
        sum += v32[i];
    }
    const float d_raw = std::fmin(amax / 127.0f, 65504.0f);
    const float sum_clamped = std::fabs(sum) > 65504.0f ? std::copysign(65504.0f, sum) : sum;
    d_out = f16_to_f32(f32_to_f16(d_raw));
    sum_out = f16_to_f32(f32_to_f16(sum_clamped));
    return d_raw;
}

struct HostInputs {
    std::vector<float> state_hist;  // kStateHistFloats
    std::vector<float> qkv;         // T * kC
    std::vector<float> conv_w;      // kC * 4
    std::vector<float> x;           // T * kEmbd
    std::vector<uint16_t> w_alpha;  // kHv * kEmbd (bf16)
    std::vector<uint16_t> w_beta;   // kHv * kEmbd (bf16)
    std::vector<float> dt;          // kHv
    std::vector<float> ssm_a;       // kHv
    std::vector<float> z;           // T * kValueDim
    std::vector<float> gamma;       // kStateDim
};

HostInputs make_inputs(int T, uint64_t seed) {
    Rng rng(seed);
    HostInputs in;
    in.state_hist.resize(kStateHistFloats);
    for (size_t i = 0; i < kStateFloats; ++i) in.state_hist[i] = rng.uniform(-0.25f, 0.25f);
    for (size_t i = 0; i < kHistFloats; ++i) in.state_hist[kStateFloats + i] = rng.uniform(-0.5f, 0.5f);
    in.qkv.resize((size_t) T * kC);
    for (float& v : in.qkv) v = rng.uniform(-1.0f, 1.0f);
    in.conv_w.resize((size_t) kC * kDConv);
    for (float& v : in.conv_w) v = rng.uniform(-0.3f, 0.3f);
    in.x.resize((size_t) T * kEmbd);
    for (float& v : in.x) v = rng.uniform(-0.5f, 0.5f);
    in.w_alpha.resize((size_t) kHv * kEmbd);
    in.w_beta.resize((size_t) kHv * kEmbd);
    for (uint16_t& v : in.w_alpha) v = f32_to_bf16(rng.uniform(-0.08f, 0.08f));
    for (uint16_t& v : in.w_beta) v = f32_to_bf16(rng.uniform(-0.08f, 0.08f));
    in.dt.resize(kHv);
    in.ssm_a.resize(kHv);
    for (int h = 0; h < kHv; ++h) {
        in.dt[h] = rng.uniform(-1.0f, 1.0f);
        in.ssm_a[h] = rng.uniform(-0.5f, -0.02f);  // negative decay rate
    }
    in.z.resize((size_t) T * kValueDim);
    for (float& v : in.z) v = rng.uniform(-1.5f, 1.5f);
    in.gamma.resize(kStateDim);
    for (float& v : in.gamma) v = rng.uniform(0.5f, 1.5f);
    return in;
}

struct CpuRef {
    std::vector<float> state_hist;  // updated state + hist
    std::vector<float> h;           // T * kC
    std::vector<float> gate;        // T * kHv
    std::vector<float> beta;        // T * kHv
    std::vector<float> y_fp32;      // T * kValueDim
    std::vector<float> y_q81_deq;   // T * kValueDim
    std::vector<float> ds_sum;      // T * (kValueDim / 32)
};

CpuRef run_cpu_ref(const HostInputs& in, int T, bool in_place) {
    CpuRef out;
    out.state_hist = in.state_hist;
    out.h.assign((size_t) T * kC, 0.0f);
    out.gate.assign((size_t) T * kHv, 0.0f);
    out.beta.assign((size_t) T * kHv, 0.0f);
    out.y_fp32.assign((size_t) T * kValueDim, 0.0f);
    out.y_q81_deq.assign((size_t) T * kValueDim, 0.0f);
    out.ds_sum.assign((size_t) T * (kValueDim / 32), 0.0f);

    const float* hist_in = in.state_hist.data() + kStateFloats;
    float* state = out.state_hist.data();
    float* hist_out = out.state_hist.data() + kStateFloats;
    const int qk = kStateDim * kHk;

    // 1. Alpha / beta projections (BF16 dot + sigmoid / softplus * ssm_a).
    for (int t = 0; t < T; ++t) {
        const float* xt = in.x.data() + (size_t) t * kEmbd;
        for (int head = 0; head < kHv; ++head) {
            const uint16_t* wa = in.w_alpha.data() + (size_t) head * kEmbd;
            const uint16_t* wb = in.w_beta.data() + (size_t) head * kEmbd;
            double u = 0.0, v = 0.0;
            for (int i = 0; i < kEmbd; ++i) {
                u += (double) bf16_to_f32(wa[i]) * (double) xt[i];
                v += (double) bf16_to_f32(wb[i]) * (double) xt[i];
            }
            const double be = 1.0 / (1.0 + std::exp(-v));
            const double g_raw = u + (double) in.dt[head];
            const double sp = g_raw > 20.0 ? g_raw : std::log1p(std::exp(g_raw));
            const double al = sp * (double) in.ssm_a[head];
            out.gate[(size_t) t * kHv + head] = (float) al;
            out.beta[(size_t) t * kHv + head] = (float) be;
        }
    }

    // 2. Causal conv4 + SiLU for all C channels, then L2 normalize q and k.
    std::vector<float> qn((size_t) T * qk, 0.0f);
    std::vector<float> kn((size_t) T * qk, 0.0f);
    std::vector<float> vv((size_t) T * kValueDim, 0.0f);

    auto conv_ch = [&](int c, int t) -> float {
        const float* hc = hist_in + c * kHistLen;
        const float* wc = in.conv_w.data() + c * kDConv;
        const float v0 = (t < 3) ? hc[t] : in.qkv[(size_t) (t - 3) * kC + c];
        const float v1 = (t + 1 < 3) ? hc[t + 1] : in.qkv[(size_t) (t - 2) * kC + c];
        const float v2 = (t + 2 < 3) ? hc[t + 2] : in.qkv[(size_t) (t - 1) * kC + c];
        const float v3 = in.qkv[(size_t) t * kC + c];
        const double sum = (double) v0 * wc[0] + (double) v1 * wc[1] + (double) v2 * wc[2] + (double) v3 * wc[3];
        return (float) (sum / (1.0 + std::exp(-sum)));
    };

    for (int t = 0; t < T; ++t) {
        for (int qh = 0; qh < kHk; ++qh) {
            double ssq = 0.0, ssk = 0.0;
            float yq[kStateDim], yk[kStateDim];
            for (int d = 0; d < kStateDim; ++d) {
                const int cq = qh * kStateDim + d;
                const int ck = qk + qh * kStateDim + d;
                yq[d] = conv_ch(cq, t);
                yk[d] = conv_ch(ck, t);
                ssq += (double) yq[d] * (double) yq[d];
                ssk += (double) yk[d] * (double) yk[d];
            }
            const double rq = 1.0 / std::sqrt(ssq + (double) kEps);
            const double rk = 1.0 / std::sqrt(ssk + (double) kEps);
            for (int d = 0; d < kStateDim; ++d) {
                const float qv = (float) ((double) yq[d] * rq);
                const float kv = (float) ((double) yk[d] * rk);
                qn[(size_t) t * qk + qh * kStateDim + d] = qv;
                kn[(size_t) t * qk + qh * kStateDim + d] = kv;
                out.h[(size_t) t * kC + qh * kStateDim + d] = qv;
                out.h[(size_t) t * kC + qk + qh * kStateDim + d] = kv;
            }
        }
        for (int head = 0; head < kHv; ++head) {
            for (int d = 0; d < kStateDim; ++d) {
                const int cv = 2 * qk + head * kStateDim + d;
                const float yv = conv_ch(cv, t);
                vv[(size_t) t * kValueDim + head * kStateDim + d] = yv;
                out.h[(size_t) t * kC + cv] = yv;
            }
        }
    }

    if (in_place) {
        for (int c = 0; c < kC; ++c) {
            hist_out[c * 3 + 0] = hist_in[c * 3 + 1];
            hist_out[c * 3 + 1] = hist_in[c * 3 + 2];
            hist_out[c * 3 + 2] = in.qkv[c];
        }
    }

    // 3. GDN delta-rule recurrence + gated RMS norm + Q8_1 quantization.
    const double inv_sqrt_d = 1.0 / std::sqrt((double) kStateDim);
    std::vector<double> s_buf(kStateDim * kStateDim);
    for (int head = 0; head < kHv; ++head) {
        const int qh = head % kHk;
        for (int r = 0; r < kStateDim; ++r) {
            for (int c = 0; c < kStateDim; ++c) {
                s_buf[(size_t) r * kStateDim + c] =
                    (double) state[((size_t) r * kHv + head) * kStateDim + c];
            }
        }
        for (int t = 0; t < T; ++t) {
            const double g = std::exp((double) out.gate[(size_t) t * kHv + head]);
            const double be = (double) out.beta[(size_t) t * kHv + head];
            const float* q_t = qn.data() + (size_t) t * qk + qh * kStateDim;
            const float* k_t = kn.data() + (size_t) t * qk + qh * kStateDim;
            const float* v_t = vv.data() + (size_t) t * kValueDim + head * kStateDim;
            const float* z_t = in.z.data() + (size_t) t * kValueDim + head * kStateDim;

            double delta[kStateDim];
            for (int c = 0; c < kStateDim; ++c) {
                double kv = 0.0;
                for (int r = 0; r < kStateDim; ++r) kv += s_buf[(size_t) r * kStateDim + c] * (double) k_t[r];
                delta[c] = ((double) v_t[c] - g * kv) * be;
            }
            double oc[kStateDim];
            double ss = 0.0;
            for (int c = 0; c < kStateDim; ++c) {
                double o = 0.0;
                for (int r = 0; r < kStateDim; ++r) {
                    const double sn = g * s_buf[(size_t) r * kStateDim + c] + (double) k_t[r] * delta[c];
                    s_buf[(size_t) r * kStateDim + c] = sn;
                    o += sn * (double) q_t[r];
                }
                oc[c] = o * inv_sqrt_d;
                ss += oc[c] * oc[c];
            }
            const double scale = 1.0 / std::sqrt(ss / (double) kStateDim + (double) kEps);
            float yv[kStateDim];
            for (int c = 0; c < kStateDim; ++c) {
                const double zv = (double) z_t[c];
                const double act = (kGateAct == GdnGate::Silu) ? (zv / (1.0 + std::exp(-zv))) : (1.0 / (1.0 + std::exp(-zv)));
                yv[c] = (float) (oc[c] * scale * (double) in.gamma[c] * act);
                out.y_fp32[(size_t) t * kValueDim + head * kStateDim + c] = yv[c];
            }
            for (int blk = 0; blk < 4; ++blk) {
                const float* seg = yv + blk * 32;
                float d_q = 0.0f, sum_q = 0.0f;
                const float d_raw = cpu_q81_quant_dequant(seg, d_q, sum_q);
                const size_t ib = (size_t) t * (kValueDim / 32) + head * 4 + blk;
                out.ds_sum[ib] = sum_q;
                float amax = 0.0f;
                for (int l = 0; l < 32; ++l) amax = std::fmax(amax, std::fabs(seg[l]));
                for (int l = 0; l < 32; ++l) {
                    int8_t q = 0;
                    if (amax != 0.0f) {
                        const float r = std::round(seg[l] / d_raw);
                        q = (int8_t) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
                    }
                    out.y_q81_deq[(size_t) t * kValueDim + head * kStateDim + blk * 32 + l] = d_q * (float) q;
                }
            }
        }
        if (in_place) {
            for (int r = 0; r < kStateDim; ++r) {
                for (int c = 0; c < kStateDim; ++c) {
                    state[((size_t) r * kHv + head) * kStateDim + c] = (float) s_buf[(size_t) r * kStateDim + c];
                }
            }
        }
    }
    return out;
}

size_t bytes_moved_for_T(int T, bool in_place) {
    size_t b = 0;
    b += kStateFloats * sizeof(float);                          // read state
    b += kHistFloats * sizeof(float);                           // read hist
    if (in_place) {
        b += kStateFloats * sizeof(float);                      // write state
        b += kHistFloats * sizeof(float);                       // write hist
    }
    b += (size_t) kC * kDConv * sizeof(float);                  // read conv_w
    b += (size_t) T * kC * sizeof(float);                       // read qkv
    b += (size_t) T * kValueDim * sizeof(float);                // read z
    b += (size_t) T * kEmbd * sizeof(float);                    // read x
    b += (size_t) 2 * kHv * kEmbd * sizeof(uint16_t);           // read w_alpha + w_beta
    b += (size_t) 2 * kHv * sizeof(float);                      // read dt + ssm_a
    b += (size_t) kStateDim * sizeof(float);                    // read gamma
    b += (size_t) T * (kValueDim / 32) * sizeof(Q81Fm);         // write yq
    if (!in_place) {
        b += (size_t) T * kC * sizeof(float);                   // write h
        b += (size_t) 2 * T * kHv * sizeof(float);              // write gate + beta
    }
    return b;
}

struct OracleMetrics {
    bool pass = false;
    bool finite = true;
    double max_state_err = 0.0;
    double max_hist_err = 0.0;
    double max_h_err = 0.0;
    double max_gate_err = 0.0;
    double max_beta_err = 0.0;
    double max_yq_fp32_err = 0.0;
    double max_yq_q81_err = 0.0;
    double max_ds_sum_err = 0.0;
    double cos_yq = 0.0;
    std::string fail_reason;
};

struct ShapeResult {
    int T = 0;
    bool in_place = false;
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

OracleMetrics verify_shape(int T, bool in_place, uint64_t seed) {
    OracleMetrics m;
    const HostInputs in = make_inputs(T, seed);
    const CpuRef ref = run_cpu_ref(in, T, in_place);

    const size_t n_blocks = (size_t) T * (kValueDim / 32);
    float* d_state = dalloc<float>(kStateHistFloats);
    float* d_qkv = dalloc<float>(in.qkv.size());
    float* d_conv_w = dalloc<float>(in.conv_w.size());
    float* d_x = dalloc<float>(in.x.size());
    uint16_t* d_wa = dalloc<uint16_t>(in.w_alpha.size());
    uint16_t* d_wb = dalloc<uint16_t>(in.w_beta.size());
    float* d_dt = dalloc<float>(in.dt.size());
    float* d_sa = dalloc<float>(in.ssm_a.size());
    float* d_z = dalloc<float>(in.z.size());
    float* d_gamma = dalloc<float>(in.gamma.size());
    float* d_h = dalloc<float>((size_t) T * kC);
    float* d_gate = dalloc<float>((size_t) T * kHv);
    float* d_beta = dalloc<float>((size_t) T * kHv);
    Q81Fm* d_yq = dalloc<Q81Fm>(n_blocks);

    HIP_CHECK(hipMemcpy(d_state, in.state_hist.data(), kStateHistFloats * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_qkv, in.qkv.data(), in.qkv.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_conv_w, in.conv_w.data(), in.conv_w.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x, in.x.data(), in.x.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_wa, in.w_alpha.data(), in.w_alpha.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_wb, in.w_beta.data(), in.w_beta.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_dt, in.dt.data(), in.dt.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sa, in.ssm_a.data(), in.ssm_a.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_z, in.z.data(), in.z.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_gamma, in.gamma.data(), in.gamma.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_h, 0, (size_t) T * kC * sizeof(float)));
    HIP_CHECK(hipMemset(d_gate, 0, (size_t) T * kHv * sizeof(float)));
    HIP_CHECK(hipMemset(d_beta, 0, (size_t) T * kHv * sizeof(float)));
    HIP_CHECK(hipMemset(d_yq, 0, n_blocks * sizeof(Q81Fm)));

    DecRecArgs a{};
    a.state = d_state;
    a.qkv = d_qkv;
    a.conv_w = d_conv_w;
    a.x = d_x;
    a.w_alpha = d_wa;
    a.w_beta = d_wb;
    a.dt = d_dt;
    a.ssm_a = d_sa;
    a.z = d_z;
    a.gamma = d_gamma;
    a.h = d_h;
    a.gate = d_gate;
    a.beta = d_beta;
    a.yq = d_yq;
    a.C = kC;
    a.n_embd = kEmbd;
    a.h_k = kHk;
    a.h_v = kHv;
    a.eps = kEps;
    a.single_in_place = in_place;
    a.gate_act = kGateAct;

    if (!dec_gdn_rec_hip_supported(a, T)) {
        m.fail_reason = "dec_gdn_rec_hip_supported returned false";
        return m;
    }

    // For T==1 in_place, run twice with a fresh state reset between calls to verify atomic key-done counter reset.
    const int verify_runs = (in_place && T == 1) ? 2 : 1;
    std::vector<float> h_state(kStateHistFloats), h_h((size_t) T * kC), h_gate((size_t) T * kHv), h_beta((size_t) T * kHv);
    std::vector<Q81Fm> h_yq(n_blocks);

    for (int run = 0; run < verify_runs; ++run) {
        if (run > 0) {
            HIP_CHECK(hipMemcpy(d_state, in.state_hist.data(), kStateHistFloats * sizeof(float), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemset(d_yq, 0, n_blocks * sizeof(Q81Fm)));
        }
        dec_gdn_rec_hip(a, T, nullptr);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());

        HIP_CHECK(hipMemcpy(h_state.data(), d_state, kStateHistFloats * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_h.data(), d_h, (size_t) T * kC * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_gate.data(), d_gate, (size_t) T * kHv * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_beta.data(), d_beta, (size_t) T * kHv * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_yq.data(), d_yq, n_blocks * sizeof(Q81Fm), hipMemcpyDeviceToHost));

        // Reset per-run metrics to worst across runs.
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < kStateFloats; ++i) {
            if (!std::isfinite(h_state[i])) { m.finite = false; m.fail_reason = "non-finite state"; break; }
            const double err = std::fabs((double) h_state[i] - (double) ref.state_hist[i]);
            m.max_state_err = std::max(m.max_state_err, err);
        }
        for (size_t i = 0; i < kHistFloats; ++i) {
            const float got = h_state[kStateFloats + i];
            if (!std::isfinite(got)) { m.finite = false; m.fail_reason = "non-finite hist"; break; }
            const double err = std::fabs((double) got - (double) ref.state_hist[kStateFloats + i]);
            m.max_hist_err = std::max(m.max_hist_err, err);
        }
        if (!in_place) {
            for (size_t i = 0; i < h_h.size(); ++i) {
                if (!std::isfinite(h_h[i])) { m.finite = false; m.fail_reason = "non-finite h"; break; }
                m.max_h_err = std::max(m.max_h_err, std::fabs((double) h_h[i] - (double) ref.h[i]));
            }
            for (size_t i = 0; i < h_gate.size(); ++i) {
                if (!std::isfinite(h_gate[i])) { m.finite = false; m.fail_reason = "non-finite gate"; break; }
                m.max_gate_err = std::max(m.max_gate_err, std::fabs((double) h_gate[i] - (double) ref.gate[i]));
            }
            for (size_t i = 0; i < h_beta.size(); ++i) {
                if (!std::isfinite(h_beta[i])) { m.finite = false; m.fail_reason = "non-finite beta"; break; }
                m.max_beta_err = std::max(m.max_beta_err, std::fabs((double) h_beta[i] - (double) ref.beta[i]));
            }
        }
        for (size_t ib = 0; ib < n_blocks; ++ib) {
            float d = 0.0f, sum = 0.0f;
            unpack_q81_ds(h_yq[ib], d, sum);
            if (!std::isfinite(d) || !std::isfinite(sum)) {
                m.finite = false;
                m.fail_reason = "non-finite yq ds";
                break;
            }
            m.max_ds_sum_err = std::max(m.max_ds_sum_err, std::fabs((double) sum - (double) ref.ds_sum[ib]));
            for (int l = 0; l < 32; ++l) {
                const size_t idx = ib * 32 + l;
                const double yq = (double) d * (double) h_yq[ib].qs[l];
                if (!std::isfinite(yq)) { m.finite = false; m.fail_reason = "non-finite yq val"; break; }
                const double yr = (double) ref.y_fp32[idx];
                const double yq_ref = (double) ref.y_q81_deq[idx];
                m.max_yq_fp32_err = std::max(m.max_yq_fp32_err, std::fabs(yq - yr));
                m.max_yq_q81_err = std::max(m.max_yq_q81_err, std::fabs(yq - yq_ref));
                dot += yq * yr;
                na += yq * yq;
                nb += yr * yr;
            }
        }
        m.cos_yq = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
        if (!m.finite) break;
    }

    HIP_CHECK(hipFree(d_state));
    HIP_CHECK(hipFree(d_qkv));
    HIP_CHECK(hipFree(d_conv_w));
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_wa));
    HIP_CHECK(hipFree(d_wb));
    HIP_CHECK(hipFree(d_dt));
    HIP_CHECK(hipFree(d_sa));
    HIP_CHECK(hipFree(d_z));
    HIP_CHECK(hipFree(d_gamma));
    HIP_CHECK(hipFree(d_h));
    HIP_CHECK(hipFree(d_gate));
    HIP_CHECK(hipFree(d_beta));
    HIP_CHECK(hipFree(d_yq));

    if (!m.finite) return m;
    if (m.max_state_err > kTolStateAbs) m.fail_reason = "state err exceeds tolerance";
    else if (m.max_hist_err > kTolHistAbs) m.fail_reason = "hist err exceeds tolerance";
    else if (!in_place && m.max_h_err > kTolHAbs) m.fail_reason = "h err exceeds tolerance";
    else if (!in_place && m.max_gate_err > kTolGateAbs) m.fail_reason = "gate err exceeds tolerance";
    else if (!in_place && m.max_beta_err > kTolBetaAbs) m.fail_reason = "beta err exceeds tolerance";
    else if (m.max_yq_fp32_err > kTolYqVsFp32Abs) m.fail_reason = "yq vs fp32 err exceeds tolerance";
    else if (m.max_yq_q81_err > kTolYqVsQ81Abs) m.fail_reason = "yq vs q81 err exceeds tolerance";
    else if (m.max_ds_sum_err > kTolDsSumAbs) m.fail_reason = "yq ds.y sum err exceeds tolerance";
    else if (m.cos_yq < kMinYqCos) m.fail_reason = "yq cosine similarity below threshold";
    else m.pass = true;
    return m;
}

ShapeResult bench_shape(int T, bool in_place, int layers, int warmup, int iters, uint64_t seed) {
    ShapeResult res;
    res.T = T;
    res.in_place = in_place;
    res.bytes = bytes_moved_for_T(T, in_place);
    res.oracle = verify_shape(T, in_place, seed);
    if (!res.oracle.pass) return res;

    // Realistic 30-layer GDN pool so state footprint (~63 MiB) matches Qwen4-35B-A3B decode.
    const HostInputs base_in = make_inputs(T, seed ^ 0x517cc1b727220a95ull);
    const size_t n_blocks = (size_t) T * (kValueDim / 32);

    float* d_state_pool = dalloc<float>((size_t) layers * kStateHistFloats);
    float* d_state_pool_bak = dalloc<float>((size_t) layers * kStateHistFloats);
    float* d_state_bak = dalloc<float>(kStateHistFloats);
    float* d_conv_w = dalloc<float>((size_t) layers * base_in.conv_w.size());
    uint16_t* d_wa = dalloc<uint16_t>((size_t) layers * base_in.w_alpha.size());
    uint16_t* d_wb = dalloc<uint16_t>((size_t) layers * base_in.w_beta.size());
    float* d_dt = dalloc<float>((size_t) layers * base_in.dt.size());
    float* d_sa = dalloc<float>((size_t) layers * base_in.ssm_a.size());
    float* d_gamma = dalloc<float>((size_t) layers * base_in.gamma.size());

    float* d_qkv = dalloc<float>(base_in.qkv.size());
    float* d_x = dalloc<float>(base_in.x.size());
    float* d_z = dalloc<float>(base_in.z.size());
    float* d_h = dalloc<float>((size_t) T * kC);
    float* d_gate = dalloc<float>((size_t) T * kHv);
    float* d_beta = dalloc<float>((size_t) T * kHv);
    Q81Fm* d_yq = dalloc<Q81Fm>(n_blocks);

    HIP_CHECK(hipMemcpy(d_state_bak, base_in.state_hist.data(), kStateHistFloats * sizeof(float), hipMemcpyHostToDevice));
    for (int l = 0; l < layers; ++l) {
        HIP_CHECK(hipMemcpy(d_state_pool_bak + (size_t) l * kStateHistFloats, d_state_bak,
                            kStateHistFloats * sizeof(float), hipMemcpyDeviceToDevice));
        HIP_CHECK(hipMemcpy(d_state_pool + (size_t) l * kStateHistFloats, d_state_bak,
                            kStateHistFloats * sizeof(float), hipMemcpyDeviceToDevice));
        HIP_CHECK(hipMemcpy(d_conv_w + (size_t) l * base_in.conv_w.size(), base_in.conv_w.data(),
                            base_in.conv_w.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wa + (size_t) l * base_in.w_alpha.size(), base_in.w_alpha.data(),
                            base_in.w_alpha.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wb + (size_t) l * base_in.w_beta.size(), base_in.w_beta.data(),
                            base_in.w_beta.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_dt + (size_t) l * base_in.dt.size(), base_in.dt.data(),
                            base_in.dt.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sa + (size_t) l * base_in.ssm_a.size(), base_in.ssm_a.data(),
                            base_in.ssm_a.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_gamma + (size_t) l * base_in.gamma.size(), base_in.gamma.data(),
                            base_in.gamma.size() * sizeof(float), hipMemcpyHostToDevice));
    }
    HIP_CHECK(hipMemcpy(d_qkv, base_in.qkv.data(), base_in.qkv.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x, base_in.x.data(), base_in.x.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_z, base_in.z.data(), base_in.z.size() * sizeof(float), hipMemcpyHostToDevice));

    std::vector<DecRecArgs> args(layers);
    for (int l = 0; l < layers; ++l) {
        DecRecArgs& a = args[l];
        a.state = d_state_pool + (size_t) l * kStateHistFloats;
        a.qkv = d_qkv;
        a.conv_w = d_conv_w + (size_t) l * base_in.conv_w.size();
        a.x = d_x;
        a.w_alpha = d_wa + (size_t) l * base_in.w_alpha.size();
        a.w_beta = d_wb + (size_t) l * base_in.w_beta.size();
        a.dt = d_dt + (size_t) l * base_in.dt.size();
        a.ssm_a = d_sa + (size_t) l * base_in.ssm_a.size();
        a.z = d_z;
        a.gamma = d_gamma + (size_t) l * base_in.gamma.size();
        a.h = d_h;
        a.gate = d_gate;
        a.beta = d_beta;
        a.yq = d_yq;
        a.C = kC;
        a.n_embd = kEmbd;
        a.h_k = kHk;
        a.h_v = kHv;
        a.eps = kEps;
        a.single_in_place = in_place;
        a.gate_act = kGateAct;
    }

    const size_t pool_bytes = (size_t) layers * kStateHistFloats * sizeof(float);
    auto restore_states = [&]() {
        if (!in_place) return;
        HIP_CHECK(hipMemcpyAsync(d_state_pool, d_state_pool_bak, pool_bytes, hipMemcpyDeviceToDevice, nullptr));
    };

    hipEvent_t ev_s = nullptr, ev_e = nullptr;
    HIP_CHECK(hipEventCreate(&ev_s));
    HIP_CHECK(hipEventCreate(&ev_e));

    // Warmup includes steady-state clock ramp before collecting samples.
    for (int i = 0; i < warmup; ++i) {
        restore_states();
        for (int l = 0; l < layers; ++l) dec_gdn_rec_hip(args[l], T, nullptr);
    }
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<double> samples_us;
    samples_us.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        restore_states();
        HIP_CHECK(hipEventRecord(ev_s, nullptr));
        for (int l = 0; l < layers; ++l) dec_gdn_rec_hip(args[l], T, nullptr);
        HIP_CHECK(hipEventRecord(ev_e, nullptr));
        HIP_CHECK(hipEventSynchronize(ev_e));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, ev_s, ev_e));
        samples_us.push_back((double) ms * 1000.0 / (double) layers);
    }
    std::sort(samples_us.begin(), samples_us.end());
    res.min_us = samples_us.front();
    res.max_us = samples_us.back();
    res.median_us = (samples_us.size() & 1)
                        ? samples_us[samples_us.size() / 2]
                        : 0.5 * (samples_us[samples_us.size() / 2 - 1] + samples_us[samples_us.size() / 2]);
    res.gbps = (double) res.bytes / (res.median_us * 1e-6) / 1e9;

    HIP_CHECK(hipEventDestroy(ev_s));
    HIP_CHECK(hipEventDestroy(ev_e));
    HIP_CHECK(hipFree(d_state_pool));
    HIP_CHECK(hipFree(d_state_pool_bak));
    HIP_CHECK(hipFree(d_state_bak));
    HIP_CHECK(hipFree(d_conv_w));
    HIP_CHECK(hipFree(d_wa));
    HIP_CHECK(hipFree(d_wb));
    HIP_CHECK(hipFree(d_dt));
    HIP_CHECK(hipFree(d_sa));
    HIP_CHECK(hipFree(d_gamma));
    HIP_CHECK(hipFree(d_qkv));
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_z));
    HIP_CHECK(hipFree(d_h));
    HIP_CHECK(hipFree(d_gate));
    HIP_CHECK(hipFree(d_beta));
    HIP_CHECK(hipFree(d_yq));
    return res;
}

std::vector<int> parse_shapes(const char* s) {
    std::vector<int> out;
    const char* p = s;
    while (*p) {
        char* end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end == p) break;
        if (v >= 1 && v <= 8) out.push_back((int) v);
        p = end;
        if (*p == ',') ++p;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> shapes = {1, 4, 8};
    int iters = 100;
    int warmup = 60;
    int layers = 30;
    bool json = false;
    bool verify_only = false;
    bool free_vram_only = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--shapes") == 0 && i + 1 < argc) shapes = parse_shapes(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = std::max(0, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--layers") == 0 && i + 1 < argc) layers = std::max(1, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--json") == 0) json = true;
        else if (std::strcmp(argv[i], "--verify-only") == 0) verify_only = true;
        else if (std::strcmp(argv[i], "--free-vram") == 0) free_vram_only = true;
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 1;
        }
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

    std::vector<ShapeResult> results;
    bool all_pass = true;
    for (int T : shapes) {
        const bool in_place = (T == 1);  // Matches record_gdn.cpp:129
        const uint64_t seed = 0x20261230ull + (uint64_t) T * 1009ull;
        ShapeResult r;
        if (verify_only) {
            r.T = T;
            r.in_place = in_place;
            r.bytes = bytes_moved_for_T(T, in_place);
            r.oracle = verify_shape(T, in_place, seed);
        } else {
            r = bench_shape(T, in_place, layers, warmup, iters, seed);
        }
        if (!r.oracle.pass) all_pass = false;
        results.push_back(r);
        if (!r.oracle.pass) break;  // Hard fail immediately before timing remaining shapes.
    }

    if (json) {
        std::printf("{\n");
        std::printf("  \"arch\": \"%s\",\n", prop.gcnArchName);
        std::printf("  \"device\": \"%s\",\n", prop.name);
        std::printf("  \"layers\": %d,\n", layers);
        std::printf("  \"iters\": %d,\n", iters);
        std::printf("  \"warmup\": %d,\n", warmup);
        std::printf("  \"free_vram_mib\": %.1f,\n", (double) free_b / (1024.0 * 1024.0));
        std::printf("  \"total_vram_mib\": %.1f,\n", (double) total_b / (1024.0 * 1024.0));
        std::printf("  \"shape\": {\"name\":\"kA3b\",\"n_embd\":%d,\"h_k\":%d,\"h_v\":%d,\"C\":%d,\"state_dim\":%d,\"d_conv\":%d,\"eps\":%.8g,\"gate_act\":\"sigmoid\"},\n",
                    kEmbd, kHk, kHv, kC, kStateDim, kDConv, (double) kEps);
        std::printf("  \"oracle_pass\": %s,\n", all_pass ? "true" : "false");
        std::printf("  \"results\": [\n");
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            std::printf("    {\"T\":%d,\"in_place\":%s,\"oracle_pass\":%s,\"finite\":%s,\"median_us\":%.4f,\"min_us\":%.4f,\"max_us\":%.4f,\"bytes\":%zu,\"gbps\":%.2f,\"max_state_err\":%.3e,\"max_hist_err\":%.3e,\"max_h_err\":%.3e,\"max_gate_err\":%.3e,\"max_beta_err\":%.3e,\"max_yq_fp32_err\":%.3e,\"max_yq_q81_err\":%.3e,\"max_ds_sum_err\":%.3e,\"cos_yq\":%.8f,\"fail_reason\":\"%s\"}%s\n",
                        r.T, r.in_place ? "true" : "false", r.oracle.pass ? "true" : "false",
                        r.oracle.finite ? "true" : "false", r.median_us, r.min_us, r.max_us,
                        r.bytes, r.gbps, r.oracle.max_state_err, r.oracle.max_hist_err,
                        r.oracle.max_h_err, r.oracle.max_gate_err, r.oracle.max_beta_err,
                        r.oracle.max_yq_fp32_err, r.oracle.max_yq_q81_err, r.oracle.max_ds_sum_err,
                        r.oracle.cos_yq, r.oracle.fail_reason.c_str(),
                        (i + 1 < results.size()) ? "," : "");
        }
        std::printf("  ]\n}\n");
    } else {
        std::printf("Device: %s (%s) | free=%.1f/%.1f MiB\n",
                    prop.name, prop.gcnArchName,
                    (double) free_b / (1024.0 * 1024.0), (double) total_b / (1024.0 * 1024.0));
        std::printf("Shape: Qwen4-35B-A3B kA3b (n_embd=%d h_k=%d h_v=%d C=%d state_dim=%d d_conv=%d eps=%.1e gate_act=sigmoid) layers=%d warmup=%d iters=%d\n",
                    kEmbd, kHk, kHv, kC, kStateDim, kDConv, (double) kEps, layers, warmup, iters);
        for (const auto& r : results) {
            std::printf("  T=%d in_place=%d oracle=%s | median=%.3f us (min=%.3f max=%.3f) | bytes=%zu | eff_bw=%.2f GB/s\n",
                        r.T, r.in_place ? 1 : 0, r.oracle.pass ? "PASS" : "FAIL",
                        r.median_us, r.min_us, r.max_us, r.bytes, r.gbps);
            std::printf("       errs: state=%.2e hist=%.2e h=%.2e gate=%.2e beta=%.2e yq_fp32=%.2e yq_q81=%.2e ds_sum=%.2e cos=%.7f%s%s\n",
                        r.oracle.max_state_err, r.oracle.max_hist_err, r.oracle.max_h_err,
                        r.oracle.max_gate_err, r.oracle.max_beta_err, r.oracle.max_yq_fp32_err,
                        r.oracle.max_yq_q81_err, r.oracle.max_ds_sum_err, r.oracle.cos_yq,
                        r.oracle.fail_reason.empty() ? "" : " | REASON: ",
                        r.oracle.fail_reason.c_str());
        }
        std::printf("Overall oracle: %s\n", all_pass ? "PASS" : "FAIL");
    }

    return all_pass ? 0 : 2;
}
