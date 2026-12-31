// tools/bench_stq_ws_hip.cpp - Standalone HIP micro-benchmark & strict CPU FP64/FP32 oracle
// for Muse-Glimmer-1.5-30B weight-stationary dense STQ-Trellis decode (src/models/museglimmer/kernels/stq_dense_ws.cu).
//
// Geometries verified against tests/models/museglimmer/stq_dense_parity.cu:182-183:
//   - attn_qgkv: 8704 x 6656, n=56
//   - attn_o   : 6656 x 4096, n=48
//   - T = 16 (ws16), T = 32 (ws32, grid.y=1), T = 64 (ws32, grid.y=2)
//
// Standalone build command (Windows, VS 18 vcvars64.bat + .rocm-win devel SDK):
//   hipcc -x hip -O3 -DNDEBUG -std=c++20 --offload-arch=gfx1201 \
//     -DBASALT_BACKEND_HIP=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 \
//     -Iinclude -Iinclude/basalt/gpu/hip_shim -Isrc \
//     --rocm-path=<ROCM> --rocm-device-lib-path=<ROCM>/lib/llvm/amdgcn/bitcode \
//     -isystem <ROCM>/include [-isystem <MSVC/SDK dirs on Windows>] \
//     tools/bench_stq_ws_hip.cpp src/models/museglimmer/kernels/stq_dense_ws.cu \
//     -o bench_stq_ws_hip.exe
//
// Usage:
//   bench_stq_ws_hip.exe [--shapes 16,32,64] [--iters 100] [--warmup 60] [--json] [--verify-only] [--free-vram] [--full-oracle]

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "models/museglimmer/kernels/stq_dense_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace stq = basalt::models::museglimmer::stq_detail;

namespace {

constexpr double kTolAggRel = 1.5e-3;
constexpr double kMinCos = 0.9999;

struct Geo {
    const char* name;
    int rows;
    int K;
    int rate_n;
};

constexpr Geo kGeos[] = {
    {"attn_qgkv_8704x6656_n56", 8704, 6656, 56},
    {"attn_o_6656x4096_n48",    6656, 4096, 48},
};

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
    uint32_t next_u32() { return (uint32_t) (next_u64() >> 16); }
    float uniform(float lo, float hi) {
        const double u = (double) (next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return (float) (lo + (hi - lo) * u);
    }
};

// Exact CPU PAIR1 decoder matching src/kernels/cpu/stq_pair_cpu.cpp & stq_pair_common.cuh.
inline uint32_t rotl32(uint32_t v, uint32_t r) { return (v << r) | (v >> (32 - r)); }

inline uint16_t half_sum_scaled(uint32_t h) {
    const float lo = basalt::kernels::f32_from_f16((uint16_t) (h & 0xffffu));
    const float hi = basalt::kernels::f32_from_f16((uint16_t) (h >> 16));
    const uint16_t sum = basalt::kernels::f16_from_f32(lo + hi);
    return basalt::kernels::f16_from_f32(basalt::kernels::f32_from_f16(sum) * 4096.0f);
}

inline uint32_t window16(const uint8_t* tile, int n, int e) {
    const int nw = n / 2;
    const int hi = (e - 1) / 32;
    const int lo = (hi + nw - 1) % nw;
    uint32_t a = 0, b = 0;
    std::memcpy(&a, tile + 4 * lo, 4);
    std::memcpy(&b, tile + 4 * hi, 4);
    const uint64_t v = ((uint64_t) a << 32) | b;
    return (uint32_t) (v >> ((hi + 1) * 32 - e));
}

inline const uint8_t* pair_tile_at(const uint8_t* w, int n, int K, int kt, int band) {
    const int it = K / 16;
    return w + (size_t) ((band / 2) * it + kt) * 4 * (size_t) n + (size_t) (band % 2) * 2 * (size_t) n;
}

void decode_pair_tile_f64(const uint8_t* tile, int n, const stq::PairRow& p, double w_out[256]) {
    for (int j = 0; j < 128; ++j) {
        const uint16_t cw = (uint16_t) window16(tile, n, ((2 * j + 2) * n) >> 4);
        const uint32_t product = (uint32_t) cw * p.mult;
        const uint16_t w0 = half_sum_scaled(product & p.mask0);
        const uint16_t w1 = half_sum_scaled(rotl32(product, p.rot) & p.mask1);
        const int in = 2 * ((j / 4) % 4) + 8 * (j % 2);
        const int out = j / 16 + 8 * ((j % 4) / 2);
        w_out[16 * in + out] = (double) basalt::kernels::f32_from_f16(w0);
        w_out[16 * (in + 1) + out] = (double) basalt::kernels::f32_from_f16(w1);
    }
}

inline int host_frag_pos(int i) {
    const int r = i & 15;
    const int t = (r & 7) >> 1;
    const int j = (r & 1) + ((r >> 3) << 1);
    return (i & ~15) + 4 * t + j;
}

void fwht128_f32(float* blk) {
    for (int len = 1; len < stq::kHad; len <<= 1) {
        for (int i = 0; i < stq::kHad; i += (len << 1)) {
            for (int j = i; j < i + len; ++j) {
                const float a = blk[j];
                const float c = blk[j + len];
                blk[j] = a + c;
                blk[j + len] = a - c;
            }
        }
    }
    constexpr float kScale = 0.08838834764831845f;
    for (int i = 0; i < stq::kHad; ++i) blk[i] *= kScale;
}

struct HostMatInputs {
    std::vector<uint8_t> trellis;  // pair-major [rows/32][K/16][2][n] uint16
    std::vector<uint16_t> hi;      // tile-major [K/16][T][16] fp16
    std::vector<float> inv;        // [K/128][T] fp32
    std::vector<double> x_had;     // [T][K] exact input passed to inner^T (post-split128 quantization)
};

HostMatInputs make_mat_inputs(const Geo& g, int T, bool is_gfx12, uint64_t seed) {
    Rng rng(seed);
    HostMatInputs m;
    const size_t tbytes = (size_t) g.rows * (size_t) g.K * (size_t) g.rate_n / 128u;
    m.trellis.resize(tbytes);
    for (size_t i = 0; i < tbytes; i += 4) {
        const uint32_t v = rng.next_u32();
        std::memcpy(m.trellis.data() + i, &v, std::min<size_t>(4, tbytes - i));
    }

    const int kt_n = g.K / 16;
    const int nb = g.K / stq::kHad;
    m.hi.resize((size_t) kt_n * (size_t) T * 16u);
    m.inv.resize((size_t) nb * (size_t) T);
    m.x_had.resize((size_t) T * (size_t) g.K);

    std::vector<float> blk(stq::kHad);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < nb; ++b) {
            for (int i = 0; i < stq::kHad; ++i) {
                blk[i] = rng.uniform(-1.0f, 1.0f);
            }
            fwht128_f32(blk.data());
            float amax = 0.0f;
            for (int i = 0; i < stq::kHad; ++i) amax = std::fmax(amax, std::fabs(blk[i]));
            const bool live = amax >= 0x1p-100f;
            uint32_t amax_u = 0;
            std::memcpy(&amax_u, &amax, 4);
            const int ex = live ? (int) ((amax_u >> 23) & 0xffu) - 126 : 0;
            const uint32_t s_u = live ? ((uint32_t) (127 + 6 - ex) << 23) : 0u;
            const uint32_t inv_u = live ? ((uint32_t) (127 + ex - 6) << 23) : 0u;
            float s_f = 0.0f, inv_f = 0.0f;
            std::memcpy(&s_f, &s_u, 4);
            std::memcpy(&inv_f, &inv_u, 4);

            m.inv[(size_t) b * (size_t) T + (size_t) t] = inv_f;
            for (int tx = 0; tx < stq::kHad; ++tx) {
                const uint16_t h16 = basalt::kernels::f16_from_f32(blk[tx] * s_f);
                const size_t kt = (size_t) b * 8u + (size_t) (tx >> 4);
                const size_t pos = (kt * (size_t) T + (size_t) t) * 16u +
                                   (size_t) (is_gfx12 ? (tx & 15) : host_frag_pos(tx & 15));
                m.hi[pos] = h16;
                m.x_had[(size_t) t * (size_t) g.K + (size_t) b * stq::kHad + (size_t) tx] =
                    (double) basalt::kernels::f32_from_f16(h16) * (double) inv_f;
            }
        }
    }
    return m;
}

stq::DenseRowsArgs make_args(const Geo& g, int T, const uint32_t* d_w0, const __half* d_hi,
                             const float* d_inv, float* d_out) {
    const stq::PairRow pr = stq::pair_row(g.rate_n);
    stq::DenseRowsArgs a{};
    a.w0 = d_w0;
    a.w1 = nullptr;
    a.hi = d_hi;
    a.inv = d_inv;
    a.out = d_out;
    a.K = g.K;
    a.rows = g.rows;
    a.T = T;
    a.n = g.rate_n;
    a.n_mat = 1;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = stq::pair_mask1_rot3(pr);
    a.n1 = g.rate_n;
    a.mult1 = pr.mult;
    a.mask0_1 = pr.mask0;
    a.mask1_1 = a.mask1;
    return a;
}

struct OracleMetrics {
    bool pass = false;
    bool finite = true;
    double agg_rel = 0.0;
    double max_abs = 0.0;
    double cos_sim = 0.0;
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

size_t bytes_moved_for_geo(const Geo& g, int T) {
    size_t b = 0;
    b += (size_t) g.rows * (size_t) g.K * (size_t) g.rate_n / 128u;      // trellis read
    b += (size_t) T * (size_t) g.K * sizeof(uint16_t);                  // hi read
    b += (size_t) T * (size_t) (g.K / stq::kHad) * sizeof(float);       // inv read
    b += (size_t) T * (size_t) g.rows * sizeof(float);                  // out write
    return b;
}

size_t total_bytes_for_T(int T) {
    size_t b = 0;
    for (const Geo& g : kGeos) b += bytes_moved_for_geo(g, T);
    return b;
}

OracleMetrics verify_geo(const Geo& g, int T, bool is_gfx12, bool full_oracle, uint64_t seed) {
    OracleMetrics m;
    const HostMatInputs in = make_mat_inputs(g, T, is_gfx12, seed);
    const size_t out_count = (size_t) T * (size_t) g.rows;

    uint32_t* d_w0 = dalloc<uint32_t>(in.trellis.size() / sizeof(uint32_t));
    __half* d_hi = dalloc<__half>(in.hi.size());
    float* d_inv = dalloc<float>(in.inv.size());
    float* d_out = dalloc<float>(out_count);

    HIP_CHECK(hipMemcpy(d_w0, in.trellis.data(), in.trellis.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_hi, in.hi.data(), in.hi.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_inv, in.inv.data(), in.inv.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_out, 0, out_count * sizeof(float)));

    const stq::DenseRowsArgs a = make_args(g, T, d_w0, d_hi, d_inv, d_out);
    stq::launch_dense_ws(a, nullptr);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> h_out(out_count);
    HIP_CHECK(hipMemcpy(h_out.data(), d_out, out_count * sizeof(float), hipMemcpyDeviceToHost));

    for (size_t i = 0; i < out_count; ++i) {
        if (!std::isfinite(h_out[i])) {
            m.finite = false;
            m.fail_reason = std::string(g.name) + ": non-finite output";
            break;
        }
    }

    if (m.finite) {
        const stq::PairRow pr = stq::pair_row(g.rate_n);
        const int pbands = g.rows / 32;
        const int it = g.K / 16;

        // Verify all bands if --full-oracle, else 16 evenly strided pair-bands (512 rows, incl. first & last)
        // so the full multi-shape oracle completes well within WDDM TDR subprocess limits.
        std::vector<int> pbs;
        if (full_oracle || pbands <= 16) {
            for (int pb = 0; pb < pbands; ++pb) pbs.push_back(pb);
        } else {
            for (int k = 0; k < 15; ++k) pbs.push_back((k * (pbands - 1)) / 15);
            pbs.push_back(pbands - 1);
        }

        double sum_e2 = 0.0, sum_r2 = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        std::vector<double> u_ref((size_t) T * 32u);
        double w_tile[256];

        for (int pb : pbs) {
            std::fill(u_ref.begin(), u_ref.end(), 0.0);
            for (int half_b = 0; half_b < 2; ++half_b) {
                const int band = 2 * pb + half_b;
                for (int kt = 0; kt < it; ++kt) {
                    decode_pair_tile_f64(pair_tile_at(in.trellis.data(), g.rate_n, g.K, kt, band), g.rate_n, pr, w_tile);
                    for (int t = 0; t < T; ++t) {
                        const double* xt = in.x_had.data() + (size_t) t * (size_t) g.K + (size_t) kt * 16u;
                        double* ut = u_ref.data() + (size_t) t * 32u + (size_t) half_b * 16u;
                        for (int i = 0; i < 16; ++i) {
                            const double xv = xt[i];
                            for (int o = 0; o < 16; ++o) ut[o] += w_tile[16 * i + o] * xv;
                        }
                    }
                }
            }
            for (int t = 0; t < T; ++t) {
                for (int o = 0; o < 32; ++o) {
                    const double got = (double) h_out[(size_t) t * (size_t) g.rows + (size_t) (32 * pb + o)];
                    const double ref = u_ref[(size_t) t * 32u + (size_t) o];
                    const double d = std::fabs(got - ref);
                    m.max_abs = std::max(m.max_abs, d);
                    sum_e2 += d * d;
                    sum_r2 += ref * ref;
                    dot += got * ref;
                    na += got * got;
                    nb += ref * ref;
                }
            }
        }
        m.agg_rel = sum_r2 > 0.0 ? std::sqrt(sum_e2 / sum_r2) : 0.0;
        m.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
        if (m.agg_rel > kTolAggRel) m.fail_reason = std::string(g.name) + ": agg_rel exceeds tolerance";
        else if (m.cos_sim < kMinCos) m.fail_reason = std::string(g.name) + ": cosine similarity below threshold";
        else m.pass = true;
    }

    HIP_CHECK(hipFree(d_w0));
    HIP_CHECK(hipFree(d_hi));
    HIP_CHECK(hipFree(d_inv));
    HIP_CHECK(hipFree(d_out));
    return m;
}

ShapeResult bench_shape(int T, bool is_gfx12, bool full_oracle, int warmup, int iters, uint64_t seed) {
    ShapeResult res;
    res.T = T;
    res.bytes = total_bytes_for_T(T);
    res.oracle.pass = true;
    res.oracle.cos_sim = 1.0;

    for (size_t gi = 0; gi < sizeof(kGeos) / sizeof(kGeos[0]); ++gi) {
        const OracleMetrics gm = verify_geo(kGeos[gi], T, is_gfx12, full_oracle, seed + gi * 313ull);
        res.oracle.finite = res.oracle.finite && gm.finite;
        res.oracle.agg_rel = std::max(res.oracle.agg_rel, gm.agg_rel);
        res.oracle.max_abs = std::max(res.oracle.max_abs, gm.max_abs);
        res.oracle.cos_sim = std::min(res.oracle.cos_sim, gm.cos_sim);
        if (!gm.pass) {
            res.oracle.pass = false;
            res.oracle.fail_reason = gm.fail_reason;
            return res;
        }
    }

    struct DevGeo {
        uint32_t* d_w0 = nullptr;
        __half* d_hi = nullptr;
        float* d_inv = nullptr;
        float* d_out = nullptr;
        stq::DenseRowsArgs args{};
    };
    DevGeo devs[sizeof(kGeos) / sizeof(kGeos[0])]{};
    for (size_t gi = 0; gi < sizeof(kGeos) / sizeof(kGeos[0]); ++gi) {
        const Geo& g = kGeos[gi];
        const HostMatInputs in = make_mat_inputs(g, T, is_gfx12, seed ^ (0x517cc1b727220a95ull + gi));
        devs[gi].d_w0 = dalloc<uint32_t>(in.trellis.size() / sizeof(uint32_t));
        devs[gi].d_hi = dalloc<__half>(in.hi.size());
        devs[gi].d_inv = dalloc<float>(in.inv.size());
        devs[gi].d_out = dalloc<float>((size_t) T * (size_t) g.rows);
        HIP_CHECK(hipMemcpy(devs[gi].d_w0, in.trellis.data(), in.trellis.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(devs[gi].d_hi, in.hi.data(), in.hi.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(devs[gi].d_inv, in.inv.data(), in.inv.size() * sizeof(float), hipMemcpyHostToDevice));
        devs[gi].args = make_args(g, T, devs[gi].d_w0, devs[gi].d_hi, devs[gi].d_inv, devs[gi].d_out);
    }

    hipEvent_t ev_s = nullptr, ev_e = nullptr;
    HIP_CHECK(hipEventCreate(&ev_s));
    HIP_CHECK(hipEventCreate(&ev_e));

    for (int i = 0; i < warmup; ++i) {
        for (const auto& d : devs) stq::launch_dense_ws(d.args, nullptr);
    }
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<double> samples_us;
    samples_us.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipEventRecord(ev_s, nullptr));
        for (const auto& d : devs) stq::launch_dense_ws(d.args, nullptr);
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

    HIP_CHECK(hipEventDestroy(ev_s));
    HIP_CHECK(hipEventDestroy(ev_e));
    for (auto& d : devs) {
        HIP_CHECK(hipFree(d.d_w0));
        HIP_CHECK(hipFree(d.d_hi));
        HIP_CHECK(hipFree(d.d_inv));
        HIP_CHECK(hipFree(d.d_out));
    }
    return res;
}

std::vector<int> parse_shapes(const char* s) {
    std::vector<int> out;
    const char* p = s;
    while (*p) {
        char* end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end == p) break;
        if (v >= 1 && v <= 64) out.push_back((int) v);
        p = end;
        if (*p == ',') ++p;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> shapes = {16, 32, 64};
    int iters = 100;
    int warmup = 60;
    bool json = false;
    bool verify_only = false;
    bool free_vram_only = false;
    bool full_oracle = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--shapes") == 0 && i + 1 < argc) shapes = parse_shapes(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = std::max(0, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--json") == 0) json = true;
        else if (std::strcmp(argv[i], "--verify-only") == 0) verify_only = true;
        else if (std::strcmp(argv[i], "--free-vram") == 0) free_vram_only = true;
        else if (std::strcmp(argv[i], "--full-oracle") == 0) full_oracle = true;
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 1;
        }
    }
    if (shapes.empty()) {
        std::fprintf(stderr, "No valid shapes specified (valid range 1..64)\n");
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
    const bool is_gfx12 = std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;

    std::vector<ShapeResult> results;
    bool all_pass = true;
    for (int T : shapes) {
        const uint64_t seed = 0x20261231ull + (uint64_t) T * 1009ull;
        ShapeResult r;
        if (verify_only) {
            r.T = T;
            r.bytes = total_bytes_for_T(T);
            r.oracle.pass = true;
            r.oracle.cos_sim = 1.0;
            for (size_t gi = 0; gi < sizeof(kGeos) / sizeof(kGeos[0]); ++gi) {
                const OracleMetrics gm = verify_geo(kGeos[gi], T, is_gfx12, full_oracle, seed + gi * 313ull);
                r.oracle.finite = r.oracle.finite && gm.finite;
                r.oracle.agg_rel = std::max(r.oracle.agg_rel, gm.agg_rel);
                r.oracle.max_abs = std::max(r.oracle.max_abs, gm.max_abs);
                r.oracle.cos_sim = std::min(r.oracle.cos_sim, gm.cos_sim);
                if (!gm.pass) {
                    r.oracle.pass = false;
                    r.oracle.fail_reason = gm.fail_reason;
                    break;
                }
            }
        } else {
            r = bench_shape(T, is_gfx12, full_oracle, warmup, iters, seed);
        }
        if (!r.oracle.pass) all_pass = false;
        results.push_back(r);
        if (!r.oracle.pass) break;
    }

    if (json) {
        std::printf("{\n");
        std::printf("  \"arch\": \"%s\",\n", prop.gcnArchName);
        std::printf("  \"device\": \"%s\",\n", prop.name);
        std::printf("  \"iters\": %d,\n", iters);
        std::printf("  \"warmup\": %d,\n", warmup);
        std::printf("  \"free_vram_mib\": %.1f,\n", (double) free_b / (1024.0 * 1024.0));
        std::printf("  \"total_vram_mib\": %.1f,\n", (double) total_b / (1024.0 * 1024.0));
        std::printf("  \"shape\": {\"name\":\"MuseGlimmer_stq_dense_ws\",\"geos\":[\"8704x6656_n56\",\"6656x4096_n48\"]},\n");
        std::printf("  \"oracle_pass\": %s,\n", all_pass ? "true" : "false");
        std::printf("  \"results\": [\n");
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            std::printf("    {\"T\":%d,\"oracle_pass\":%s,\"finite\":%s,\"median_us\":%.4f,\"min_us\":%.4f,\"max_us\":%.4f,\"bytes\":%zu,\"gbps\":%.2f,\"agg_rel\":%.3e,\"max_abs\":%.3e,\"cos_sim\":%.8f,\"fail_reason\":\"%s\"}%s\n",
                        r.T, r.oracle.pass ? "true" : "false", r.oracle.finite ? "true" : "false",
                        r.median_us, r.min_us, r.max_us, r.bytes, r.gbps,
                        r.oracle.agg_rel, r.oracle.max_abs, r.oracle.cos_sim,
                        r.oracle.fail_reason.c_str(),
                        (i + 1 < results.size()) ? "," : "");
        }
        std::printf("  ]\n}\n");
    } else {
        std::printf("Device: %s (%s) | free=%.1f/%.1f MiB\n",
                    prop.name, prop.gcnArchName,
                    (double) free_b / (1024.0 * 1024.0), (double) total_b / (1024.0 * 1024.0));
        std::printf("Shape: Muse-Glimmer stq_dense_ws (8704x6656 n=56 + 6656x4096 n=48) warmup=%d iters=%d\n",
                    warmup, iters);
        for (const auto& r : results) {
            std::printf("  T=%d (%s) oracle=%s | median=%.3f us (min=%.3f max=%.3f) | bytes=%zu | eff_bw=%.2f GB/s\n",
                        r.T, r.T <= 16 ? "ws16" : "ws32",
                        r.oracle.pass ? "PASS" : "FAIL",
                        r.median_us, r.min_us, r.max_us, r.bytes, r.gbps);
            std::printf("       errs: agg_rel=%.2e max_abs=%.2e cos=%.7f%s%s\n",
                        r.oracle.agg_rel, r.oracle.max_abs, r.oracle.cos_sim,
                        r.oracle.fail_reason.empty() ? "" : " | REASON: ",
                        r.oracle.fail_reason.c_str());
        }
        std::printf("Overall oracle: %s\n", all_pass ? "PASS" : "FAIL");
    }

    return all_pass ? 0 : 2;
}
