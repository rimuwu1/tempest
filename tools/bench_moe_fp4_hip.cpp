// tools/bench_moe_fp4_hip.cpp - Standalone HIP micro-benchmark & strict CPU FP64/FP32 oracle
// for NVFP4 prefill MoE GEMM (src/prefill/moe_fp4.cu: moe_fp4_run_wmma_128_gfx12_kernel / moe_fp4_run_wmma_128_kernel).
//
// Shape constants verified against:
//   - include/basalt/models/qwen4exp/shape.hpp:28  (kA3b: embd=2048, ff=512)
//   - src/prefill/moe_fp4.cu:3787, 4067             (Product + blk_off -> 128-row WMMA kernel)
//
// Standalone build command (Windows, VS 18 vcvars64.bat + .rocm-win devel SDK):
//   hipcc -x hip -O3 -DNDEBUG -std=c++20 --offload-arch=gfx1201 \
//     -DBASALT_BACKEND_HIP=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 \
//     -Iinclude -Iinclude/basalt/gpu/hip_shim -Isrc \
//     --rocm-path=<ROCM> --rocm-device-lib-path=<ROCM>/lib/llvm/amdgcn/bitcode \
//     -isystem <ROCM>/include [-isystem <MSVC/SDK dirs on Windows>] \
//     tools/bench_moe_fp4_hip.cpp src/prefill/moe_fp4.cu \
//     -o bench_moe_fp4_hip.exe
//
// Usage:
//   bench_moe_fp4_hip.exe [--shapes 16,64,128] [--experts 8] [--iters 100] [--warmup 60] [--json] [--verify-only] [--free-vram] [--full-oracle]

#include "basalt/gpu/runtime.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace fp4 = basalt::prefill::fp4;

namespace {

constexpr auto kShape = basalt::models::qwen4exp::kA3b;
constexpr int kEmbd = kShape.embd;   // 2048
constexpr int kFf = kShape.ff;       // 512

constexpr double kTolAggRel = 1.5e-3;
constexpr double kMinCos = 0.9999;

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
    uint8_t random_finite_ue4m3() {
        // Unsigned E4M3 scale in moderate range exp in [3..9] (0.03125 .. 3.75) to prevent FP16 WMMA overflow.
        const uint64_t r = next_u64();
        const uint32_t exp = 3u + (uint32_t) ((r >> 8) % 7u);
        const uint32_t mant = (uint32_t) ((r >> 16) & 7u);
        return (uint8_t) ((exp << 3) | mant);
    }
    uint8_t random_e2m1_pair() {
        const uint64_t r = next_u64();
        return (uint8_t) (((r & 0xfu) << 4) | ((r >> 4) & 0xfu));
    }
};

inline float e2m1_lut_cpu(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 15u];
}

inline float ue4m3_to_f32_cpu(uint8_t b) {
    const uint32_t u = (uint32_t) b & 0x7fu;
    const uint32_t exp = (u >> 3) & 0xfu;
    const uint32_t mant = u & 0x7u;
    if (exp == 0u) return (float) mant * (1.0f / 512.0f);
    if (exp == 15u && mant == 7u) return 0.0f;
    const uint32_t bits = ((exp + 120u) << 23) | (mant << 20);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline size_t tok_scale_off_cpu(int64_t rows, int64_t cols) {
    return ((size_t) rows * (size_t) cols / 2u + 15u) & ~size_t(15);
}

inline size_t tile_stride_bytes_cpu(int64_t cols) {
    return (size_t) fp4::kTileTokens * ((size_t) cols / 2u + (size_t) cols / 16u);
}

double dot_nvfp4_row_f64(const uint8_t* w_row_blocks, const uint8_t* a_codes,
                           const uint8_t* a_scales, int w_cols) {
    const int nblk = w_cols / 64;
    double sum = 0.0;
    for (int b = 0; b < nblk; ++b) {
        const uint8_t* wb = w_row_blocks + (size_t) b * 36u;
        const uint8_t* wd = wb;
        const uint8_t* wq = wb + 4;
        for (int s = 0; s < 4; ++s) {
            const double ws = (double) ue4m3_to_f32_cpu(wd[s]);
            const int g = b * 4 + s;
            const double as = (double) ue4m3_to_f32_cpu(a_scales[g]);
            const uint8_t* ac = a_codes + (size_t) g * 8u;
            double sub = 0.0;
            for (int j = 0; j < 8; ++j) {
                const uint8_t wbyte = wq[8 * s + j];
                const double w_lo = (double) e2m1_lut_cpu(wbyte & 15u);
                const double w_hi = (double) e2m1_lut_cpu(wbyte >> 4);
                const uint8_t ab_lo = ac[j >> 1];
                const double a_lo = (double) e2m1_lut_cpu((j & 1) ? (ab_lo >> 4) : (ab_lo & 15u));
                const uint8_t ab_hi = ac[(j + 8) >> 1];
                const double a_hi = (double) e2m1_lut_cpu((j & 1) ? (ab_hi >> 4) : (ab_hi & 15u));
                sub += w_lo * a_lo + w_hi * a_hi;
            }
            sum += sub * ws * as;
        }
    }
    return sum;
}

struct BlobLayout {
    size_t gu_bytes = 0;
    size_t down_off = 0;
    size_t down_bytes = 0;
    size_t tail_off = 0;
    size_t stride = 0;
};

BlobLayout make_blob_layout() {
    BlobLayout L;
    const size_t gu_row_bytes = (size_t) (kEmbd / 64) * 36u;
    const size_t dn_row_bytes = (size_t) (kFf / 64) * 36u;
    L.gu_bytes = (size_t) (2 * kFf) * gu_row_bytes;
    L.down_off = (L.gu_bytes + 255u) & ~size_t(255);
    L.down_bytes = (size_t) kEmbd * dn_row_bytes;
    L.tail_off = (L.down_off + L.down_bytes + 255u) & ~size_t(255);
    L.stride = (L.tail_off + 16u + 255u) & ~size_t(255);
    return L;
}

std::vector<uint8_t> make_expert_blobs(int n_experts, const BlobLayout& L, uint64_t seed) {
    Rng rng(seed);
    std::vector<uint8_t> blobs((size_t) n_experts * L.stride, 0);
    const size_t gu_row_bytes = (size_t) (kEmbd / 64) * 36u;
    const size_t dn_row_bytes = (size_t) (kFf / 64) * 36u;

    auto fill_mat = [&](uint8_t* dst, int rows, int cols, size_t row_bytes) {
        const int nblk = cols / 64;
        for (int r = 0; r < rows; ++r) {
            uint8_t* row = dst + (size_t) r * row_bytes;
            for (int b = 0; b < nblk; ++b) {
                uint8_t* wb = row + (size_t) b * 36u;
                for (int s = 0; s < 4; ++s) wb[s] = rng.random_finite_ue4m3();
                for (int j = 0; j < 32; ++j) wb[4 + j] = rng.random_e2m1_pair();
            }
        }
    };

    for (int e = 0; e < n_experts; ++e) {
        uint8_t* blob = blobs.data() + (size_t) e * L.stride;
        fill_mat(blob, 2 * kFf, kEmbd, gu_row_bytes);
        fill_mat(blob + L.down_off, kEmbd, kFf, dn_row_bytes);
        float tail[4] = {rng.uniform(0.05f, 0.25f), rng.uniform(0.05f, 0.25f), rng.uniform(0.25f, 0.75f), 0.0f};
        std::memcpy(blob + L.tail_off, tail, sizeof(tail));
    }
    return blobs;
}

template <typename T>
T* dalloc(size_t count) {
    T* p = nullptr;
    HIP_CHECK(hipMalloc(&p, count * sizeof(T)));
    return p;
}

struct OracleMetrics {
    bool pass = false;
    bool finite = true;
    double gu_agg_rel = 0.0;
    double gu_max_abs = 0.0;
    double gu_cos = 0.0;
    double dn_agg_rel = 0.0;
    double dn_max_abs = 0.0;
    double dn_cos = 0.0;
    std::string fail_reason;
};

struct ShapeResult {
    int T = 0;
    int total_rows = 0;
    double median_us = 0.0;
    double min_us = 0.0;
    double max_us = 0.0;
    size_t bytes = 0;
    double gbps = 0.0;
    OracleMetrics oracle;
};

size_t bytes_moved_for_shape(int T, int n_experts, const BlobLayout& L) {
    const int total_rows = n_experts * T;
    size_t b = 0;
    b += (size_t) n_experts * (L.gu_bytes + L.down_bytes);             // gate/up + down weight reads
    b += (size_t) total_rows * (size_t) (kEmbd / 2 + kEmbd / 16);      // a4x reads
    b += (size_t) total_rows * (size_t) kFf * sizeof(float) * 2u;      // h write + read (approx)
    b += (size_t) total_rows * (size_t) (kFf / 2 + kFf / 16);          // a4h reads
    b += (size_t) total_rows * (size_t) kEmbd * sizeof(float);         // dm write
    return b;
}

std::vector<int> sample_rows_for_expert(int r0, int r1, bool full_oracle) {
    std::vector<int> rows;
    const int cnt = r1 - r0;
    if (full_oracle || cnt <= 16) {
        for (int r = r0; r < r1; ++r) rows.push_back(r);
        return rows;
    }
    auto add = [&](int local_r) {
        if (local_r >= 0 && local_r < cnt) {
            const int r = r0 + local_r;
            if (std::find(rows.begin(), rows.end(), r) == rows.end()) rows.push_back(r);
        }
    };
    for (int i = 0; i < 4; ++i) add(i);
    for (int i = -2; i <= 2; ++i) add(64 + i);
    for (int i = -4; i <= -1; ++i) add(cnt + i);
    for (int k = 1; k <= 4; ++k) add((k * cnt) / 5);
    std::sort(rows.begin(), rows.end());
    return rows;
}

struct DevBuffers {
    uint8_t* blobs = nullptr;
    int32_t* bounds = nullptr;
    int32_t* ids = nullptr;
    int32_t* tile_off = nullptr;
    int32_t* blk_off = nullptr;
    float* x = nullptr;
    uint8_t* a4x = nullptr;
    float* gsx = nullptr;
    float* h = nullptr;
    uint8_t* a4h = nullptr;
    float* gsh = nullptr;
    float* dm = nullptr;

    void alloc_and_init(const std::vector<uint8_t>& h_blobs, int n_experts, int T, uint64_t seed) {
        const int total_rows = n_experts * T;
        std::vector<int32_t> h_bounds((size_t) n_experts + 1);
        for (int e = 0; e <= n_experts; ++e) h_bounds[e] = e * T;
        std::vector<int32_t> h_ids(total_rows);
        for (int r = 0; r < total_rows; ++r) h_ids[r] = r;

        Rng rng(seed);
        std::vector<float> h_x((size_t) total_rows * kEmbd);
        for (float& v : h_x) v = rng.uniform(-1.0f, 1.0f);

        blobs = dalloc<uint8_t>(h_blobs.size());
        bounds = dalloc<int32_t>(h_bounds.size());
        ids = dalloc<int32_t>(h_ids.size());
        tile_off = dalloc<int32_t>(n_experts + 1);
        blk_off = dalloc<int32_t>(n_experts + 1);
        x = dalloc<float>(h_x.size());
        a4x = dalloc<uint8_t>(fp4::token_bytes(total_rows, kEmbd));
        gsx = dalloc<float>(total_rows);
        h = dalloc<float>((size_t) total_rows * kFf);
        a4h = dalloc<uint8_t>(fp4::a4_bytes(total_rows, kFf, n_experts));
        gsh = dalloc<float>(fp4::scale_count(total_rows, n_experts));
        dm = dalloc<float>((size_t) total_rows * kEmbd);

        HIP_CHECK(hipMemcpy(blobs, h_blobs.data(), h_blobs.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(bounds, h_bounds.data(), h_bounds.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ids, h_ids.data(), h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(h, 0, (size_t) total_rows * kFf * sizeof(float)));
        HIP_CHECK(hipMemset(dm, 0, (size_t) total_rows * kEmbd * sizeof(float)));

        fp4::plan_blocks(bounds, n_experts, tile_off, blk_off, nullptr, nullptr);
        fp4::quantize_tokens(x, total_rows, kEmbd, kEmbd, a4x, gsx, nullptr, false);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
    }

    void free_all() {
        HIP_CHECK(hipFree(blobs));
        HIP_CHECK(hipFree(bounds));
        HIP_CHECK(hipFree(ids));
        HIP_CHECK(hipFree(tile_off));
        HIP_CHECK(hipFree(blk_off));
        HIP_CHECK(hipFree(x));
        HIP_CHECK(hipFree(a4x));
        HIP_CHECK(hipFree(gsx));
        HIP_CHECK(hipFree(h));
        HIP_CHECK(hipFree(a4h));
        HIP_CHECK(hipFree(gsh));
        HIP_CHECK(hipFree(dm));
    }
};

void make_products(const DevBuffers& db, const BlobLayout& L, int n_experts, int T,
                   fp4::Product& gu, fp4::Product& dn) {
    const int total_rows = n_experts * T;
    const int64_t blocks = fp4::max_blocks(total_rows, n_experts);

    gu = fp4::Product{};
    gu.base = db.blobs;
    gu.stride = L.stride;
    gu.w_off = 0;
    gu.w_rows = 2 * kFf;
    gu.w_cols = kEmbd;
    gu.n = n_experts;
    gu.a4 = db.a4x;
    gu.gs = db.gsx;
    gu.bounds = db.bounds;
    gu.tile_off = db.tile_off;
    gu.blk_off = db.blk_off;
    gu.blocks = blocks;
    gu.ids = db.ids;
    gu.tokens = total_rows;
    gu.swiglu = true;
    gu.tail_off = L.tail_off;
    gu.dst = db.h;
    gu.ld_dst = kFf;
    gu.max_rows = T;
    gu.two = false;

    dn = fp4::Product{};
    dn.base = db.blobs;
    dn.stride = L.stride;
    dn.w_off = L.down_off;
    dn.w_rows = kEmbd;
    dn.w_cols = kFf;
    dn.n = n_experts;
    dn.a4 = db.a4h;
    dn.gs = db.gsh;
    dn.bounds = db.bounds;
    dn.tile_off = db.tile_off;
    dn.blk_off = db.blk_off;
    dn.blocks = blocks;
    dn.ids = nullptr;
    dn.tokens = total_rows;
    dn.swiglu = false;
    dn.dst = db.dm;
    dn.ld_dst = kEmbd;
    dn.max_rows = T;
    dn.two = false;
}

OracleMetrics verify_shape(const std::vector<uint8_t>& h_blobs, const BlobLayout& L,
                           int n_experts, int T, bool full_oracle, uint64_t seed) {
    OracleMetrics m;
    const int total_rows = n_experts * T;
    DevBuffers db{};
    db.alloc_and_init(h_blobs, n_experts, T, seed);

    fp4::Product gu{}, dn{};
    make_products(db, L, n_experts, T, gu, dn);

    fp4::run(gu, nullptr);
    fp4::quantize(db.h, nullptr, db.bounds, db.tile_off, n_experts, db.a4h, db.gsh, kFf, kFf, total_rows, nullptr, false);
    fp4::run(dn, nullptr);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> h_gu((size_t) total_rows * kFf);
    std::vector<float> h_dm((size_t) total_rows * kEmbd);
    std::vector<uint8_t> h_a4x(fp4::token_bytes(total_rows, kEmbd));
    std::vector<float> h_gsx(total_rows);
    std::vector<uint8_t> h_a4h(fp4::a4_bytes(total_rows, kFf, n_experts));
    std::vector<float> h_gsh(fp4::scale_count(total_rows, n_experts));
    std::vector<int32_t> h_toff(n_experts + 1);

    HIP_CHECK(hipMemcpy(h_gu.data(), db.h, h_gu.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_dm.data(), db.dm, h_dm.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_a4x.data(), db.a4x, h_a4x.size(), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_gsx.data(), db.gsx, h_gsx.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_a4h.data(), db.a4h, h_a4h.size(), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_gsh.data(), db.gsh, h_gsh.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_toff.data(), db.tile_off, h_toff.size() * sizeof(int32_t), hipMemcpyDeviceToHost));

    for (float v : h_gu) {
        if (!std::isfinite(v)) { m.finite = false; m.fail_reason = "non-finite gate/up H"; break; }
    }
    if (m.finite) {
        for (float v : h_dm) {
            if (!std::isfinite(v)) { m.finite = false; m.fail_reason = "non-finite down output"; break; }
        }
    }

    if (m.finite) {
        const size_t gu_row_bytes = (size_t) (kEmbd / 64) * 36u;
        const size_t dn_row_bytes = (size_t) (kFf / 64) * 36u;
        const uint8_t* a4x_scales = h_a4x.data() + tok_scale_off_cpu(total_rows, kEmbd);

        double gu_e2 = 0.0, gu_r2 = 0.0, gu_dot = 0.0, gu_na = 0.0, gu_nb = 0.0;
        double dn_e2 = 0.0, dn_r2 = 0.0, dn_dot = 0.0, dn_na = 0.0, dn_nb = 0.0;

        for (int e = 0; e < n_experts; ++e) {
            const uint8_t* blob = h_blobs.data() + (size_t) e * L.stride;
            const uint8_t* w_gate = blob;
            const uint8_t* w_up = blob + (size_t) kFf * gu_row_bytes;
            const uint8_t* w_down = blob + L.down_off;
            float tail[4] = {};
            std::memcpy(tail, blob + L.tail_off, sizeof(tail));

            const int r0 = e * T;
            const int r1 = (e + 1) * T;
            const std::vector<int> rows = sample_rows_for_expert(r0, r1, full_oracle);
            for (int row : rows) {
                const int local_r = row - r0;
                const uint8_t* ac_x = h_a4x.data() + (size_t) row * (size_t) (kEmbd / 2);
                const uint8_t* as_x = a4x_scales + (size_t) row * (size_t) (kEmbd / 16);
                const double gs_x = (double) h_gsx[row];

                for (int o = 0; o < kFf; ++o) {
                    const double g = dot_nvfp4_row_f64(w_gate + (size_t) o * gu_row_bytes, ac_x, as_x, kEmbd) * gs_x * (double) tail[0];
                    const double u = dot_nvfp4_row_f64(w_up + (size_t) o * gu_row_bytes, ac_x, as_x, kEmbd) * gs_x * (double) tail[1];
                    const double ref = (g / (1.0 + std::exp(-g))) * u * (double) tail[2];
                    const double got = (double) h_gu[(size_t) row * kFf + o];
                    const double d = std::fabs(got - ref);
                    m.gu_max_abs = std::max(m.gu_max_abs, d);
                    gu_e2 += d * d;
                    gu_r2 += ref * ref;
                    gu_dot += got * ref;
                    gu_na += got * got;
                    gu_nb += ref * ref;
                }

                const int tile = h_toff[e] + (local_r / fp4::kTileTokens);
                const int rt = local_r % fp4::kTileTokens;
                const uint8_t* tbase = h_a4h.data() + (size_t) tile * tile_stride_bytes_cpu(kFf);
                const uint8_t* ac_h = tbase + (size_t) rt * (size_t) (kFf / 2);
                const uint8_t* as_h = tbase + (size_t) fp4::kTileTokens * (size_t) (kFf / 2) + (size_t) rt * (size_t) (kFf / 16);
                const double gs_h = (double) h_gsh[(size_t) tile * fp4::kTileTokens + rt];

                for (int o = 0; o < kEmbd; ++o) {
                    const double ref = dot_nvfp4_row_f64(w_down + (size_t) o * dn_row_bytes, ac_h, as_h, kFf) * gs_h;
                    const double got = (double) h_dm[(size_t) row * kEmbd + o];
                    const double d = std::fabs(got - ref);
                    m.dn_max_abs = std::max(m.dn_max_abs, d);
                    dn_e2 += d * d;
                    dn_r2 += ref * ref;
                    dn_dot += got * ref;
                    dn_na += got * got;
                    dn_nb += ref * ref;
                }
            }
        }

        m.gu_agg_rel = gu_r2 > 0.0 ? std::sqrt(gu_e2 / gu_r2) : 0.0;
        m.gu_cos = (gu_na > 0.0 && gu_nb > 0.0) ? (gu_dot / (std::sqrt(gu_na) * std::sqrt(gu_nb))) : 0.0;
        m.dn_agg_rel = dn_r2 > 0.0 ? std::sqrt(dn_e2 / dn_r2) : 0.0;
        m.dn_cos = (dn_na > 0.0 && dn_nb > 0.0) ? (dn_dot / (std::sqrt(dn_na) * std::sqrt(dn_nb))) : 0.0;

        if (m.gu_agg_rel > kTolAggRel) m.fail_reason = "gate/up agg_rel exceeds tolerance";
        else if (m.gu_cos < kMinCos) m.fail_reason = "gate/up cosine similarity below threshold";
        else if (m.dn_agg_rel > kTolAggRel) m.fail_reason = "down agg_rel exceeds tolerance";
        else if (m.dn_cos < kMinCos) m.fail_reason = "down cosine similarity below threshold";
        else m.pass = true;
    }

    db.free_all();
    return m;
}

ShapeResult bench_shape(const std::vector<uint8_t>& h_blobs, const BlobLayout& L,
                        int n_experts, int T, bool full_oracle, int warmup, int iters, uint64_t seed) {
    ShapeResult res;
    res.T = T;
    res.total_rows = n_experts * T;
    res.bytes = bytes_moved_for_shape(T, n_experts, L);
    res.oracle = verify_shape(h_blobs, L, n_experts, T, full_oracle, seed);
    if (!res.oracle.pass) return res;

    DevBuffers db{};
    db.alloc_and_init(h_blobs, n_experts, T, seed ^ 0x9e3779b97f4a7c15ull);
    fp4::Product gu{}, dn{};
    make_products(db, L, n_experts, T, gu, dn);

    fp4::run(gu, nullptr);
    fp4::quantize(db.h, nullptr, db.bounds, db.tile_off, n_experts, db.a4h, db.gsh, kFf, kFf, res.total_rows, nullptr, false);
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t ev_s = nullptr, ev_e = nullptr;
    HIP_CHECK(hipEventCreate(&ev_s));
    HIP_CHECK(hipEventCreate(&ev_e));

    for (int i = 0; i < warmup; ++i) {
        fp4::run(gu, nullptr);
        fp4::run(dn, nullptr);
    }
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<double> samples_us;
    samples_us.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipEventRecord(ev_s, nullptr));
        fp4::run(gu, nullptr);
        fp4::run(dn, nullptr);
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
    db.free_all();
    return res;
}

std::vector<int> parse_shapes(const char* s) {
    std::vector<int> out;
    const char* p = s;
    while (*p) {
        char* end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end == p) break;
        if (v >= 1 && v <= 4096) out.push_back((int) v);
        p = end;
        if (*p == ',') ++p;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> shapes = {16, 64, 128};
    int n_experts = 8;
    int iters = 100;
    int warmup = 60;
    bool json = false;
    bool verify_only = false;
    bool free_vram_only = false;
    bool full_oracle = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--shapes") == 0 && i + 1 < argc) shapes = parse_shapes(argv[++i]);
        else if (std::strcmp(argv[i], "--experts") == 0 && i + 1 < argc) n_experts = std::clamp(std::atoi(argv[++i]), 1, 64);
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
        std::fprintf(stderr, "No valid shapes specified (valid range 1..4096)\n");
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

    const BlobLayout L = make_blob_layout();
    const std::vector<uint8_t> h_blobs = make_expert_blobs(n_experts, L, 0x20261231ull);

    std::vector<ShapeResult> results;
    bool all_pass = true;
    for (int T : shapes) {
        const uint64_t seed = 0x20261231ull + (uint64_t) T * 1009ull;
        ShapeResult r;
        if (verify_only) {
            r.T = T;
            r.total_rows = n_experts * T;
            r.bytes = bytes_moved_for_shape(T, n_experts, L);
            r.oracle = verify_shape(h_blobs, L, n_experts, T, full_oracle, seed);
        } else {
            r = bench_shape(h_blobs, L, n_experts, T, full_oracle, warmup, iters, seed);
        }
        if (!r.oracle.pass) all_pass = false;
        results.push_back(r);
        if (!r.oracle.pass) break;
    }

    if (json) {
        std::printf("{\n");
        std::printf("  \"arch\": \"%s\",\n", prop.gcnArchName);
        std::printf("  \"device\": \"%s\",\n", prop.name);
        std::printf("  \"experts\": %d,\n", n_experts);
        std::printf("  \"iters\": %d,\n", iters);
        std::printf("  \"warmup\": %d,\n", warmup);
        std::printf("  \"free_vram_mib\": %.1f,\n", (double) free_b / (1024.0 * 1024.0));
        std::printf("  \"total_vram_mib\": %.1f,\n", (double) total_b / (1024.0 * 1024.0));
        std::printf("  \"shape\": {\"name\":\"kA3b_moe_fp4\",\"n_embd\":%d,\"ff\":%d,\"experts\":%d},\n",
                    kEmbd, kFf, n_experts);
        std::printf("  \"oracle_pass\": %s,\n", all_pass ? "true" : "false");
        std::printf("  \"results\": [\n");
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            std::printf("    {\"T\":%d,\"total_rows\":%d,\"oracle_pass\":%s,\"finite\":%s,\"median_us\":%.4f,\"min_us\":%.4f,\"max_us\":%.4f,\"bytes\":%zu,\"gbps\":%.2f,\"gu_agg_rel\":%.3e,\"gu_max_abs\":%.3e,\"gu_cos\":%.8f,\"dn_agg_rel\":%.3e,\"dn_max_abs\":%.3e,\"dn_cos\":%.8f,\"fail_reason\":\"%s\"}%s\n",
                        r.T, r.total_rows, r.oracle.pass ? "true" : "false", r.oracle.finite ? "true" : "false",
                        r.median_us, r.min_us, r.max_us, r.bytes, r.gbps,
                        r.oracle.gu_agg_rel, r.oracle.gu_max_abs, r.oracle.gu_cos,
                        r.oracle.dn_agg_rel, r.oracle.dn_max_abs, r.oracle.dn_cos,
                        r.oracle.fail_reason.c_str(),
                        (i + 1 < results.size()) ? "," : "");
        }
        std::printf("  ]\n}\n");
    } else {
        std::printf("Device: %s (%s) | free=%.1f/%.1f MiB\n",
                    prop.name, prop.gcnArchName,
                    (double) free_b / (1024.0 * 1024.0), (double) total_b / (1024.0 * 1024.0));
        std::printf("Shape: Qwen4-35B-A3B kA3b moe_fp4 (n_embd=%d ff=%d experts=%d) warmup=%d iters=%d\n",
                    kEmbd, kFf, n_experts, warmup, iters);
        for (const auto& r : results) {
            std::printf("  T=%d (rows=%d) oracle=%s | median=%.3f us (min=%.3f max=%.3f) | bytes=%zu | eff_bw=%.2f GB/s\n",
                        r.T, r.total_rows, r.oracle.pass ? "PASS" : "FAIL",
                        r.median_us, r.min_us, r.max_us, r.bytes, r.gbps);
            std::printf("       errs: gu_rel=%.2e gu_max=%.2e gu_cos=%.7f | dn_rel=%.2e dn_max=%.2e dn_cos=%.7f%s%s\n",
                        r.oracle.gu_agg_rel, r.oracle.gu_max_abs, r.oracle.gu_cos,
                        r.oracle.dn_agg_rel, r.oracle.dn_max_abs, r.oracle.dn_cos,
                        r.oracle.fail_reason.empty() ? "" : " | REASON: ",
                        r.oracle.fail_reason.c_str());
        }
        std::printf("Overall oracle: %s\n", all_pass ? "PASS" : "FAIL");
    }

    return all_pass ? 0 : 2;
}
