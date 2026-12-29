// tests/qwen4exp/qsa_union_q4_parity_test.cpp - Parity test for pipelined uint4 Q4_0 block-union prompt attention
// (qsa_prompt_attn_union_q4_bf16) against reference qsa_prompt_attn_batch + fwht256_inplace_cuda + BF16 gate.
#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

static uint16_t bf16_from_f32(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t r = ((u >> 16) & 1u) + 0x7FFFu;
    return (uint16_t) ((u + r) >> 16);
}
static float f32_from_bf16(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

static bool run_case(const char* name, int n_q, int n_pages, int sel_per_q, int cap, bool test_rowq, bool inject_bad_scale,
                     std::mt19937& rng) {
    QsaShapes s{};
    s.n_head = 16;
    s.n_head_kv = 2;
    s.head_dim = 256;
    s.page_size = 4;
    s.idx_block = 4;
    const int n_cells = n_pages * (int) s.page_size;
    const int row_bytes = (int) kv_q4_bytes_per_head(256);   // 144

    std::uniform_real_distribution<float> dist_q(-0.35f, 0.35f);
    std::uniform_real_distribution<float> dist_d(0.01f, 0.12f);
    std::uniform_int_distribution<int> dist_b(0, 255);
    std::uniform_real_distribution<float> dist_g(-2.0f, 2.0f);

    std::vector<float> h_q((size_t) n_q * s.n_head * s.head_dim);
    for (auto& v : h_q) v = dist_q(rng);

    std::vector<uint16_t> h_qfull((size_t) n_q * s.n_head * 512, 0);
    for (int qi = 0; qi < n_q; ++qi)
        for (int h = 0; h < s.n_head; ++h)
            for (int d = 0; d < 256; ++d)
                h_qfull[((size_t) qi * s.n_head + h) * 512 + 256 + d] = bf16_from_f32(dist_g(rng));

    // Shuffled non-identity page table
    std::vector<int32_t> h_pt((size_t) n_pages);
    for (int i = 0; i < n_pages; ++i) h_pt[i] = i;
    std::shuffle(h_pt.begin(), h_pt.end(), rng);

    const size_t pool_rows = (size_t) n_pages * s.n_head_kv * s.page_size;
    std::vector<uint8_t> h_k(pool_rows * row_bytes), h_v(pool_rows * row_bytes);
    for (size_t r = 0; r < pool_rows; ++r) {
        for (int b = 0; b < 8; ++b) {
            uint16_t dk = f16_from_f32(dist_d(rng));
            uint16_t dv = f16_from_f32(dist_d(rng));
            if (inject_bad_scale && r == 3 && b == 2) { dk = 0x7C00; dv = 0x7E00; }  // inf / nan
            std::memcpy(h_k.data() + r * row_bytes + b * 18, &dk, 2);
            std::memcpy(h_v.data() + r * row_bytes + b * 18, &dv, 2);
            for (int j = 0; j < 16; ++j) {
                h_k[r * row_bytes + b * 18 + 2 + j] = (uint8_t) dist_b(rng);
                h_v[r * row_bytes + b * 18 + 2 + j] = (uint8_t) dist_b(rng);
            }
        }
    }

    // Build selected cell ids and step metadata
    std::vector<int32_t> h_ids((size_t) n_q * cap, 0);
    std::vector<int32_t> h_steps((size_t) n_q * kStepCount, 0);
    std::vector<int> all_blks((size_t) n_pages);
    for (int i = 0; i < n_pages; ++i) all_blks[i] = i;
    for (int qi = 0; qi < n_q; ++qi) {
        const int n_blk = std::min(n_pages, sel_per_q / 4);
        int w = 0;
        if (n_blk * 4 == sel_per_q && qi < 8 && n_pages >= 8 * n_blk) {
            // Wide disjoint blocks option (triggers split_d when union > ULIMIT)
            for (int bi = 0; bi < n_blk; ++bi) {
                const int blk = qi * n_blk + bi;
                for (int r = 0; r < 4; ++r) h_ids[(size_t) qi * cap + w++] = blk * 4 + r;
            }
        } else {
            std::shuffle(all_blks.begin(), all_blks.end(), rng);
            std::sort(all_blks.begin(), all_blks.begin() + n_blk);
            for (int bi = 0; bi < n_blk; ++bi)
                for (int r = 0; r < 4 && w < sel_per_q; ++r)
                    h_ids[(size_t) qi * cap + w++] = all_blks[bi] * 4 + r;
        }
        h_steps[(size_t) qi * kStepCount + kStepWidth] = w;
        h_steps[(size_t) qi * kStepCount + kStepPos] = n_cells - 1;
        h_steps[(size_t) qi * kStepCount + kStepNBid] = n_pages - 1;
    }

    float *d_q = nullptr, *d_ref_attn = nullptr, *d_q_scales = nullptr;
    uint16_t *d_qfull = nullptr, *d_out_union = nullptr;
    uint8_t *d_k = nullptr, *d_v = nullptr;
    int32_t *d_pt = nullptr, *d_ids = nullptr, *d_steps = nullptr;
    int8_t* d_q_codes = nullptr;
    void* d_scratch = nullptr;
    const uint64_t scr_bytes = qsa_prompt_union_scratch_bytes(n_q);
    const size_t out_n = (size_t) n_q * s.n_head * s.head_dim;

    auto ok_all =
        cudaMalloc(&d_q, h_q.size() * 4) == cudaSuccess &&
        cudaMalloc(&d_qfull, h_qfull.size() * 2) == cudaSuccess &&
        cudaMalloc(&d_k, h_k.size()) == cudaSuccess &&
        cudaMalloc(&d_v, h_v.size()) == cudaSuccess &&
        cudaMalloc(&d_pt, h_pt.size() * 4) == cudaSuccess &&
        cudaMalloc(&d_ids, h_ids.size() * 4) == cudaSuccess &&
        cudaMalloc(&d_steps, h_steps.size() * 4) == cudaSuccess &&
        cudaMalloc(&d_ref_attn, out_n * 4) == cudaSuccess &&
        cudaMalloc(&d_out_union, out_n * 2) == cudaSuccess &&
        cudaMalloc(&d_scratch, scr_bytes) == cudaSuccess &&
        (!test_rowq || (cudaMalloc(&d_q_codes, out_n) == cudaSuccess && cudaMalloc(&d_q_scales, (size_t) n_q * 4) == cudaSuccess));
    if (!ok_all) {
        std::printf("FAIL %s: cudaMalloc failed\n", name);
        return false;
    }
    cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_qfull, h_qfull.data(), h_qfull.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v.data(), h_v.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(d_out_union, 0, out_n * 2);
    cudaMemset(d_ref_attn, 0, out_n * 4);

    QsaAttnPools pools{};
    pools.k_q4 = d_k;
    pools.v_q4 = d_v;
    pools.page_table = d_pt;
    pools.kv_fp4 = false;

    // Independent CPU float64 reference: exact q4_0 dequant -> QK softmax -> PV -> FWHT-256 -> BF16 sigmoid gate.
    auto dequant_q4_row = [&](const std::vector<uint8_t>& pool, size_t row, double out[256]) {
        const uint8_t* rp = pool.data() + row * row_bytes;
        for (int b = 0; b < 8; ++b) {
            uint16_t db;
            std::memcpy(&db, rp + b * 18, 2);
            float df = f32_from_f16(db);
            if (!std::isfinite(df)) df = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = rp[b * 18 + 2 + j];
                out[b * 32 + j]      = (double) df * ((int) (byte & 0x0F) - 8);
                out[b * 32 + 16 + j] = (double) df * ((int) (byte >> 4) - 8);
            }
        }
    };
    auto fwht256_cpu = [](double x[256]) {
        for (int len = 1; len < 256; len <<= 1) {
            for (int i = 0; i < 256; i += 2 * len) {
                for (int j = 0; j < len; ++j) {
                    const double a = x[i + j], b = x[i + j + len];
                    x[i + j] = a + b;
                    x[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < 256; ++i) x[i] *= (1.0 / 16.0);
    };

    // Union path
    if (!qsa_prompt_attn_union_q4_bf16(d_q, pools, d_ids, d_steps, cap, s, d_qfull, d_out_union, n_q,
                                       d_scratch, scr_bytes, nullptr, d_q_codes, d_q_scales)) {
        std::printf("FAIL %s: qsa_prompt_attn_union_q4_bf16 returned false\n", name);
        return false;
    }
    cudaDeviceSynchronize();

    std::vector<uint16_t> h_out(out_n);
    cudaMemcpy(h_out.data(), d_out_union, out_n * 2, cudaMemcpyDeviceToHost);

    double max_abs = 0.0, max_rel = 0.0, sq_err = 0.0, sq_ref = 0.0;
    int bad_nan = 0, printed = 0;
    const double q_scale = 1.0 / 16.0;
    for (int qi = 0; qi < n_q; ++qi) {
        const int w = h_steps[(size_t) qi * kStepCount + kStepWidth];
        int qi_diffs = 0;
        double qi_sq_err = 0.0, qi_sq_ref = 0.0;
        for (int kv_h = 0; kv_h < s.n_head_kv; ++kv_h) {
            std::vector<double> scores((size_t) w * 8, 0.0);
            std::vector<double> mx(8, -1e300);
            for (int k_i = 0; k_i < w; ++k_i) {
                const int cell = h_ids[(size_t) qi * cap + k_i];
                const int page = h_pt[(size_t) (cell / (int) s.page_size)];
                const size_t row = ((size_t) page * s.n_head_kv + kv_h) * s.page_size + (cell % (int) s.page_size);
                double kk[256];
                dequant_q4_row(h_k, row, kk);
                for (int hl = 0; hl < 8; ++hl) {
                    const int h = kv_h * 8 + hl;
                    const float* qr = h_q.data() + ((size_t) qi * s.n_head + h) * 256;
                    double dot = 0.0;
                    for (int d = 0; d < 256; ++d) dot += (double) qr[d] * kk[d];
                    const double sc = dot * q_scale;
                    scores[(size_t) k_i * 8 + hl] = sc;
                    mx[hl] = std::max(mx[hl], sc);
                }
            }
            double sum[8] = {};
            for (int k_i = 0; k_i < w; ++k_i)
                for (int hl = 0; hl < 8; ++hl) {
                    const double p = std::exp(scores[(size_t) k_i * 8 + hl] - mx[hl]);
                    scores[(size_t) k_i * 8 + hl] = p;
                    sum[hl] += p;
                }
            double out_h[8][256] = {};
            for (int k_i = 0; k_i < w; ++k_i) {
                const int cell = h_ids[(size_t) qi * cap + k_i];
                const int page = h_pt[(size_t) (cell / (int) s.page_size)];
                const size_t row = ((size_t) page * s.n_head_kv + kv_h) * s.page_size + (cell % (int) s.page_size);
                double vv[256];
                dequant_q4_row(h_v, row, vv);
                for (int hl = 0; hl < 8; ++hl) {
                    const double wt = scores[(size_t) k_i * 8 + hl] / sum[hl];
                    for (int d = 0; d < 256; ++d) out_h[hl][d] += wt * vv[d];
                }
            }
            for (int hl = 0; hl < 8; ++hl) {
                fwht256_cpu(out_h[hl]);
                const int h = kv_h * 8 + hl;
                for (int d = 0; d < 256; ++d) {
                    const size_t at = ((size_t) qi * s.n_head + h) * 256 + d;
                    const float g = f32_from_bf16(h_qfull[((size_t) qi * s.n_head + h) * 512 + 256 + d]);
                    const float ref_g = f32_from_f16(f16_from_f32((float) (out_h[hl][d] * (1.0 / (1.0 + std::exp(-(double) g))))));
                    const float got_g = f32_from_f16(h_out[at]);
                    if (!std::isfinite(got_g)) {
                        ++bad_nan;
                        if (printed < 5) { std::printf("  NAN qi=%d h=%d d=%d ref=%.5f\n", qi, h, d, ref_g); ++printed; }
                        continue;
                    }
                    const double err = std::fabs((double) got_g - (double) ref_g);
                    if (err > 1e-2 && printed < 8) {
                        std::printf("  DIFF qi=%d h=%d d=%d got=%.5f ref=%.5f\n", qi, h, d, got_g, ref_g);
                        ++printed;
                    }
                    max_abs = std::max(max_abs, err);
                    const double denom = std::max(std::fabs((double) ref_g), 1e-2);
                    max_rel = std::max(max_rel, err / denom);
                    sq_err += err * err;
                    sq_ref += (double) ref_g * (double) ref_g;
                }
            }
        }
    }
    const double rel_l2 = std::sqrt(sq_err / std::max(sq_ref, 1e-12));

    bool rowq_ok = true;
    if (test_rowq) {
        std::vector<float> h_sc((size_t) n_q);
        std::vector<int8_t> h_cd(out_n);
        cudaMemcpy(h_sc.data(), d_q_scales, (size_t) n_q * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_cd.data(), d_q_codes, out_n, cudaMemcpyDeviceToHost);
        for (int qi = 0; qi < n_q; ++qi) {
            float amax = 0.0f;
            for (int c = 0; c < s.n_head * 256; ++c) amax = std::max(amax, std::fabs(f32_from_f16(h_out[(size_t) qi * s.n_head * 256 + c])));
            const float exp_sc = amax > 0.0f ? amax / 127.0f : 1.0f;
            if (!std::isfinite(h_sc[qi]) || std::fabs(h_sc[qi] - exp_sc) > 1e-4f) {
                rowq_ok = false;
                std::printf("  rowq scale mismatch qi=%d got=%g exp=%g\n", qi, h_sc[qi], exp_sc);
                break;
            }
        }
    }

    cudaFree(d_q); cudaFree(d_qfull); cudaFree(d_k); cudaFree(d_v); cudaFree(d_pt);
    cudaFree(d_ids); cudaFree(d_steps); cudaFree(d_ref_attn); cudaFree(d_out_union);
    cudaFree(d_scratch);
    if (d_q_codes) cudaFree(d_q_codes);
    if (d_q_scales) cudaFree(d_q_scales);

    const bool pass = (bad_nan == 0) && rowq_ok && (rel_l2 < 1e-2) && (max_abs < 2e-2);
    std::printf("%s %-22s nan=%d max_abs=%.3e rel_l2=%.3e rowq=%s\n",
                pass ? "PASS" : "FAIL", name, bad_nan, max_abs, rel_l2, test_rowq ? (rowq_ok ? "ok" : "BAD") : "off");
    return pass;
}

int main() {
    std::mt19937 rng(42);
    bool ok = true;
    ok &= run_case("sparse_partial_19", 19, 128, 64, 128, false, false, rng);
    ok &= run_case("sparse_rowq_16", 16, 128, 96, 128, true, false, rng);
    ok &= run_case("bad_scale_guard_8", 8, 64, 64, 64, true, true, rng);
    ok &= run_case("split_d_small_8", 8, 2400, 64, 128, true, false, rng);
    // Disjoint 280 blocks x 8 queries = 2240 > ULIMIT (2048) -> exercises split_d_q4_kernel!
    ok &= run_case("split_d_fallback_10", 10, 2400, 1120, 1200, true, false, rng);
    return ok ? 0 : 1;
}
