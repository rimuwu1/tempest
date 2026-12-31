// src/models/qwen4exp/kernels/gdn_dec_hip.cu - single-CTA-per-value-head fused GDN decode recurrence for HIP.
#include "basalt/models/qwen4exp/kernels/gdn_dec_hip.hpp"

#if defined(BASALT_BACKEND_HIP)
#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/q8_1_fm.cuh"
#include <cmath>
#include <cstdint>
#endif

namespace basalt::kernels {

#if !defined(BASALT_BACKEND_HIP)

bool dec_gdn_rec_hip_supported(const DecRecArgs&, int) { return false; }
void dec_gdn_rec_hip(const DecRecArgs&, int, void*) {}

#else

namespace {

static constexpr int kStateDim = 128;

// Per-key-head arrival counter used only when single_in_place && T == 1 and vr = h_v / h_k > 1.
// Zero-initialized at module load; the last arriving CTA for each key head resets its entry to 0 before returning.
__device__ unsigned g_gdn_key_done[64];

template <int MAXT>
__device__ __forceinline__ float conv_silu_seq(const float (&h)[3], const float (&w)[4], const float (&x)[MAXT], int t) {
    const float v0 = t < 3 ? h[t] : x[t - 3];
    const float v1 = t + 1 < 3 ? h[t + 1] : x[t - 2];
    const float v2 = t + 2 < 3 ? h[t + 2] : x[t - 1];
    const float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + x[t] * w[3];
    return sum / (1.0f + __expf(-sum));
}

template <int MAXT, int NJ>
struct HipGdnSm {
    float qn[MAXT][kStateDim];
    float kn[MAXT][kStateDim];
    float v[MAXT][kStateDim];
    float g[MAXT];
    float b[MAXT];
    // Per-subwarp alpha/beta partials (subwarp index < 8/T), finalized by the
    // p==0 warp after the conv __syncthreads, so alpha/beta still overlaps conv.
    float ab_u[MAXT][8];
    float ab_v[MAXT][8];
    float part[2][MAXT][4];
    // Double-buffered on t & 1 so the trailing per-token barrier can be
    // dropped: a fast warp may start the next token's kn loads / kv write
    // while rg==0 warps still finish the previous token's gated store.
    // Safety: reaching token t+2's first write requires passing token
    // t+1's CTA barrier, which all threads must arrive at after finishing
    // token t's store phase, so a buffer is never overwritten while read.
    float red_kv[2][4][kStateDim];
    float red_o[2][4][kStateDim];
    // Only staged for NJ <= 8 (the benchmark shape); larger NJ keeps the global-load path
    // so static LDS stays under the 48 KiB limit for NJ=16 / MAXT=8.
    uint4 wa[(NJ <= 8) ? (NJ * 32) : 1];
    uint4 wb[(NJ <= 8) ? (NJ * 32) : 1];
    float wsum[2][4];
    int is_last;
};

template <int MAXT, int NJ>
__global__ __launch_bounds__(512, 1) void rec_fused_hip_kernel(DecRecArgs a, int T) {
    __shared__ HipGdnSm<MAXT, NJ> sm;

    const int head = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int rank = tid >> 7;        // 0..3 (4 x 32 columns = 128)
    const int rg = (tid >> 5) & 3;    // 0..3 (4 x 32 state rows = 128)
    const int lane = tid & 31;        // 0..31
    const int col = (rank << 5) + lane;
    const int qh = head % a.h_k;
    const int vr = a.h_v / a.h_k;
    const int qk = kStateDim * a.h_k;
    const int C = a.C;
    const int value_dim = kStateDim * a.h_v;
    const bool own_qk = head < a.h_k;
    const bool in_place = a.single_in_place && (T == 1);

    float* const state_rw = const_cast<float*>(a.state);
    float* const hist = state_rw + (size_t) kStateDim * a.h_v * kStateDim;

    // 1. Stage this head's alpha/beta weights in LDS once, cooperatively: every
    // token warp otherwise re-reads the identical weight arrays from global memory.
    // The barrier below only waits for this short staging. The 32 state loads
    // are issued immediately after it, before alpha/conv, so their HBM
    // latency overlaps the alpha and conv1d compute below instead of being
    // exposed as a serial preamble before any compute starts.
    if (NJ <= 8 && tid < NJ * 32) {
        sm.wa[tid] = reinterpret_cast<const uint4*>(a.w_alpha + (size_t) head * a.n_embd)[tid];
        sm.wb[tid] = reinterpret_cast<const uint4*>(a.w_beta + (size_t) head * a.n_embd)[tid];
    }
    __syncthreads();

    // 1b. Coalesced load of the 32 state rows owned by this thread.
    const size_t row_stride = (size_t) a.h_v * kStateDim;
    float* const base = state_rw + ((size_t) (rg * 32) * a.h_v + head) * kStateDim + col;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = base[r * row_stride];

    // 2. Alpha / beta projections (1 warp per token on idle warps 8..15, exact ab_pair<NJ> order).
    const int warp_id = tid >> 5;
    if (warp_id >= 8) {
        const int np = (8 / T < 1) ? 1 : (8 / T);
        const int wslot = warp_id - 8;
        const int t = wslot / np;
        const int p = wslot % np;
        if (t < T) {
        const float4* xt = reinterpret_cast<const float4*>(a.x + (size_t) t * a.n_embd);
        float u = 0.0f, v = 0.0f;
#pragma unroll 1
        for (int q = p; q < NJ; q += np) {
            const int j = lane + 32 * q;
            const float4 xa = xt[2 * j], xb = xt[2 * j + 1];
            const uint4 w = (NJ <= 8) ? sm.wa[j]
                                      : reinterpret_cast<const uint4*>(a.w_alpha + (size_t) head * a.n_embd)[j];
            const uint4 z = (NJ <= 8) ? sm.wb[j]
                                      : reinterpret_cast<const uint4*>(a.w_beta + (size_t) head * a.n_embd)[j];
            u = fmaf(__uint_as_float(w.x << 16), xa.x, u);
            u = fmaf(__uint_as_float(w.x & 0xffff0000u), xa.y, u);
            u = fmaf(__uint_as_float(w.y << 16), xa.z, u);
            u = fmaf(__uint_as_float(w.y & 0xffff0000u), xa.w, u);
            u = fmaf(__uint_as_float(w.z << 16), xb.x, u);
            u = fmaf(__uint_as_float(w.z & 0xffff0000u), xb.y, u);
            u = fmaf(__uint_as_float(w.w << 16), xb.z, u);
            u = fmaf(__uint_as_float(w.w & 0xffff0000u), xb.w, u);
            v = fmaf(__uint_as_float(z.x << 16), xa.x, v);
            v = fmaf(__uint_as_float(z.x & 0xffff0000u), xa.y, v);
            v = fmaf(__uint_as_float(z.y << 16), xa.z, v);
            v = fmaf(__uint_as_float(z.y & 0xffff0000u), xa.w, v);
            v = fmaf(__uint_as_float(z.z << 16), xb.x, v);
            v = fmaf(__uint_as_float(z.z & 0xffff0000u), xb.y, v);
            v = fmaf(__uint_as_float(z.w << 16), xb.z, v);
            v = fmaf(__uint_as_float(z.w & 0xffff0000u), xb.w, v);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            u += __shfl_xor_sync(0xffffffffu, u, off);
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane == 0) {
            sm.ab_u[t][p] = u;
            sm.ab_v[t][p] = v;
        }
        }
    }

    // 3. Causal conv1d + SiLU computed once per CTA: rank 0 handles q and k, rank 1 handles v.
    float hq[3], hk[3], xq[MAXT], xk[MAXT];
    int cq = 0, ck = 0;
    if (rank == 0) {
        const int d = tid;  // 0..127
        cq = qh * kStateDim + d;
        ck = qk + qh * kStateDim + d;
        float wq[4], wk[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wq[j] = a.conv_w[cq * 4 + j];
            wk[j] = a.conv_w[ck * 4 + j];
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            hq[j] = hist[cq * 3 + j];
            hk[j] = hist[ck * 3 + j];
        }
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            xq[t] = t < T ? a.qkv[(size_t) t * C + cq] : 0.0f;
            xk[t] = t < T ? a.qkv[(size_t) t * C + ck] : 0.0f;
        }
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            const float yqt = conv_silu_seq<MAXT>(hq, wq, xq, t);
            const float ykt = conv_silu_seq<MAXT>(hk, wk, xk, t);
            sm.qn[t][d] = yqt;
            sm.kn[t][d] = ykt;
            float sq = yqt * yqt, sk = ykt * ykt;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, off);
                sk += __shfl_xor_sync(0xffffffffu, sk, off);
            }
            if (lane == 0) {
                sm.part[0][t][rg] = sq;
                sm.part[1][t][rg] = sk;
            }
        }
    } else if (rank == 1) {
        const int d = tid - kStateDim;  // 0..127
        const int cv = 2 * qk + head * kStateDim + d;
        float wv[4], hv[3], xv[MAXT];
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[j] = a.conv_w[cv * 4 + j];
#pragma unroll
        for (int j = 0; j < 3; ++j) hv[j] = hist[cv * 3 + j];
#pragma unroll
        for (int t = 0; t < MAXT; ++t) xv[t] = t < T ? a.qkv[(size_t) t * C + cv] : 0.0f;
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            const float yvt = conv_silu_seq<MAXT>(hv, wv, xv, t);
            sm.v[t][d] = yvt;
            if (!in_place && a.h != nullptr) a.h[(size_t) t * C + cv] = yvt;
        }
        if (in_place) {
            hist[cv * 3 + 0] = hv[1];
            hist[cv * 3 + 1] = hv[2];
            hist[cv * 3 + 2] = xv[0];
        }
    }

    __syncthreads();

    // Finalize alpha/beta from subwarp partials. Safe here: the conv barrier
    // above guarantees all partials are written, and the barrier after
    // normalization below guarantees sm.g/sm.b are visible to the recurrence.
    if (warp_id >= 8 && lane == 0) {
        const int np = (8 / T < 1) ? 1 : (8 / T);
        const int wslot = warp_id - 8;
        const int t = wslot / np;
        const int p = wslot % np;
        if (p == 0 && t < T) {
            float u = 0.0f, v = 0.0f;
#pragma unroll
            for (int pp = 0; pp < np; ++pp) {
                u += sm.ab_u[t][pp];
                v += sm.ab_v[t][pp];
            }
            const float be = 1.0f / (1.0f + __expf(-v));
            const float g = u + a.dt[head];
            const float sp = g > 20.0f ? g : log1pf(__expf(g));
            const float al = sp * a.ssm_a[head];
            sm.g[t] = al;
            sm.b[t] = be;
            if (!in_place) {
                if (a.gate != nullptr) a.gate[(size_t) t * a.h_v + head] = al;
                if (a.beta != nullptr) a.beta[(size_t) t * a.h_v + head] = be;
            }
        }
    }

    // 4. L2 normalize q and k; coordinate in-place key-head conv history update across vr CTAs.
    if (in_place && tid == 0) {
        int last = 1;
        if (vr > 1) {
            last = (atomicAdd(&g_gdn_key_done[qh], 1u) == (unsigned) (vr - 1)) ? 1 : 0;
            if (last) g_gdn_key_done[qh] = 0u;
        }
        sm.is_last = last;
    }
    if (rank == 0) {
        const int d = tid;
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            const float ssq = sm.part[0][t][0] + sm.part[0][t][1] + sm.part[0][t][2] + sm.part[0][t][3];
            const float ssk = sm.part[1][t][0] + sm.part[1][t][1] + sm.part[1][t][2] + sm.part[1][t][3];
            const float yqn = sm.qn[t][d] * rsqrtf(ssq + a.eps);
            const float ykn = sm.kn[t][d] * rsqrtf(ssk + a.eps);
            sm.qn[t][d] = yqn;
            sm.kn[t][d] = ykn;
            if (!in_place && own_qk && a.h != nullptr) {
                a.h[(size_t) t * C + cq] = yqn;
                a.h[(size_t) t * C + ck] = ykn;
            }
        }
    }

    __syncthreads();

    if (in_place && sm.is_last && rank == 0) {
        hist[cq * 3 + 0] = hq[1];
        hist[cq * 3 + 1] = hq[2];
        hist[cq * 3 + 2] = xq[0];
        hist[ck * 3 + 0] = hk[1];
        hist[ck * 3 + 1] = hk[2];
        hist[ck * 3 + 2] = xk[0];
    }

    // 5. GDN recurrence + gated RMS norm + Q8_1 store for each token.
    const float inv_sqrt_d = rsqrtf((float) kStateDim);
    for (int t = 0; t < T; ++t) {
        const int buf = t & 1;
        const float g = __expf(sm.g[t]);
        const float be = sm.b[t];

        float knv[32];
#pragma unroll
        for (int r = 0; r < 32; r += 4) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sm.kn[t][rg * 32 + r]);
            knv[r] = k4.x;
            knv[r + 1] = k4.y;
            knv[r + 2] = k4.z;
            knv[r + 3] = k4.w;
        }

        // Four independent partial sums break the 32-deep serial FMA chain
        // (latency ~4 cycles/FMA) into four 8-deep chains the scheduler can
        // issue in parallel; the partials are combined once, in order.
        float kv_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int gr = 0; gr < 4; ++gr) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = gr * 8 + i;
                kv_acc[gr] = fmaf(s[r], knv[r], kv_acc[gr]);
            }
        }
        const float kv = ((kv_acc[0] + kv_acc[1]) + (kv_acc[2] + kv_acc[3]));
        sm.red_kv[buf][rg][col] = kv;
        __syncthreads();

        const float kv_all = sm.red_kv[buf][0][col] + sm.red_kv[buf][1][col] + sm.red_kv[buf][2][col] + sm.red_kv[buf][3][col];
        const float delta = (sm.v[t][col] - g * kv_all) * be;

        // Cache normalized q in registers (float4 LDS loads issued up front,
        // latency hidden by the load pipeline) so the state-update/output
        // loop below is register-only, with four independent output partials.
        float qnv[32];
#pragma unroll
        for (int r = 0; r < 32; r += 4) {
            const float4 q4 = *reinterpret_cast<const float4*>(&sm.qn[t][rg * 32 + r]);
            qnv[r] = q4.x;
            qnv[r + 1] = q4.y;
            qnv[r + 2] = q4.z;
            qnv[r + 3] = q4.w;
        }
        float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int gr = 0; gr < 4; ++gr) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = gr * 8 + i;
                s[r] = fmaf(g, s[r], knv[r] * delta);
                o_acc[gr] = fmaf(s[r], qnv[r], o_acc[gr]);
            }
        }
        const float o = ((o_acc[0] + o_acc[1]) + (o_acc[2] + o_acc[3]));
        sm.red_o[buf][rg][col] = o;
        __syncthreads();

        float oc = 0.0f;
        if (rg == 0) {
            oc = (sm.red_o[buf][0][col] + sm.red_o[buf][1][col] + sm.red_o[buf][2][col] + sm.red_o[buf][3][col]) * inv_sqrt_d;
            float sq = oc * oc;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            if (lane == 0) sm.wsum[buf][rank] = sq;
        }
        __syncthreads();

        if (rg == 0) {
            const float ss = sm.wsum[buf][0] + sm.wsum[buf][1] + sm.wsum[buf][2] + sm.wsum[buf][3];
            const float scale = rsqrtf(ss / (float) kStateDim + a.eps);
            const float zv = a.z[(size_t) t * value_dim + head * kStateDim + col];
            const float act = (a.gate_act == GdnGate::Silu) ? (zv / (1.0f + __expf(-zv))) : (1.0f / (1.0f + __expf(-zv)));
            const float yv = oc * scale * a.gamma[col] * act;
            q8_1_store_fm(yv, reinterpret_cast<Q81Fm*>(a.yq), (size_t) t * (value_dim / 32) + head * 4 + rank, lane);
        }
    }

    // 6. Coalesced in-place state writeback for T == 1.
    if (in_place) {
#pragma unroll
        for (int r = 0; r < 32; ++r) base[r * row_stride] = s[r];
    }
}

template <int MAXT>
void launch_nj(const DecRecArgs& a, int T, hipStream_t st) {
    const dim3 grid((unsigned) a.h_v);
    const dim3 block(512);
    switch (a.n_embd) {
        case 2048: rec_fused_hip_kernel<MAXT, 8><<<grid, block, 0, st>>>(a, T); break;
        case 2560: rec_fused_hip_kernel<MAXT, 10><<<grid, block, 0, st>>>(a, T); break;
        case 3584: rec_fused_hip_kernel<MAXT, 14><<<grid, block, 0, st>>>(a, T); break;
        case 4096: rec_fused_hip_kernel<MAXT, 16><<<grid, block, 0, st>>>(a, T); break;
        default: break;
    }
}

}  // namespace

bool dec_gdn_rec_hip_supported(const DecRecArgs& a, int n_tok) {
    if (n_tok < 1 || n_tok > 8) return false;
    if (a.n_embd != 2048 && a.n_embd != 2560 && a.n_embd != 3584 && a.n_embd != 4096) return false;
    if (a.h_k <= 0 || a.h_k > 64 || a.h_v <= 0 || (a.h_v % a.h_k) != 0) return false;
    if (a.C != (2 * a.h_k + a.h_v) * kStateDim) return false;
    if (a.nk != 0 || a.tree_parent != nullptr || a.state_out != nullptr || a.qkv_out != nullptr) return false;
    if (a.yq == nullptr) return false;
    return true;
}

void dec_gdn_rec_hip(const DecRecArgs& a, int n_tok, void* stream) {
    auto st = static_cast<hipStream_t>(stream);
    if (n_tok == 1) launch_nj<1>(a, 1, st);
    else if (n_tok <= 4) launch_nj<4>(a, n_tok, st);
    else launch_nj<8>(a, n_tok, st);
}

#endif

}  // namespace basalt::kernels
