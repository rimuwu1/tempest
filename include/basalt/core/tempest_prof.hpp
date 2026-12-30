// include/basalt/core/tempest_prof.hpp - opt-in GPU stage profiler (TEMPEST_PROF=1).
//
// Header-only and zero-overhead when TEMPEST_PROF is unset (no events created, no heap
// allocations, no stream syncs; guarded by a cached bool). Works on both HIP (RDNA3/4) and CUDA.
#pragma once

#include "basalt/gpu/runtime.hpp"
#include "basalt/log.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace basalt::core::tempest_prof {

inline bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("TEMPEST_PROF");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline int decode_report_every() {
    static const int n = [] {
        const char* v = std::getenv("TEMPEST_PROF_EVERY");
        const int parsed = v ? std::atoi(v) : 64;
        return parsed > 0 ? parsed : 64;
    }();
    return n;
}

enum class PrefillStage : int {
    HcReadDownMix = 0,
    Gdn = 1,
    Qsa = 2,
    MoePrep = 3,
    MoePcieWait = 4,
    MoeFp4Compute = 5,
    SharedExpertHcWrite = 6,
    Count = 7,
};

inline const char* prefill_stage_name(PrefillStage s) {
    switch (s) {
        case PrefillStage::HcReadDownMix:       return "hc_read/down/mix";
        case PrefillStage::Gdn:                 return "gdn";
        case PrefillStage::Qsa:                 return "qsa";
        case PrefillStage::MoePrep:             return "moe_prep";
        case PrefillStage::MoePcieWait:       return "moe_pcie_wait";
        case PrefillStage::MoeFp4Compute:     return "moe_fp4_compute";
        case PrefillStage::SharedExpertHcWrite: return "shared_expert/hc_write";
        default:                                return "?";
    }
}

/// Reusable event-pair pool for prefill stage timing. Allocated ONLY when TEMPEST_PROF=1.
/// Records pairs on the compute stream with zero mid-chunk syncs and drains once in finish().
class PrefillProf {
public:
    PrefillProf() = default;
    ~PrefillProf() {
        for (auto& p : pairs_) {
            if (p.start) (void) cudaEventDestroy(p.start);
            if (p.end) (void) cudaEventDestroy(p.end);
        }
    }
    PrefillProf(const PrefillProf&) = delete;
    PrefillProf& operator=(const PrefillProf&) = delete;

    void reset() {
        used_ = 0;
        t0_ = std::chrono::steady_clock::now();
    }

    int begin(PrefillStage stage, cudaStream_t stream) {
        if (used_ == pairs_.size()) {
            Pair p{};
            p.stage = stage;
            if (cudaEventCreate(&p.start) != cudaSuccess) { (void) cudaGetLastError(); return -1; }
            if (cudaEventCreate(&p.end) != cudaSuccess) {
                (void) cudaEventDestroy(p.start);
                (void) cudaGetLastError();
                return -1;
            }
            pairs_.push_back(p);
        }
        const int idx = (int) used_++;
        Pair& p = pairs_[(size_t) idx];
        p.stage = stage;
        p.closed = false;
        if (cudaEventRecord(p.start, stream) != cudaSuccess) {
            (void) cudaGetLastError();
            return -1;
        }
        return idx;
    }

    void end(int idx, cudaStream_t stream) {
        if (idx < 0 || (size_t) idx >= used_) return;
        Pair& p = pairs_[(size_t) idx];
        if (cudaEventRecord(p.end, stream) == cudaSuccess) {
            p.closed = true;
        } else {
            (void) cudaGetLastError();
        }
    }

    /// Call AFTER cudaStreamSynchronize(m.cs). Computes elapsed times and emits the breakdown table.
    void flush_and_report(int64_t tokens, int64_t layers) {
        const double wall_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - t0_).count();
        constexpr int N = (int) PrefillStage::Count;
        std::array<double, N> sum_ms{};
        std::array<int64_t, N> calls{};
        double gpu_total = 0.0;
        for (size_t i = 0; i < used_; ++i) {
            const Pair& p = pairs_[i];
            if (!p.closed) continue;
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, p.start, p.end) == cudaSuccess) {
                const int s = (int) p.stage;
                if (s >= 0 && s < N && ms >= 0.0f) {
                    sum_ms[(size_t) s] += (double) ms;
                    ++calls[(size_t) s];
                    gpu_total += (double) ms;
                }
            } else {
                (void) cudaGetLastError();
            }
        }
        const double denom = gpu_total > 0.0 ? gpu_total : 1.0;
        const double lden = layers > 0 ? (double) layers : 1.0;
        const double tps = wall_ms > 0.0 ? (double) tokens / (wall_ms * 1e-3) : 0.0;
        basalt::log::raw("TEMPEST_PROF prefill: tokens=%lld layers=%lld wall=%.2f ms (%.1f t/s) gpu_sum=%.2f ms unprof_gap=%.2f ms\n",
                         (long long) tokens, (long long) layers, wall_ms, tps, gpu_total, wall_ms - gpu_total);
        basalt::log::raw("  %-24s %10s %8s %10s %8s\n", "stage", "ms", "% gpu", "ms/layer", "calls");
        for (int s = 0; s < N; ++s) {
            basalt::log::raw("  %-24s %10.3f %7.2f%% %10.4f %8lld\n",
                             prefill_stage_name((PrefillStage) s),
                             sum_ms[(size_t) s],
                             sum_ms[(size_t) s] * 100.0 / denom,
                             sum_ms[(size_t) s] / lden,
                             (long long) calls[(size_t) s]);
        }
        used_ = 0;
    }

private:
    struct Pair {
        PrefillStage stage = PrefillStage::HcReadDownMix;
        cudaEvent_t start = nullptr;
        cudaEvent_t end = nullptr;
        bool closed = false;
    };
    std::vector<Pair> pairs_;
    size_t used_ = 0;
    std::chrono::steady_clock::time_point t0_{};
};

class ScopedPrefill {
public:
    ScopedPrefill(PrefillProf* p, PrefillStage s, cudaStream_t stream)
        : p_(p), stream_(stream), idx_(p ? p->begin(s, stream) : -1) {}
    ~ScopedPrefill() {
        if (p_ && idx_ >= 0) p_->end(idx_, stream_);
    }
    ScopedPrefill(const ScopedPrefill&) = delete;
    ScopedPrefill& operator=(const ScopedPrefill&) = delete;

private:
    PrefillProf* p_;
    cudaStream_t stream_;
    int idx_;
};

/// Accumulator for TEMPEST_PROF=1 decode breakdowns (single-engine, thread-safe).
struct DecodeAgg {
    double hc_ns = 0.0;
    double gdn_ns = 0.0;
    double qsa_ns = 0.0;
    double dec_moe_ns = 0.0;
    double lm_head_ns = 0.0;
    double gpu_gap_ns = 0.0;      // inter-layer (gap) + graph start->layer0
    double launch_ms = 0.0;
    double wall_ms = 0.0;
    double active_bytes_per_tok = 0.0;
    int64_t windows = 0;
    int64_t tokens = 0;
    int64_t last_win_tokens = 1;
    double last_launch_ms_snap = 0.0;
    std::chrono::steady_clock::time_point last_t{};
    bool has_last_t = false;

    static constexpr double kTheoreticalGbps = 640.0;   // RX 9070 XT GDDR6 peak (GB/s)

    void reset_counters() {
        hc_ns = gdn_ns = qsa_ns = dec_moe_ns = lm_head_ns = gpu_gap_ns = 0.0;
        launch_ms = wall_ms = 0.0;
        windows = tokens = 0;
        has_last_t = false;
    }

    void flush_and_report(const char* tag) {
        if (windows <= 0 || tokens <= 0) return;
        const double tok = (double) tokens;
        const double hc = hc_ns / 1e6 / tok;
        const double gdn = gdn_ns / 1e6 / tok;
        const double qsa = qsa_ns / 1e6 / tok;
        const double moe = dec_moe_ns / 1e6 / tok;
        const double head = lm_head_ns / 1e6 / tok;
        const double gpu_gap = gpu_gap_ns / 1e6 / tok;
        const double gpu_total = hc + gdn + qsa + moe + head + gpu_gap;
        const double avg_wall = wall_ms > 0.0 ? wall_ms / tok : gpu_total;
        const double host_gap = avg_wall > gpu_total ? (avg_wall - gpu_total) : 0.0;
        const double total_gap = gpu_gap + host_gap;
        const double denom = avg_wall > 0.0 ? avg_wall : (gpu_total > 0.0 ? gpu_total : 1.0);
        const double tps_wall = avg_wall > 0.0 ? 1000.0 / avg_wall : 0.0;
        const double tps_gpu = gpu_total > 0.0 ? 1000.0 / gpu_total : 0.0;
        const double ab_gb = active_bytes_per_tok / 1e9;
        const double gbps_gpu = gpu_total > 0.0 ? ab_gb / (gpu_total * 1e-3) : 0.0;
        const double gbps_wall = avg_wall > 0.0 ? ab_gb / (avg_wall * 1e-3) : 0.0;
        basalt::log::raw(
            "TEMPEST_PROF decode (%s): windows=%lld tokens=%lld active=%.3f GB/tok | wall=%.3f ms/tok (%.1f t/s, %.1f GB/s = %.1f%% of 640) | gpu=%.3f ms/tok (%.1f t/s, %.1f GB/s = %.1f%% of 640) | graph_launch=%.3f ms/win\n",
            tag, (long long) windows, (long long) tokens, ab_gb,
            avg_wall, tps_wall, gbps_wall, gbps_wall * 100.0 / kTheoreticalGbps,
            gpu_total, tps_gpu, gbps_gpu, gbps_gpu * 100.0 / kTheoreticalGbps,
            launch_ms / (double) windows);
        const char* names[6] = {"hc", "gdn", "qsa", "dec_moe", "lm_head", "host_wddm_gap"};
        const double vals[6] = {hc, gdn, qsa, moe, head, total_gap};
        basalt::log::raw("  %-18s %10s %8s\n", "stage", "ms/tok", "% wall");
        for (int i = 0; i < 6; ++i) {
            basalt::log::raw("  %-18s %10.4f %7.2f%%\n", names[i], vals[i], vals[i] * 100.0 / denom);
        }
        reset_counters();
    }
};

inline DecodeAgg& decode_agg() {
    static DecodeAgg agg;
    return agg;
}

inline std::mutex& decode_mutex() {
    static std::mutex mu;
    return mu;
}

inline void decode_note_window_tokens(int T) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lock(decode_mutex());
    decode_agg().last_win_tokens = T > 0 ? T : 1;
}

}  // namespace basalt::core::tempest_prof
