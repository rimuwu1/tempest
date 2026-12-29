// tests/models/vram_auto_plan_test.cpp - unit test simulating 8 / 12 / 16 / 24 GB VRAM tiers for dynamic reserve,
// OS-aware WDDM headroom, and --kv-disk auto / --kv-resident auto sizing (no GPU required).
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"

#include <cstdint>
#include <cstdio>

using namespace basalt::models;
using namespace basalt::program;

int main() {
    constexpr uint64_t kGiB = 1ull << 30;
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr int64_t kPage = 4;

    int failures = 0;
    auto check = [&](bool ok, const char* name) {
        std::printf("%-64s %s\n", name, ok ? "ok" : "FAIL");
        failures += !ok;
    };

    // 1. OS-aware WDDM headroom
    check(os_wddm_headroom_mib(true) == 768, "Windows WDDM headroom is 768 MiB");
    check(os_wddm_headroom_mib(false) == 256, "Linux headroom is 256 MiB");

    // 2. Muse-Glimmer dynamic reserve auto-scaling + explicit override
    check(auto_museglimmer_reserve_mib(24 * kGiB, 524288, true) == 1024, "24 GiB Glimmer 512K keeps 1024 MiB");
    check(auto_museglimmer_reserve_mib(16 * kGiB, 65536, true) == 1024, "16 GiB Glimmer 64K keeps 1024 MiB");
    check(auto_museglimmer_reserve_mib(16 * kGiB, 262144, true) == 512, "16 GiB Glimmer 256K scales to 512 MiB");
    check(auto_museglimmer_reserve_mib(16 * kGiB, 524288, true) == 384, "16 GiB Glimmer 512K scales to 384 MiB");
    check(auto_museglimmer_reserve_mib(12 * kGiB, 262144, true) == 384, "12 GiB Glimmer 256K scales to 384 MiB");
    check(auto_museglimmer_reserve_mib(12 * kGiB, 524288, true) == 256, "12 GiB Glimmer 512K scales to 256 MiB");
    check(resolve_vram_reserve(true, 900, auto_museglimmer_reserve_mib(16 * kGiB, 524288, true), 0).mib == 900,
          "explicit --vram-reserve-mib 900 overrides auto default");

    // 3. Qwen4-35B-A3B KV auto-sizing across 8 / 12 / 16 / 24 GB VRAM tiers
    // 12 QSA layers * 1056 B/cell (int8) = 12672 B/cell; at 512K = 6.19 GiB full KV.
    constexpr uint64_t kQ4Int8CellBytes = 12ull * 1056ull;
    constexpr uint64_t kFixedQwen = 3ull * kGiB;
    constexpr int64_t kCtx512 = 524288;
    constexpr int64_t kCtx256 = 262144;

    // 8 GB (RX 7600 / 9060 XT): Windows, int8 @ 512K -> auto disk, clamped [4096, 8192]
    const KvAutoPlan p8 = compute_auto_kv_plan(8 * kGiB, 8 * kGiB, kFixedQwen, kQ4Int8CellBytes, kCtx512, kPage, 700, true);
    check(p8.use_disk && p8.resident_cells >= 4096 && p8.resident_cells <= 8192 && (p8.resident_cells % kPage) == 0,
          "8 GiB Win int8 512K -> auto disk, resident in [4096, 8192]");
    std::printf("   8G plan: disk=%d resident=%lld usable=%.2f GiB full_kv=%.2f GiB spec_cap=%d\n",
                (int) p8.use_disk, (long long) p8.resident_cells,
                (double) p8.usable_vram_bytes / (double) kGiB, (double) p8.full_kv_bytes / (double) kGiB, p8.max_spec_tokens);

    // 12 GB (RX 7700 XT / 9070 GRE): Windows, int8 @ 512K with 6 GiB remaining after dense/experts -> auto disk, [8192, 16384]
    const KvAutoPlan p12 = compute_auto_kv_plan(12 * kGiB, 6 * kGiB, kFixedQwen, kQ4Int8CellBytes, kCtx512, kPage, 700, true);
    check(p12.use_disk && p12.resident_cells >= 8192 && p12.resident_cells <= 16384 && (p12.resident_cells % kPage) == 0,
          "12 GiB Win (6G free) int8 512K -> auto disk, [8192, 16384]");
    std::printf("  12G plan: disk=%d resident=%lld usable=%.2f GiB full_kv=%.2f GiB spec_cap=%d\n",
                (int) p12.use_disk, (long long) p12.resident_cells,
                (double) p12.usable_vram_bytes / (double) kGiB, (double) p12.full_kv_bytes / (double) kGiB, p12.max_spec_tokens);

    // 12 GB (RX 7700 XT / 9070 GRE): empty card (12 GiB free) fits 6.19 GiB KV -> stays 100% VRAM
    const KvAutoPlan p12_fit = compute_auto_kv_plan(12 * kGiB, 12 * kGiB, kFixedQwen, kQ4Int8CellBytes, kCtx512, kPage, 700, true);
    check(!p12_fit.use_disk && p12_fit.resident_cells == 0, "12 GiB Win (12G free) int8 512K -> 100% VRAM");

    // 16 GB (RX 9070 XT): Windows, tight free VRAM (6 GiB left after experts) int8 @ 512K -> auto disk, >= 20480
    const KvAutoPlan p16 = compute_auto_kv_plan(16 * kGiB, 6 * kGiB, kFixedQwen, kQ4Int8CellBytes, kCtx512, kPage, 700, true);
    check(p16.use_disk && p16.resident_cells >= 20480 && (p16.resident_cells % kPage) == 0,
          "16 GiB Win (6G free) int8 512K -> auto disk, resident >= 20480");
    std::printf("  16G plan: disk=%d resident=%lld usable=%.2f GiB full_kv=%.2f GiB spec_cap=%d\n",
                (int) p16.use_disk, (long long) p16.resident_cells,
                (double) p16.usable_vram_bytes / (double) kGiB, (double) p16.full_kv_bytes / (double) kGiB, p16.max_spec_tokens);

    // 24 GB (RX 7900 XTX / dual GPU): Linux, int8 @ 256K (3.1 GiB KV) -> 100% VRAM (no disk!)
    const KvAutoPlan p24 = compute_auto_kv_plan(24 * kGiB, 24 * kGiB, kFixedQwen, kQ4Int8CellBytes, kCtx256, kPage, 700, false);
    check(!p24.use_disk && p24.resident_cells == 0, "24 GiB Linux int8 256K -> 100% VRAM (no disk)");
    std::printf("  24G plan: disk=%d resident=%lld usable=%.2f GiB full_kv=%.2f GiB\n",
                (int) p24.use_disk, (long long) p24.resident_cells,
                (double) p24.usable_vram_bytes / (double) kGiB, (double) p24.full_kv_bytes / (double) kGiB);

    // Headroom edge check: Windows reserves 512 MiB more headroom than Linux
    const KvAutoPlan e_win = compute_auto_kv_plan(16 * kGiB, 10 * kGiB, 5 * kGiB, kQ4Int8CellBytes, kCtx256, kPage, 700, true);
    const KvAutoPlan e_lin = compute_auto_kv_plan(16 * kGiB, 10 * kGiB, 5 * kGiB, kQ4Int8CellBytes, kCtx256, kPage, 700, false);
    check(e_lin.usable_vram_bytes - e_win.usable_vram_bytes == 512 * kMiB,
          "Windows usable VRAM is exactly 512 MiB tighter than Linux");

    // Force disk with 24 GiB still picks valid resident cells
    const KvAutoPlan f24 = compute_auto_kv_plan(24 * kGiB, 24 * kGiB, kFixedQwen, kQ4Int8CellBytes, kCtx512, kPage, 700, false, true);
    check(f24.use_disk && f24.resident_cells >= 20480 && f24.resident_cells < kCtx512,
          "24 GiB force_disk picks valid resident cells");

    return failures != 0 ? 1 : 0;
}
