// include/basalt/models/vram_reserve.hpp - every model's default `--vram-reserve-mib`, in one place.
//
// The reserve is the VRAM the main card leaves free. A model that leaves its late allocations (graphs, scratch, a
// window's buffers) out of its own memory plan covers them here; each entry says what its value is for. A value given
// on the command line replaces the default on every model (program/flag_rules.hpp, resolve_vram_reserve), and a floor
// a model needs (the platform's, GLM's pass footprint) raises either one. The `docs` text is the entry's wording in the
// `vram-reserve-mib` row of docs/configuration/index.md; tests/models/vram_reserve_test.cpp keeps the two equal.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models {

struct VramReserveDefault {
    const char* arch;        ///< the model's architecture name
    int mib;                 ///< the default on one card
    int split_card_mib;      ///< the default a card takes when the model runs over several cards
    const char* covers;      ///< what the reserve is for on this model
    const char* docs;        ///< the entry's text in the docs row (empty: the default is 0 and the row does not list it)
};

/// The default a start with `cards` cards takes.
constexpr int default_vram_reserve_mib(const VramReserveDefault& d, int cards) { return cards > 1 ? d.split_card_mib : d.mib; }

inline constexpr VramReserveDefault kQwen4expReserve = {
    "qwen4exp", 700, 700,
    "the graphs, the hit scratch and the head, which the expert cache auto-size leaves out of its plan",
    "700 on Flash-Next, which lowers it to 300 on a card with too few slots"};

/// Qwen4-35B-A3B's shape (kA3bShape) on a driver that fails an allocation past the end of the card.
inline constexpr VramReserveDefault kQwen4A3bReserve = {
    "qwen4exp-a3b", 544, 544,
    "the graphs, the hit scratch and the head beside an expert cache that already counts what loads after it, where a "
    "full card fails an allocation; a driver that pages device memory keeps qwen4exp's",
    "544 on Qwen4-35B-A3B (700 on Windows and WSL2, which page device memory), also lowered to 300 on a card with too few slots"};

/// The reserve an unset value shrinks to on a card the default leaves too few expert slots (qwen4exp).
inline constexpr int kQwen4expSmallCardReserveMib = 300;

inline constexpr VramReserveDefault kHy4flashReserve = {
    "hy4flash", 1536, 512,
    "the 41-layer graph capture, `dfly` and the `mmq` prefill scratch on one card; on a layer split each card runs half "
    "the layers and only the head card runs the drafter, so a card takes a third of it",
    "1536 on Hy4-flash with one card, 512 a card on a split"};

inline constexpr VramReserveDefault kGemma4Reserve = {
    "gemma4", 1024, 1024,
    "the card's spare: the graphs and scratch allocated after the plan, and the vision modules' load",
    "1 GiB on Gemma 4 and Inkling-2-Mini"};

inline constexpr VramReserveDefault kInkling2Reserve = {
    "inkling2", 1024, 1024,
    "the card's spare the spill and the sessions are sized against, beside the plan's own graphs",
    "1 GiB on Gemma 4 and Inkling-2-Mini"};

inline constexpr VramReserveDefault kMuseglimmerReserve = {
    "museglimmer", 1024, 1024,
    "the card's spare: the graphs and scratch allocated after the plan",
    "1 GiB on Gemma 4, Inkling-2-Mini and Muse Glimmer 1.5"};

inline constexpr VramReserveDefault kGlm5nextReserve = {
    "glm5next", 0, 0,
    "nothing beyond the floor: the pass's footprint and its scratch are counted by the model's own floor", ""};

inline constexpr VramReserveDefault kDeepseek41Reserve = {
    "deepseek41", 0, 0, "nothing: the model's plan counts what it allocates", ""};

inline constexpr VramReserveDefault kErnie55Reserve = {
    "ernie55", 0, 0, "nothing: the model's plan counts what it allocates", ""};

inline constexpr VramReserveDefault kMistral5Reserve = {
    "mistral5", 512, 512,
    "the room the expert tier never grows into: the kernels loaded at their first launch, the prompt products' pools and "
    "the graphs",
    "512 MiB on Mistral 5 Nano"};

inline constexpr VramReserveDefault kQwen35Reserve = {
    "qwen35", 0, 0, "nothing: the model's plan counts what it allocates", ""};

/// Every entry, in the order the docs row lists them.
inline constexpr const VramReserveDefault* kVramReserveDefaults[] = {
    &kQwen4expReserve, &kQwen4A3bReserve, &kGemma4Reserve, &kInkling2Reserve, &kMuseglimmerReserve, &kHy4flashReserve,
    &kGlm5nextReserve, &kDeepseek41Reserve, &kErnie55Reserve, &kMistral5Reserve, &kQwen35Reserve};

/// OS-aware VRAM headroom below physical card size so KV spills before the compositor/driver silently pages over PCIe.
/// Windows WDDM starts silent paging ~768 MiB below physical VRAM; Linux drivers allow tighter ~256 MiB headroom.
constexpr int os_wddm_headroom_mib(bool is_windows) { return is_windows ? 768 : 256; }

/// Dynamic default reserve for Muse-Glimmer: keeps 1024 MiB on >= 24 GiB GPUs, scales down on <= 16 GiB cards when
/// ctx >= 128K so 256K-512K fits cleanly without manual --vram-reserve-mib overrides. Explicit flags always override.
constexpr int auto_museglimmer_reserve_mib(uint64_t total_vram_bytes, int64_t context, bool is_windows) {
    constexpr uint64_t kGiB = 1ull << 30;
    (void) is_windows;
    if (total_vram_bytes == 0 || total_vram_bytes >= 20 * kGiB) return kMuseglimmerReserve.mib;
    if (context >= 524288) return total_vram_bytes <= 12 * kGiB ? 256 : 384;
    if (context >= 131072) return total_vram_bytes <= 12 * kGiB ? 384 : 512;
    return kMuseglimmerReserve.mib;
}

/// Formula-driven decision for `--kv-disk auto` and `--kv-resident auto`.
struct KvAutoPlan {
    bool use_disk = false;          ///< true when full KV does not fit in usable VRAM
    int64_t resident_cells = 0;     ///< 0 when 100% resident in VRAM, else page-aligned VRAM resident cells
    uint64_t usable_vram_bytes = 0; ///< live free VRAM minus OS headroom and model reserve
    uint64_t full_kv_bytes = 0;     ///< total KV cache bytes for all attention layers at max_context
    int max_spec_tokens = 8;        ///< recommended spec cap (8 normally; reduced only if resident < 20480)
};

/// Compute whether KV fits 100% in VRAM or should automatically spill to `--kv-disk` with clamped `--kv-resident`.
/// Works cleanly across 8 GB (4096-8192 cells), 12 GB (8192-16384 cells), 16 GB (>= 20480 cells), and 24 GB+ GPUs.
inline KvAutoPlan compute_auto_kv_plan(uint64_t total_vram_bytes, uint64_t free_vram_bytes, uint64_t fixed_vram_bytes,
                                       uint64_t kv_bytes_per_cell, int64_t max_context, int64_t page_size,
                                       int reserve_mib, bool is_windows, bool force_disk = false) {
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kGiB = 1ull << 30;
    KvAutoPlan out;
    const uint64_t os_head = (uint64_t) os_wddm_headroom_mib(is_windows) * kMiB;
    const uint64_t keep = fixed_vram_bytes + os_head + (uint64_t) std::max(reserve_mib, 0) * kMiB;
    out.usable_vram_bytes = free_vram_bytes > keep ? free_vram_bytes - keep : 0;
    out.full_kv_bytes = (max_context > 0 && kv_bytes_per_cell > 0) ? (uint64_t) max_context * kv_bytes_per_cell : 0;
    if (!force_disk && out.full_kv_bytes <= out.usable_vram_bytes) {
        out.use_disk = false;
        out.resident_cells = 0;
        return out;
    }
    out.use_disk = true;
    const int64_t pg = std::max<int64_t>(page_size, 1);
    const int64_t raw_cells = kv_bytes_per_cell > 0 ? (int64_t) (out.usable_vram_bytes / kv_bytes_per_cell) : 0;
    int64_t min_cells = 20480;
    int64_t max_cells = max_context > pg ? ((max_context - pg) / pg) * pg : pg;
    if (total_vram_bytes > 0 && total_vram_bytes <= 9 * kGiB) {
        min_cells = 4096;
        max_cells = std::min<int64_t>(max_cells, 8192);
    } else if (total_vram_bytes > 0 && total_vram_bytes <= 13 * kGiB) {
        min_cells = 8192;
        max_cells = std::min<int64_t>(max_cells, 16384);
    }
    const int64_t snapped = (raw_cells / pg) * pg;
    out.resident_cells = std::clamp(snapped, std::min(min_cells, max_cells), max_cells);
    if (out.resident_cells < 20480) out.max_spec_tokens = 4;
    return out;
}

}  // namespace basalt::models
