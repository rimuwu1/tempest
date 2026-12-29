// include/basalt/models/qwen4exp/kernels/kv_disk.hpp - disk-backed extension of qwen4exp KV streaming.
//
// Keeps KvStreamMap + CLOCK residency unchanged on GPU, holds a small circular host ring for in-flight / recent KV
// blocks (plus compact per-block FP16 scales in RAM for Int8 and Q4_0), and stores committed KV blocks in one shared
// DirectFile backing store on disk:
//   - Int8 : 2048 B K + 2048 B V = 4096 B/block (1 block per 4 KiB page), FP16 scales in RAM.
//   - K8v5 : 2176 B K (Q8_0) + 1536 B V (Q5_1) = 3712 B/block, padded to 4096 B/page (inline scales, no RAM table).
//   - Q4_0 : 1024 B K nibbles + 1024 B V nibbles = 2048 B/block (2 blocks per 4 KiB page), FP16 scales in RAM.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "basalt/kernels/kv_k8v5.cuh"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/platform/direct_file.hpp"

namespace basalt::kernels {

/// On-disk KV block layout format.
enum class KvDiskFormat : uint8_t { Int8 = 0, K8v5 = 1, Q4_0 = 2 };

/// One DirectFile physical page (Windows FILE_FLAG_NO_BUFFERING / POSIX O_DIRECT alignment unit).
inline constexpr int64_t kKvDiskPageBytes = 4096;
/// Default per-layer circular host ring capacity in blocks (512 blocks = 2048 tokens).
inline constexpr int64_t kKvDiskDefaultRingBlocks = 512;
/// Maximum distinct blocks a single verify window (kVerifySegMaxT = 8 queries x 514 blocks) can select.
inline constexpr int64_t kKvDiskMaxWindowBlocks = 4112;
/// Bounded wait timeout (30 s) for host disk read completion before aborting via wait_abort.
inline constexpr uint64_t kKvDiskWaitTimeoutNs = 30000000000ull;
/// Contiguous aligned DirectFile write batch (1 MiB in 4 KiB pages) and bounded async read queue depth.
inline constexpr int64_t kKvDiskFlushBatchBlocks = 256;
inline constexpr uint32_t kKvDiskMaxReadInFlight = 64;

/// Computed byte layout for one KV block under a given KvDiskFormat.
struct KvDiskLayout {
    KvDiskFormat format = KvDiskFormat::Int8;
    int k_code_bytes = 0;      ///< bytes of K codes stored on disk per block (16-byte aligned)
    int v_code_bytes = 0;      ///< bytes of V codes stored on disk per block (16-byte aligned)
    int half_scale_elems = 0;  ///< FP16 scale elements per half (K or V) stored in RAM (0 for K8v5)
    int half_scale_bytes = 0;  ///< half_scale_elems * sizeof(uint16_t)
    int disk_slot_bytes = 0;   ///< slot stride on disk and in stage_codes (4096 for Int8/K8v5, 2048 for Q4_0)
    int blocks_per_page = 1;   ///< blocks packed per 4 KiB DirectFile page (1 for Int8/K8v5, 2 for Q4_0)
    int ring_k_bytes = 0;      ///< bytes per block in host/device K ring/slot pool (1152 for Q4_0 native block_q4_0)
    int ring_v_bytes = 0;      ///< bytes per block in host/device V ring/slot pool
};

inline KvDiskLayout kv_disk_layout(const QsaShapes& s, KvDiskFormat fmt) {
    KvDiskLayout l{};
    l.format = fmt;
    const int rows = (int) s.n_head_kv * (int) s.page_size;
    if (fmt == KvDiskFormat::K8v5) {
        l.k_code_bytes = rows * (int) kv8_key_bytes((uint64_t) s.head_dim);
        l.v_code_bytes = rows * (int) kv8_value_bytes((uint64_t) s.head_dim);
        l.half_scale_elems = 0;
        l.half_scale_bytes = 0;
        l.disk_slot_bytes = (int) kKvDiskPageBytes;
        l.blocks_per_page = 1;
        l.ring_k_bytes = l.k_code_bytes;
        l.ring_v_bytes = l.v_code_bytes;
    } else if (fmt == KvDiskFormat::Q4_0) {
        const int q4_blocks = rows * ((int) s.head_dim / QK4_0);
        l.k_code_bytes = q4_blocks * (QK4_0 / 2);
        l.v_code_bytes = q4_blocks * (QK4_0 / 2);
        l.half_scale_elems = q4_blocks;
        l.half_scale_bytes = q4_blocks * (int) sizeof(uint16_t);
        l.disk_slot_bytes = (int) (kKvDiskPageBytes / 2);
        l.blocks_per_page = 2;
        l.ring_k_bytes = q4_blocks * (int) sizeof(block_q4_0);
        l.ring_v_bytes = q4_blocks * (int) sizeof(block_q4_0);
    } else {
        l.k_code_bytes = rows * (int) s.head_dim;
        l.v_code_bytes = rows * (int) s.head_dim;
        l.half_scale_elems = rows * ((int) s.head_dim / KV_Q8_GROUP);
        l.half_scale_bytes = l.half_scale_elems * (int) sizeof(uint16_t);
        l.disk_slot_bytes = (int) kKvDiskPageBytes;
        l.blocks_per_page = 1;
        l.ring_k_bytes = l.k_code_bytes;
        l.ring_v_bytes = l.v_code_bytes;
    }
    return l;
}

/// Pinned mapped host doorbell shared between the GPU disk-resolve kernels and the CPU I/O worker.
/// Padded so req_seq and done_seq sit on separate 64-byte cache lines.
struct KvDiskDoorbell {
    uint64_t gpu_seq;
    uint64_t active_seq;
    volatile uint32_t layer;
    volatile uint32_t miss_count;
    volatile uint32_t ring_count;
    volatile uint32_t failed;
    uint64_t pad0_[4];
    volatile uint64_t req_seq;
    uint64_t pad1_[7];
    volatile uint64_t done_seq;
    uint64_t pad2_[7];
};

/// What one KvDiskBacking::init takes, in one place so the memory plan and the allocation cannot drift apart.
/// `pinned` is what cudaHostAlloc maps (doorbell, miss arrays, staging codes/scales, flushed counts); `pageable`
/// is ordinary RAM (the per-layer scale tables and the aligned I/O and flush buffers); `vram` is the two ring
/// index buffers.  The per-layer host rings belong to the layer state, not to the backing store.
struct KvDiskBytes {
    uint64_t pinned = 0;
    uint64_t pageable = 0;
    uint64_t vram = 0;
};
inline KvDiskBytes kv_disk_bytes(const QsaShapes& s, int n_layers, int64_t max_blocks, int64_t staging_blocks,
                                 KvDiskFormat format = KvDiskFormat::Int8) {
    const KvDiskLayout l = kv_disk_layout(s, format);
    KvDiskBytes b;
    b.pinned = sizeof(KvDiskDoorbell) + (uint64_t) staging_blocks * 2 * sizeof(int32_t) +
               (uint64_t) staging_blocks * (uint64_t) l.disk_slot_bytes +
               (uint64_t) staging_blocks * 2 * (uint64_t) l.half_scale_bytes + (uint64_t) n_layers * sizeof(int64_t);
    b.pageable = (uint64_t) n_layers * (uint64_t) max_blocks * 2 * (uint64_t) l.half_scale_bytes +   // per-layer scale tables
                 (uint64_t) staging_blocks * (uint64_t) kKvDiskPageBytes +                            // h_io_buf_
                 (uint64_t) kKvDiskFlushBatchBlocks * (uint64_t) kKvDiskPageBytes;                    // h_flush_buf_
    b.vram = (uint64_t) staging_blocks * 2 * sizeof(int32_t);                                         // ring index buffers
    return b;
}

/// Plain device-side descriptor passed by value to kv_stream disk kernels.
struct KvDiskDev {
    KvDiskDoorbell* doorbell = nullptr;
    int32_t* miss_blocks = nullptr;    ///< mapped host [staging_blocks]
    int32_t* miss_slots = nullptr;     ///< mapped host [staging_blocks]
    int32_t* ring_blocks = nullptr;    ///< device [staging_blocks]
    int32_t* ring_slots = nullptr;     ///< device [staging_blocks]
    uint8_t* stage_codes = nullptr;    ///< mapped host [staging_blocks * disk_slot_bytes]
    uint16_t* stage_scales = nullptr;  ///< mapped host [staging_blocks * 2 * half_scale_elems] (null for K8v5)
    int64_t max_blocks = 0;
    int64_t staging_blocks = 0;
    const volatile int64_t* flushed_blocks = nullptr;   ///< mapped [1] device pointer for this layer
    KvDiskFormat format = KvDiskFormat::Int8;
    int k_code_bytes = 0;
    int v_code_bytes = 0;
    int half_scale_bytes = 0;
    int disk_slot_bytes = (int) kKvDiskPageBytes;
    int ring_k_bytes = 0;
    int ring_v_bytes = 0;
};

struct KvDiskCounters {
    uint64_t disk_reads = 0;
    uint64_t disk_iops = 0;
    uint64_t disk_writes = 0;
    uint64_t bytes_read = 0;
    uint64_t bytes_written = 0;
    uint64_t read_batches = 0;
    uint64_t write_batches = 0;
    uint64_t ring_copies = 0;
};

/// Shared disk backing store + single async I/O worker for all layers of a single active conversation.
class KvDiskBacking {
public:
    KvDiskBacking() = default;
    ~KvDiskBacking();

    KvDiskBacking(const KvDiskBacking&) = delete;
    KvDiskBacking& operator=(const KvDiskBacking&) = delete;

    /// Initializes the backing file in `dir`, shared staging buffers, and the host I/O worker.
    bool init(const std::string& dir, int n_layers, int64_t max_blocks, const QsaShapes& s, std::string& err,
              int64_t ring_blocks = kKvDiskDefaultRingBlocks, int64_t staging_blocks = kKvDiskMaxWindowBlocks,
              KvDiskFormat format = KvDiskFormat::Int8);

    /// Stops the worker, releases CUDA/host buffers, and closes the backing file (DirectFile cleans it up on close).
    void release();

    /// Registers one layer's host circular ring pointers (CPU-accessible host addresses) and allocates scale tables.
    /// For K8v5 and Q4_0, `ring_ks` and `ring_vs` are null (scales are inline in the ring's quantized blocks).
    bool register_layer(int layer, void* ring_k, void* ring_v, uint16_t* ring_ks, uint16_t* ring_vs,
                        std::string& err);

    /// Convenience helper for K8v5 layers (no separate ring scale arrays).
    bool register_layer_k8v5(int layer, uint8_t* ring_k, uint8_t* ring_v, std::string& err) {
        return register_layer(layer, ring_k, ring_v, nullptr, nullptr, err);
    }

    /// Convenience helper for Q4_0 layers (native block_q4_0 ring arrays, scales split into RAM on flush).
    bool register_layer_q4(int layer, uint8_t* ring_k, uint8_t* ring_v, std::string& err) {
        return register_layer(layer, ring_k, ring_v, nullptr, nullptr, err);
    }

    /// Flushes committed blocks `[flushed_blocks, upto_blocks)` from layer's host circular ring to disk.
    /// For Q4_0, flushes only full even block pairs (keeping any odd tail block in the host ring).
    bool flush_committed(int layer, int64_t upto_blocks, std::string& err);

    /// Flushes committed blocks `[flushed_blocks, upto_blocks)` for all registered layers when at least `min_batch`
    /// new blocks are pending.
    bool flush_all_layers(int64_t upto_blocks, std::string& err, int64_t min_batch = 1);

    /// Packs `[b0, b0 + count)` from GPU staging `stage[0..count)` and writes them synchronously to disk for `layer`.
    bool flush_from_stage(int layer, const QsaAttnPools& stage, int64_t b0, int64_t count, void* stream,
                          std::string& err);

    /// Loads committed blocks `[0, n_blocks)` from disk/ring into GPU staging `stage[0..n_blocks)` for prefill.
    bool stage_to_device(int layer, const QsaAttnPools& stage, int64_t n_blocks, void* stream, std::string& err);

    /// Copies one partial tail block `block_id` from GPU staging `stage` into layer's host circular ring.
    bool copy_tail_block_to_ring(int layer, const QsaAttnPools& stage, int64_t block_id, void* stream,
                                 std::string& err);

    /// Ensures decode at token `pos` has un-flushed state in the ring; rewinds `flushed_blocks` if `pos` steps back.
    bool prepare_decode_pos(int64_t pos, int64_t page_size, bool& rewound, std::string& err);

    /// Resets conversation state (flushed counts, latched errors, doorbell fail flag) without reallocating buffers.
    void reset_state();

    /// Rewinds flushed block count on `layer` to `min(flushed_blocks, new_blocks)` (page-aligned down for Q4_0).
    void rewind_blocks(int layer, int64_t new_blocks);

    /// Returns device descriptor for `layer` (includes current `flushed_blocks`).
    KvDiskDev dev_for_layer(int layer) const;

    KvDiskFormat format() const { return format_; }
    int blocks_per_page() const { return blocks_per_page_; }
    int64_t ring_blocks() const { return ring_blocks_; }
    int64_t staging_blocks() const { return staging_blocks_; }
    int64_t max_blocks() const { return max_blocks_; }
    int64_t max_pages() const { return max_pages_; }
    int64_t flushed_blocks(int layer) const;
    bool bypasses_cache() const { return file_.bypasses_cache(); }
    const std::string& file_path() const { return file_path_; }

    bool has_error() const;
    std::string last_error() const;
    KvDiskCounters counters() const;
    void reset_counters();
    /// Total host RAM currently held by this backing store plus registered layer rings.
    uint64_t host_bytes() const;
    /// Actually allocated bytes (tracked as allocations succeed in `init` and `register_layer`).
    KvDiskBytes actual_bytes() const;
    /// Test helper: truncates the open backing file handle (works with delete-on-close / unlinked files).
    bool truncate_backing_for_test(uint64_t bytes, std::string& err);

    /// Internal: called by `kv_stream_resolve_disk` on ring-only copies if tracked, or test accounting.
    void note_ring_copies(uint64_t n);

private:
    struct LayerState {
        uint8_t* ring_k = nullptr;
        uint8_t* ring_v = nullptr;
        uint16_t* ring_ks = nullptr;
        uint16_t* ring_vs = nullptr;
        std::vector<uint16_t> h_k_scale;
        std::vector<uint16_t> h_v_scale;
        int64_t flushed_blocks = 0;
        bool registered = false;
    };

    void publish_flushed(int layer, int64_t blocks);
    uint64_t page_offset(int layer, int64_t page_id) const;
    void worker_loop();
    void handle_read_batch(uint32_t layer, uint32_t count);
    void latch_error(const std::string& msg);
    void store_block_to_ring(const LayerState& L, int64_t blk, const uint8_t* codes, const uint16_t* k_scale,
                             const uint16_t* v_scale) const;

    basalt::platform::DirectFile file_;
    std::string file_path_;
    KvDiskFormat format_ = KvDiskFormat::Int8;
    int n_layers_ = 0;
    int64_t max_blocks_ = 0;
    int64_t max_pages_ = 0;
    int64_t ring_blocks_ = 0;
    int64_t staging_blocks_ = 0;
    QsaShapes shapes_{};
    int k_code_bytes_ = 0;
    int v_code_bytes_ = 0;
    int half_scale_bytes_ = 0;
    int half_scale_elems_ = 0;
    int disk_slot_bytes_ = (int) kKvDiskPageBytes;
    int blocks_per_page_ = 1;
    int ring_k_bytes_ = 0;
    int ring_v_bytes_ = 0;

    // Pinned mapped host allocations (CPU writes/reads via host ptr, GPU via dev ptr).
    KvDiskDoorbell* h_doorbell_ = nullptr;
    KvDiskDoorbell* d_doorbell_ = nullptr;
    int32_t* h_miss_blocks_ = nullptr;
    int32_t* d_miss_blocks_ = nullptr;
    int32_t* h_miss_slots_ = nullptr;
    int32_t* d_miss_slots_ = nullptr;
    uint8_t* h_stage_codes_ = nullptr;
    uint8_t* d_stage_codes_ = nullptr;
    uint16_t* h_stage_scales_ = nullptr;
    uint16_t* d_stage_scales_ = nullptr;
    int64_t* h_flushed_blocks_ = nullptr;
    int64_t* d_flushed_blocks_ = nullptr;

    // Device-only scratch for in-ring copy indices.
    int32_t* d_ring_blocks_ = nullptr;
    int32_t* d_ring_slots_ = nullptr;

    // 4KB-aligned host buffers for DirectFile I/O (safe under O_DIRECT / FILE_FLAG_NO_BUFFERING).
    uint8_t* h_io_buf_ = nullptr;
    uint8_t* h_flush_buf_ = nullptr;

    std::vector<LayerState> layers_;

    std::atomic<bool> initialized_{false};
    std::atomic<bool> stop_requested_{false};
    std::thread worker_;

    std::atomic<bool> error_latched_{false};
    mutable std::mutex err_mu_;
    std::string last_error_;

    mutable std::mutex cnt_mu_;
    KvDiskCounters counters_{};

    KvDiskBytes actual_bytes_{};
    uint64_t registered_ring_bytes_ = 0;
};

/// Resolves KV block selections with CLOCK residency in VRAM; serves un-flushed recent blocks from the host circular
/// ring and previously committed blocks from the disk backing store via DirectFile.
/// When `stride > 1`, cold misses are only fetched every `stride`-th resolve epoch; intervening epochs stamp CLOCK
/// hits and leave misses masked (`page_table[b] == -1`).
void kv_stream_resolve_disk(KvStreamMap m, const QsaAttnPools& slots, const KvHostPools& host, const KvDiskDev& disk,
                            int layer, const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                            const QsaShapes& s, void* stream, int stride = 1);

/// Packs `count` KV blocks from `stage[stage_off..stage_off+count)` into `disk.stage_codes` / `disk.stage_scales`.
void kv_disk_pack_from_stage(const QsaAttnPools& stage, int64_t stage_off, int64_t count, const KvDiskDev& disk,
                             void* stream);

/// Unpacks `count` KV blocks from `disk.stage_codes` / `disk.stage_scales` into `stage[stage_off..stage_off+count)`.
void kv_disk_unpack_to_stage(const QsaAttnPools& stage, int64_t stage_off, int64_t count, const KvDiskDev& disk,
                             void* stream);

}  // namespace basalt::kernels
