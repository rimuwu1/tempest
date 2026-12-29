// src/models/qwen4exp/kernels/kv_disk.cpp - host lifecycle and DirectFile I/O worker for disk-backed KV.
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <utility>

#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

namespace basalt::kernels {
namespace {

constexpr int64_t kFlushBatchPages = kKvDiskFlushBatchBlocks;   // 1 MiB contiguous aligned DirectFile writes
constexpr uint32_t kMaxReadInFlight = kKvDiskMaxReadInFlight;    // bounded async DirectFile read queue depth
constexpr int kDirectWorkers = 4;

template <typename T>
bool alloc_mapped(size_t count, T** out_h, T** out_d, std::string& err, const char* label) {
    void* h = nullptr;
    void* d = nullptr;
    const size_t bytes = count * sizeof(T);
    const cudaError_t e1 = cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (e1 != cudaSuccess) {
        err = std::string(label) + ": cudaHostAlloc: " + cudaGetErrorString(e1);
        return false;
    }
    std::memset(h, 0, bytes);
    const cudaError_t e2 = cudaHostGetDevicePointer(&d, h, 0);
    if (e2 != cudaSuccess) {
        cudaFreeHost(h);
        err = std::string(label) + ": cudaHostGetDevicePointer: " + cudaGetErrorString(e2);
        return false;
    }
    *out_h = static_cast<T*>(h);
    *out_d = static_cast<T*>(d);
    return true;
}

template <typename T>
void free_mapped(T*& h, T*& d) {
    if (h != nullptr) {
        cudaFreeHost(h);
        h = nullptr;
    }
    d = nullptr;
}

/// Splits native block_q4_0 structs (18 B = 2 B d + 16 B qs) into contiguous 16 B nibble runs and 2 B FP16 scales.
void split_q4_half_to_disk(const uint8_t* ring_src, uint8_t* codes_dst, uint16_t* scales_dst, int n_q4_blocks) {
    const auto* blks = reinterpret_cast<const block_q4_0*>(ring_src);
    for (int i = 0; i < n_q4_blocks; ++i) {
        scales_dst[i] = blks[i].d;
        std::memcpy(codes_dst + (size_t) i * (QK4_0 / 2), blks[i].qs, QK4_0 / 2);
    }
}

/// Recombines contiguous 16 B nibble runs and 2 B FP16 scales back into native block_q4_0 structs.
void combine_q4_half_from_disk(const uint8_t* codes_src, const uint16_t* scales_src, uint8_t* ring_dst,
                               int n_q4_blocks) {
    auto* blks = reinterpret_cast<block_q4_0*>(ring_dst);
    for (int i = 0; i < n_q4_blocks; ++i) {
        blks[i].d = scales_src[i];
        std::memcpy(blks[i].qs, codes_src + (size_t) i * (QK4_0 / 2), QK4_0 / 2);
    }
}

}  // namespace

KvDiskBacking::~KvDiskBacking() { release(); }

bool KvDiskBacking::init(const std::string& dir, int n_layers, int64_t max_blocks, const QsaShapes& s, std::string& err,
                         int64_t ring_blocks, int64_t staging_blocks, KvDiskFormat format) {
    release();

    if (dir.empty()) {
        err = "kv_disk: --kv-disk directory is empty";
        return false;
    }
    if (n_layers <= 0 || max_blocks <= 0 || ring_blocks <= 0 || staging_blocks <= 0) {
        err = "kv_disk: invalid dimensions for backing store";
        return false;
    }

    const KvDiskLayout l = kv_disk_layout(s, format);
    if (l.k_code_bytes <= 0 || l.v_code_bytes <= 0 || l.k_code_bytes + l.v_code_bytes > l.disk_slot_bytes ||
        l.disk_slot_bytes * l.blocks_per_page != (int) kKvDiskPageBytes) {
        err = "kv_disk: invalid block layout size for format " + std::to_string((int) format) +
              " (k=" + std::to_string(l.k_code_bytes) + ", v=" + std::to_string(l.v_code_bytes) + ")";
        return false;
    }
    if (format == KvDiskFormat::Int8 && (l.k_code_bytes + l.v_code_bytes) != (int) kKvDiskPageBytes) {
        err = "kv_disk: expected 4096 B INT8 K+V block size, got " + std::to_string(l.k_code_bytes + l.v_code_bytes);
        return false;
    }
    if (l.k_code_bytes % 16 != 0 || l.v_code_bytes % 16 != 0 || l.half_scale_bytes % 16 != 0 ||
        l.ring_k_bytes % 16 != 0 || l.ring_v_bytes % 16 != 0) {
        err = "kv_disk: block byte runs must be 16-byte aligned";
        return false;
    }
    if (l.blocks_per_page > 1 && (ring_blocks % l.blocks_per_page) != 0) {
        err = "kv_disk: ring_blocks must be a multiple of blocks_per_page";
        return false;
    }

    if (!platform::make_dirs(dir)) {
        err = "kv_disk: failed to create directory '" + dir + "'";
        return false;
    }

    char name_buf[128];
    std::snprintf(name_buf, sizeof(name_buf), "kv_disk_%lld_%llx.bin", (long long) platform::process_id(),
                  (unsigned long long) reinterpret_cast<uintptr_t>(this));
    const char sep = (dir.back() == '/' || dir.back() == '\\') ? '\0' : '/';
    file_path_ = sep ? (dir + sep + name_buf) : (dir + name_buf);

    if (!file_.create_rw_exclusive(file_path_, err, kDirectWorkers)) {
        // exclusive create: a false here means we did not create the file (it already existed, or the create
        // failed), so there is nothing of ours to remove.
        file_path_.clear();
        return false;
    }

    format_ = format;
    n_layers_ = n_layers;
    max_blocks_ = max_blocks;
    blocks_per_page_ = l.blocks_per_page;
    max_pages_ = (max_blocks_ + blocks_per_page_ - 1) / blocks_per_page_;
    ring_blocks_ = ring_blocks;
    staging_blocks_ = staging_blocks;
    shapes_ = s;
    k_code_bytes_ = l.k_code_bytes;
    v_code_bytes_ = l.v_code_bytes;
    half_scale_bytes_ = l.half_scale_bytes;
    half_scale_elems_ = l.half_scale_elems;
    disk_slot_bytes_ = l.disk_slot_bytes;
    ring_k_bytes_ = l.ring_k_bytes;
    ring_v_bytes_ = l.ring_v_bytes;

    auto cleanup_on_fail = [&]() { release(); };

    auto alloc_pin = [&](auto count, auto** out_h, auto** out_d, const char* label) -> bool {
        using Elem = std::remove_pointer_t<std::remove_reference_t<decltype(*out_h)>>;
        if (!alloc_mapped<Elem>((size_t) count, out_h, out_d, err, label)) return false;
        actual_bytes_.pinned += (uint64_t) count * sizeof(Elem);
        return true;
    };

    if (!alloc_pin(1, &h_doorbell_, &d_doorbell_, "kv_disk doorbell") ||
        !alloc_pin(staging_blocks_, &h_miss_blocks_, &d_miss_blocks_, "kv_disk miss_blocks") ||
        !alloc_pin(staging_blocks_, &h_miss_slots_, &d_miss_slots_, "kv_disk miss_slots") ||
        !alloc_pin((size_t) staging_blocks_ * (size_t) disk_slot_bytes_, &h_stage_codes_, &d_stage_codes_,
                   "kv_disk stage_codes") ||
        !alloc_pin(n_layers_, &h_flushed_blocks_, &d_flushed_blocks_, "kv_disk flushed_blocks")) {
        cleanup_on_fail();
        return false;
    }
    if (half_scale_elems_ > 0) {
        if (!alloc_pin((size_t) staging_blocks_ * 2 * (size_t) half_scale_elems_, &h_stage_scales_, &d_stage_scales_,
                       "kv_disk stage_scales")) {
            cleanup_on_fail();
            return false;
        }
    }
    wait_abort_init();

    const size_t ring_idx_bytes = (size_t) staging_blocks_ * sizeof(int32_t);
    if (cudaMalloc(&d_ring_blocks_, ring_idx_bytes) != cudaSuccess) {
        err = "kv_disk: cudaMalloc ring index buffers failed";
        cleanup_on_fail();
        return false;
    }
    actual_bytes_.vram += ring_idx_bytes;
    if (cudaMalloc(&d_ring_slots_, ring_idx_bytes) != cudaSuccess) {
        err = "kv_disk: cudaMalloc ring index buffers failed";
        cleanup_on_fail();
        return false;
    }
    actual_bytes_.vram += ring_idx_bytes;

    const size_t io_buf_bytes = (size_t) staging_blocks_ * (size_t) kKvDiskPageBytes;
    const size_t flush_buf_bytes = (size_t) kFlushBatchPages * (size_t) kKvDiskPageBytes;
    h_io_buf_ = static_cast<uint8_t*>(platform::DirectFile::alloc_aligned(io_buf_bytes));
    if (h_io_buf_ != nullptr) actual_bytes_.pageable += io_buf_bytes;
    h_flush_buf_ = static_cast<uint8_t*>(platform::DirectFile::alloc_aligned(flush_buf_bytes));
    if (h_flush_buf_ != nullptr) actual_bytes_.pageable += flush_buf_bytes;
    if (h_io_buf_ == nullptr || h_flush_buf_ == nullptr) {
        err = "kv_disk: aligned I/O buffer allocation failed";
        cleanup_on_fail();
        return false;
    }

    layers_.assign((size_t) n_layers_, LayerState{});
    error_latched_.store(false, std::memory_order_relaxed);
    stop_requested_.store(false, std::memory_order_relaxed);
    initialized_.store(true, std::memory_order_release);

    worker_ = std::thread(&KvDiskBacking::worker_loop, this);
    return true;
}

void KvDiskBacking::release() {
    if (initialized_.exchange(false, std::memory_order_acq_rel)) {
        stop_requested_.store(true, std::memory_order_release);
        file_.wake();
        if (worker_.joinable()) worker_.join();
    } else if (worker_.joinable()) {
        stop_requested_.store(true, std::memory_order_release);
        file_.wake();
        worker_.join();
    }

    file_.close();
    file_path_.clear();

    platform::DirectFile::free_aligned(h_io_buf_);
    h_io_buf_ = nullptr;
    platform::DirectFile::free_aligned(h_flush_buf_);
    h_flush_buf_ = nullptr;

    if (d_ring_blocks_ != nullptr) {
        cudaFree(d_ring_blocks_);
        d_ring_blocks_ = nullptr;
    }
    if (d_ring_slots_ != nullptr) {
        cudaFree(d_ring_slots_);
        d_ring_slots_ = nullptr;
    }

    free_mapped(h_doorbell_, d_doorbell_);
    free_mapped(h_miss_blocks_, d_miss_blocks_);
    free_mapped(h_miss_slots_, d_miss_slots_);
    free_mapped(h_stage_codes_, d_stage_codes_);
    free_mapped(h_stage_scales_, d_stage_scales_);
    free_mapped(h_flushed_blocks_, d_flushed_blocks_);

    layers_.clear();
    actual_bytes_ = KvDiskBytes{};
    registered_ring_bytes_ = 0;
    format_ = KvDiskFormat::Int8;
    n_layers_ = 0;
    max_blocks_ = 0;
    max_pages_ = 0;
    ring_blocks_ = 0;
    staging_blocks_ = 0;
    k_code_bytes_ = 0;
    v_code_bytes_ = 0;
    half_scale_bytes_ = 0;
    half_scale_elems_ = 0;
    disk_slot_bytes_ = (int) kKvDiskPageBytes;
    blocks_per_page_ = 1;
    ring_k_bytes_ = 0;
    ring_v_bytes_ = 0;
}

void KvDiskBacking::publish_flushed(int layer, int64_t blocks) {
    layers_[(size_t) layer].flushed_blocks = blocks;
    if (h_flushed_blocks_ != nullptr) {
        std::atomic_ref<int64_t>(h_flushed_blocks_[layer]).store(blocks, std::memory_order_release);
    }
}

bool KvDiskBacking::register_layer(int layer, void* ring_k, void* ring_v, uint16_t* ring_ks, uint16_t* ring_vs,
                                   std::string& err) {
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer index for register_layer";
        return false;
    }
    const bool need_ring_scales = (format_ == KvDiskFormat::Int8);
    if (ring_k == nullptr || ring_v == nullptr || (need_ring_scales && (ring_ks == nullptr || ring_vs == nullptr))) {
        err = "kv_disk: null host ring pointer";
        return false;
    }
    LayerState& L = layers_[(size_t) layer];
    const uint64_t layer_ring_bytes =
        (uint64_t) ring_blocks_ *
        ((uint64_t) ring_k_bytes_ + (uint64_t) ring_v_bytes_ +
         (need_ring_scales ? 2ull * (uint64_t) half_scale_bytes_ : 0ull));
    if (L.registered) {
        actual_bytes_.pageable -= (uint64_t) (L.h_k_scale.size() + L.h_v_scale.size()) * sizeof(uint16_t);
        registered_ring_bytes_ -= layer_ring_bytes;
    }
    L.ring_k = static_cast<uint8_t*>(ring_k);
    L.ring_v = static_cast<uint8_t*>(ring_v);
    L.ring_ks = need_ring_scales ? ring_ks : nullptr;
    L.ring_vs = need_ring_scales ? ring_vs : nullptr;
    if (half_scale_elems_ > 0) {
        L.h_k_scale.assign((size_t) max_blocks_ * (size_t) half_scale_elems_, 0);
        L.h_v_scale.assign((size_t) max_blocks_ * (size_t) half_scale_elems_, 0);
        actual_bytes_.pageable += (uint64_t) (L.h_k_scale.size() + L.h_v_scale.size()) * sizeof(uint16_t);
    } else {
        L.h_k_scale.clear();
        L.h_v_scale.clear();
    }
    registered_ring_bytes_ += layer_ring_bytes;
    publish_flushed(layer, 0);
    L.registered = true;
    return true;
}

uint64_t KvDiskBacking::page_offset(int layer, int64_t page_id) const {
    return (uint64_t) (((int64_t) layer * max_pages_) + page_id) * (uint64_t) kKvDiskPageBytes;
}

void KvDiskBacking::store_block_to_ring(const LayerState& L, int64_t blk, const uint8_t* codes, const uint16_t* k_scale,
                                        const uint16_t* v_scale) const {
    const int64_t slot = blk % ring_blocks_;
    if (format_ == KvDiskFormat::Q4_0) {
        combine_q4_half_from_disk(codes, k_scale, L.ring_k + (size_t) slot * (size_t) ring_k_bytes_, half_scale_elems_);
        combine_q4_half_from_disk(codes + k_code_bytes_, v_scale, L.ring_v + (size_t) slot * (size_t) ring_v_bytes_,
                                  half_scale_elems_);
    } else {
        std::memcpy(L.ring_k + (size_t) slot * (size_t) ring_k_bytes_, codes, (size_t) k_code_bytes_);
        std::memcpy(L.ring_v + (size_t) slot * (size_t) ring_v_bytes_, codes + k_code_bytes_, (size_t) v_code_bytes_);
        if (format_ == KvDiskFormat::Int8 && half_scale_bytes_ > 0) {
            std::memcpy(L.ring_ks + (size_t) slot * (size_t) half_scale_elems_, k_scale, (size_t) half_scale_bytes_);
            std::memcpy(L.ring_vs + (size_t) slot * (size_t) half_scale_elems_, v_scale, (size_t) half_scale_bytes_);
        }
    }
}

bool KvDiskBacking::flush_committed(int layer, int64_t upto_blocks, std::string& err) {
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer in flush_committed";
        return false;
    }
    LayerState& L = layers_[(size_t) layer];
    if (!L.registered) {
        err = "kv_disk: unregistered layer in flush_committed";
        return false;
    }
    const int64_t aligned_upto = upto_blocks & ~((int64_t) blocks_per_page_ - 1);
    if (aligned_upto <= L.flushed_blocks) return true;
    if (upto_blocks > max_blocks_) {
        err = "kv_disk: upto_blocks exceeds max_blocks";
        latch_error(err);
        return false;
    }
    const int64_t pending = aligned_upto - L.flushed_blocks;
    if (pending > ring_blocks_) {
        err = "kv_disk: un-flushed ring blocks wrapped before flush";
        latch_error(err);
        return false;
    }

    const int64_t batch_blocks = kFlushBatchPages * blocks_per_page_;
    const int tail_pad = disk_slot_bytes_ - (k_code_bytes_ + v_code_bytes_);
    int64_t cur = L.flushed_blocks;
    while (cur < aligned_upto) {
        const int64_t n = std::min<int64_t>(batch_blocks, aligned_upto - cur);
        const int64_t n_pages = n / blocks_per_page_;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t blk = cur + i;
            const int64_t slot = blk % ring_blocks_;
            uint8_t* dst = h_flush_buf_ + (size_t) i * (size_t) disk_slot_bytes_;
            if (format_ == KvDiskFormat::Q4_0) {
                split_q4_half_to_disk(L.ring_k + (size_t) slot * (size_t) ring_k_bytes_, dst,
                                      L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                                      half_scale_elems_);
                split_q4_half_to_disk(L.ring_v + (size_t) slot * (size_t) ring_v_bytes_, dst + k_code_bytes_,
                                      L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                                      half_scale_elems_);
            } else {
                std::memcpy(dst, L.ring_k + (size_t) slot * (size_t) ring_k_bytes_, (size_t) k_code_bytes_);
                std::memcpy(dst + k_code_bytes_, L.ring_v + (size_t) slot * (size_t) ring_v_bytes_,
                            (size_t) v_code_bytes_);
                if (tail_pad > 0) std::memset(dst + k_code_bytes_ + v_code_bytes_, 0, (size_t) tail_pad);
                if (half_scale_bytes_ > 0) {
                    std::memcpy(L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                                L.ring_ks + (size_t) slot * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                    std::memcpy(L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                                L.ring_vs + (size_t) slot * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                }
            }
        }
        const uint32_t write_bytes = (uint32_t) (n_pages * kKvDiskPageBytes);
        if (!file_.write_all(page_offset(layer, cur / blocks_per_page_), h_flush_buf_, write_bytes, err)) {
            latch_error(err);
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.disk_writes += (uint64_t) n_pages;
            counters_.bytes_written += (uint64_t) write_bytes;
            counters_.write_batches += 1;
        }
        cur += n;
    }

    publish_flushed(layer, aligned_upto);
    return true;
}

bool KvDiskBacking::flush_all_layers(int64_t upto_blocks, std::string& err, int64_t min_batch) {
    for (int l = 0; l < n_layers_; ++l) {
        if (!layers_[(size_t) l].registered) continue;
        if (upto_blocks - layers_[(size_t) l].flushed_blocks < min_batch) continue;
        if (!flush_committed(l, upto_blocks, err)) return false;
    }
    return true;
}

bool KvDiskBacking::flush_from_stage(int layer, const QsaAttnPools& stage, int64_t b0, int64_t count, void* stream,
                                     std::string& err) {
    if (count <= 0) return true;
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer in flush_from_stage";
        return false;
    }
    LayerState& L = layers_[(size_t) layer];
    if (!L.registered || b0 < 0 || b0 + count > max_blocks_) {
        err = "kv_disk: invalid range in flush_from_stage";
        return false;
    }

    const KvDiskDev dev = dev_for_layer(layer);
    int64_t off = 0;
    int64_t b_cur = b0;
    int64_t rem = count;
    const int tail_pad = disk_slot_bytes_ - (k_code_bytes_ + v_code_bytes_);

    // For multi-block pages (Q4_0), if b0 starts mid-page, copy the leading block into the ring and flush the
    // completed page from the ring (its even sibling is already in the ring because flushed_blocks is page-aligned).
    if (blocks_per_page_ > 1 && (b_cur % blocks_per_page_) != 0) {
        if (L.flushed_blocks > (b_cur & ~((int64_t) blocks_per_page_ - 1))) {
            err = "kv_disk: mid-page flush_from_stage requires flushed_blocks at page boundary";
            latch_error(err);
            return false;
        }
        kv_disk_pack_from_stage(stage, off, 1, dev, stream);
        const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (se != cudaSuccess) {
            err = std::string("kv_disk: stage pack head sync: ") + cudaGetErrorString(se);
            latch_error(err);
            return false;
        }
        store_block_to_ring(L, b_cur, h_stage_codes_, h_stage_scales_, h_stage_scales_ + half_scale_elems_);
        ++b_cur;
        ++off;
        --rem;
        if ((b_cur % blocks_per_page_) == 0) {
            if (!flush_committed(layer, b_cur, err)) return false;
        }
    }

    const int64_t full_rem = rem & ~((int64_t) blocks_per_page_ - 1);
    const int64_t max_chunk = staging_blocks_ & ~((int64_t) blocks_per_page_ - 1);
    int64_t done = 0;
    while (done < full_rem) {
        const int64_t n = std::min<int64_t>(max_chunk, full_rem - done);
        const int64_t n_pages = n / blocks_per_page_;
        kv_disk_pack_from_stage(stage, off + done, n, dev, stream);
        const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (se != cudaSuccess) {
            err = std::string("kv_disk: stage pack sync: ") + cudaGetErrorString(se);
            latch_error(err);
            return false;
        }

        const size_t copy_bytes = (size_t) n * (size_t) disk_slot_bytes_;
        std::memcpy(h_io_buf_, h_stage_codes_, copy_bytes);
        if (tail_pad > 0) {
            for (int64_t i = 0; i < n; ++i) {
                std::memset(h_io_buf_ + (size_t) i * (size_t) disk_slot_bytes_ + k_code_bytes_ + v_code_bytes_, 0,
                            (size_t) tail_pad);
            }
        }
        if (half_scale_bytes_ > 0) {
            for (int64_t i = 0; i < n; ++i) {
                const int64_t blk = b_cur + done + i;
                std::memcpy(L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                            h_stage_scales_ + (size_t) i * 2 * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                std::memcpy(L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                            h_stage_scales_ + ((size_t) i * 2 + 1) * (size_t) half_scale_elems_,
                            (size_t) half_scale_bytes_);
            }
        }

        const uint32_t write_bytes = (uint32_t) (n_pages * kKvDiskPageBytes);
        if (!file_.write_all(page_offset(layer, (b_cur + done) / blocks_per_page_), h_io_buf_, write_bytes, err)) {
            latch_error(err);
            return false;
        }

        {
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.disk_writes += (uint64_t) n_pages;
            counters_.bytes_written += (uint64_t) write_bytes;
            counters_.write_batches += 1;
        }
        done += n;
    }

    if (full_rem > 0) publish_flushed(layer, b_cur + full_rem);

    // Keep any trailing odd block(s) in the host circular ring until the next block completes the 4 KiB page.
    for (int64_t i = full_rem; i < rem; ++i) {
        kv_disk_pack_from_stage(stage, off + i, 1, dev, stream);
        const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (se != cudaSuccess) {
            err = std::string("kv_disk: stage pack tail sync: ") + cudaGetErrorString(se);
            latch_error(err);
            return false;
        }
        store_block_to_ring(L, b_cur + i, h_stage_codes_, h_stage_scales_, h_stage_scales_ + half_scale_elems_);
    }
    return true;
}

bool KvDiskBacking::stage_to_device(int layer, const QsaAttnPools& stage, int64_t n_blocks, void* stream,
                                    std::string& err) {
    if (n_blocks <= 0) return true;
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer in stage_to_device";
        return false;
    }
    const LayerState& L = layers_[(size_t) layer];
    if (!L.registered || n_blocks > max_blocks_) {
        err = "kv_disk: invalid range in stage_to_device";
        return false;
    }

    const KvDiskDev dev = dev_for_layer(layer);
    const int64_t disk_end = std::min(n_blocks, L.flushed_blocks);
    const int64_t max_chunk = staging_blocks_ & ~((int64_t) blocks_per_page_ - 1);
    int64_t off = 0;
    while (off < disk_end) {
        const int64_t n = std::min<int64_t>(max_chunk, disk_end - off);
        const int64_t n_pages = (n + blocks_per_page_ - 1) / blocks_per_page_;
        const uint32_t read_bytes = (uint32_t) (n_pages * kKvDiskPageBytes);
        if (!file_.read_all(page_offset(layer, off / blocks_per_page_), h_io_buf_, read_bytes, err)) {
            latch_error(err);
            return false;
        }
        std::memcpy(h_stage_codes_, h_io_buf_, (size_t) n * (size_t) disk_slot_bytes_);
        if (half_scale_bytes_ > 0) {
            for (int64_t i = 0; i < n; ++i) {
                const int64_t blk = off + i;
                std::memcpy(h_stage_scales_ + (size_t) i * 2 * (size_t) half_scale_elems_,
                            L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                std::memcpy(h_stage_scales_ + ((size_t) i * 2 + 1) * (size_t) half_scale_elems_,
                            L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
            }
        }
        kv_disk_unpack_to_stage(stage, off, n, dev, stream);
        const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (se != cudaSuccess) {
            err = std::string("kv_disk: stage unpack sync: ") + cudaGetErrorString(se);
            latch_error(err);
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.disk_reads += (uint64_t) n_pages;
            counters_.bytes_read += (uint64_t) read_bytes;
            counters_.read_batches += 1;
        }
        off += n;
    }

    while (off < n_blocks) {
        const int64_t n = std::min<int64_t>(staging_blocks_, n_blocks - off);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t blk = off + i;
            const int64_t slot = blk % ring_blocks_;
            uint8_t* dst = h_stage_codes_ + (size_t) i * (size_t) disk_slot_bytes_;
            if (format_ == KvDiskFormat::Q4_0) {
                split_q4_half_to_disk(L.ring_k + (size_t) slot * (size_t) ring_k_bytes_, dst,
                                      h_stage_scales_ + (size_t) i * 2 * (size_t) half_scale_elems_,
                                      half_scale_elems_);
                split_q4_half_to_disk(L.ring_v + (size_t) slot * (size_t) ring_v_bytes_, dst + k_code_bytes_,
                                      h_stage_scales_ + ((size_t) i * 2 + 1) * (size_t) half_scale_elems_,
                                      half_scale_elems_);
            } else {
                std::memcpy(dst, L.ring_k + (size_t) slot * (size_t) ring_k_bytes_, (size_t) k_code_bytes_);
                std::memcpy(dst + k_code_bytes_, L.ring_v + (size_t) slot * (size_t) ring_v_bytes_,
                            (size_t) v_code_bytes_);
                if (half_scale_bytes_ > 0) {
                    std::memcpy(h_stage_scales_ + (size_t) i * 2 * (size_t) half_scale_elems_,
                                L.ring_ks + (size_t) slot * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                    std::memcpy(h_stage_scales_ + ((size_t) i * 2 + 1) * (size_t) half_scale_elems_,
                                L.ring_vs + (size_t) slot * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                }
            }
        }
        kv_disk_unpack_to_stage(stage, off, n, dev, stream);
        const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (se != cudaSuccess) {
            err = std::string("kv_disk: ring stage unpack sync: ") + cudaGetErrorString(se);
            latch_error(err);
            return false;
        }
        off += n;
    }
    return true;
}

bool KvDiskBacking::copy_tail_block_to_ring(int layer, const QsaAttnPools& stage, int64_t block_id, void* stream,
                                            std::string& err) {
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer in copy_tail_block_to_ring";
        return false;
    }
    const LayerState& L = layers_[(size_t) layer];
    if (!L.registered || block_id < 0 || block_id >= max_blocks_) {
        err = "kv_disk: invalid block in copy_tail_block_to_ring";
        return false;
    }
    const KvDiskDev dev = dev_for_layer(layer);
    kv_disk_pack_from_stage(stage, block_id, 1, dev, stream);
    const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    if (se != cudaSuccess) {
        err = std::string("kv_disk: tail pack sync: ") + cudaGetErrorString(se);
        latch_error(err);
        return false;
    }
    store_block_to_ring(L, block_id, h_stage_codes_, h_stage_scales_, h_stage_scales_ + half_scale_elems_);
    return true;
}

bool KvDiskBacking::prepare_decode_pos(int64_t pos, int64_t page_size, bool& rewound, std::string& err) {
    rewound = false;
    if (!initialized_.load(std::memory_order_acquire) || pos < 0 || page_size <= 0) return true;
    const int64_t blk = pos / page_size;
    const int64_t aligned_blk = blk & ~((int64_t) blocks_per_page_ - 1);
    const bool partial = (pos % page_size) != 0 || blk != aligned_blk;
    for (int l = 0; l < n_layers_; ++l) {
        LayerState& L = layers_[(size_t) l];
        if (!L.registered || aligned_blk >= L.flushed_blocks) continue;
        rewound = true;
        if (partial) {
            const int64_t page_id = blk / blocks_per_page_;
            if (!file_.read_all(page_offset(l, page_id), h_io_buf_, (uint32_t) kKvDiskPageBytes, err)) {
                latch_error(err);
                return false;
            }
            const int64_t restore_end = std::min(blk + 1, L.flushed_blocks);
            for (int64_t rb = aligned_blk; rb < restore_end; ++rb) {
                const uint8_t* src = h_io_buf_ + (size_t) (rb - aligned_blk) * (size_t) disk_slot_bytes_;
                const uint16_t* ks =
                    half_scale_bytes_ > 0 ? (L.h_k_scale.data() + (size_t) rb * (size_t) half_scale_elems_) : nullptr;
                const uint16_t* vs =
                    half_scale_bytes_ > 0 ? (L.h_v_scale.data() + (size_t) rb * (size_t) half_scale_elems_) : nullptr;
                store_block_to_ring(L, rb, src, ks, vs);
            }
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.disk_reads += 1;
            counters_.bytes_read += (uint64_t) kKvDiskPageBytes;
            counters_.read_batches += 1;
        }
        publish_flushed(l, aligned_blk);
    }
    return true;
}

void KvDiskBacking::reset_state() {
    error_latched_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(err_mu_);
        last_error_.clear();
    }
    if (h_doorbell_ != nullptr) {
        h_doorbell_->active_seq = 0;
        h_doorbell_->miss_count = 0;
        h_doorbell_->ring_count = 0;
        h_doorbell_->failed = 0;
    }
    for (int l = 0; l < (int) layers_.size(); ++l) publish_flushed(l, 0);
}

void KvDiskBacking::rewind_blocks(int layer, int64_t new_blocks) {
    if (layer >= 0 && layer < (int) layers_.size()) {
        const int64_t aligned = std::max<int64_t>(0, new_blocks) & ~((int64_t) blocks_per_page_ - 1);
        publish_flushed(layer, std::min(layers_[(size_t) layer].flushed_blocks, aligned));
    }
}

KvDiskDev KvDiskBacking::dev_for_layer(int layer) const {
    KvDiskDev d{};
    d.doorbell = d_doorbell_;
    d.miss_blocks = d_miss_blocks_;
    d.miss_slots = d_miss_slots_;
    d.ring_blocks = d_ring_blocks_;
    d.ring_slots = d_ring_slots_;
    d.stage_codes = d_stage_codes_;
    d.stage_scales = d_stage_scales_;
    d.max_blocks = max_blocks_;
    d.staging_blocks = staging_blocks_;
    d.flushed_blocks =
        (d_flushed_blocks_ != nullptr && layer >= 0 && layer < n_layers_) ? (d_flushed_blocks_ + layer) : nullptr;
    d.format = format_;
    d.k_code_bytes = k_code_bytes_;
    d.v_code_bytes = v_code_bytes_;
    d.half_scale_bytes = half_scale_bytes_;
    d.disk_slot_bytes = disk_slot_bytes_;
    d.ring_k_bytes = ring_k_bytes_;
    d.ring_v_bytes = ring_v_bytes_;
    return d;
}

int64_t KvDiskBacking::flushed_blocks(int layer) const {
    if (layer < 0 || layer >= (int) layers_.size()) return 0;
    return layers_[(size_t) layer].flushed_blocks;
}

bool KvDiskBacking::has_error() const {
    if (error_latched_.load(std::memory_order_acquire)) return true;
    return h_doorbell_ != nullptr && h_doorbell_->failed != 0;
}

std::string KvDiskBacking::last_error() const {
    std::lock_guard<std::mutex> lk(err_mu_);
    return last_error_;
}

KvDiskCounters KvDiskBacking::counters() const {
    std::lock_guard<std::mutex> lk(cnt_mu_);
    return counters_;
}

void KvDiskBacking::reset_counters() {
    std::lock_guard<std::mutex> lk(cnt_mu_);
    counters_ = KvDiskCounters{};
}

uint64_t KvDiskBacking::host_bytes() const {
    return actual_bytes_.pinned + actual_bytes_.pageable + registered_ring_bytes_;
}

KvDiskBytes KvDiskBacking::actual_bytes() const {
    return actual_bytes_;
}

bool KvDiskBacking::truncate_backing_for_test(uint64_t bytes, std::string& err) {
    return file_.truncate(bytes, err);
}

void KvDiskBacking::note_ring_copies(uint64_t n) {
    std::lock_guard<std::mutex> lk(cnt_mu_);
    counters_.ring_copies += n;
}

void KvDiskBacking::latch_error(const std::string& msg) {
    {
        std::lock_guard<std::mutex> lk(err_mu_);
        if (last_error_.empty()) last_error_ = msg;
    }
    error_latched_.store(true, std::memory_order_release);
    if (h_doorbell_ != nullptr) {
        h_doorbell_->failed = 1;
        std::atomic_thread_fence(std::memory_order_release);
    }
    basalt::log::error("basalt", "%s", msg.c_str());
}

void KvDiskBacking::worker_loop() {
    constexpr auto kYieldEvery = std::chrono::microseconds(50);
    constexpr auto kSpinBeforeSleep = std::chrono::milliseconds(200);
    uint64_t handled_seq = 0;
    uint32_t idle_spins = 0;
    auto idle_since = std::chrono::steady_clock::now();
    auto yield_at = idle_since + kYieldEvery;
    while (!stop_requested_.load(std::memory_order_acquire)) {
        const uint64_t req = h_doorbell_->req_seq;
        if (req == handled_seq) {
            platform::cpu_relax();
            if ((++idle_spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (now - idle_since < kSpinBeforeSleep) {
                if (now >= yield_at) {
                    std::this_thread::yield();
                    yield_at = now + kYieldEvery;
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            continue;
        }
        idle_spins = 0;
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t layer = h_doorbell_->layer;
        const uint32_t count = h_doorbell_->miss_count;
        handle_read_batch(layer, count);
        handled_seq = req;
        std::atomic_thread_fence(std::memory_order_release);
        h_doorbell_->done_seq = req;
        idle_since = std::chrono::steady_clock::now();
        yield_at = idle_since + kYieldEvery;
    }
}

void KvDiskBacking::handle_read_batch(uint32_t layer, uint32_t count) {
    if (error_latched_.load(std::memory_order_acquire)) {
        h_doorbell_->failed = 1;
        return;
    }
    if (layer >= (uint32_t) n_layers_ || count == 0 || (int64_t) count > staging_blocks_) {
        latch_error("kv_disk: invalid read request metadata from GPU");
        return;
    }
    const LayerState& L = layers_[(size_t) layer];
    if (!L.registered) {
        latch_error("kv_disk: read requested for unregistered layer");
        return;
    }

    // Validate miss blocks, deduplicate physical 4 KiB pages (Q4_0 packs 2 blocks/page), and sort by page_id
    // so contiguous misses coalesce into larger sequential DirectFile extent reads (up to 64 pages / 256 KiB).
    constexpr int64_t kMaxExtentPages = 64;
    std::vector<std::pair<int64_t, uint32_t>> page_refs;
    page_refs.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t blk = h_miss_blocks_[i];
        if (blk < 0 || (int64_t) blk >= L.flushed_blocks) {
            latch_error("kv_disk: read requested for out-of-range or un-flushed block " + std::to_string(blk));
            return;
        }
        page_refs.emplace_back((int64_t) blk / blocks_per_page_, i);
    }
    std::sort(page_refs.begin(), page_refs.end());
    std::vector<uint32_t> miss_io_idx(count);
    std::vector<int64_t> unique_pages;
    unique_pages.reserve(count);
    for (const auto& [pid, miss_i] : page_refs) {
        if (unique_pages.empty() || unique_pages.back() != pid) unique_pages.push_back(pid);
        miss_io_idx[miss_i] = (uint32_t) (unique_pages.size() - 1);
    }

    struct ExtentReq {
        uint32_t io_start;
        uint32_t n_pages;
        int64_t page_id;
    };
    std::vector<ExtentReq> extents;
    extents.reserve(unique_pages.size());
    for (uint32_t i = 0; i < (uint32_t) unique_pages.size();) {
        uint32_t run = 1;
        while ((i + run) < (uint32_t) unique_pages.size() && run < (uint32_t) kMaxExtentPages &&
               unique_pages[i + run] == unique_pages[i + run - 1] + 1) {
            ++run;
        }
        extents.push_back({i, run, unique_pages[i]});
        i += run;
    }

    const uint32_t n_pages_total = (uint32_t) unique_pages.size();
    const uint32_t n_extents = (uint32_t) extents.size();
    bool read_ok = true;
    std::string first_err;
    uint32_t next_submit = 0;
    uint32_t completed = 0;
    std::string err;

    while (completed < n_extents) {
        while (read_ok && next_submit < n_extents && (next_submit - completed) < kMaxReadInFlight) {
            const ExtentReq& ex = extents[next_submit];
            uint8_t* dst = h_io_buf_ + (size_t) ex.io_start * (size_t) kKvDiskPageBytes;
            const uint32_t len = ex.n_pages * (uint32_t) kKvDiskPageBytes;
            if (!file_.submit(page_offset((int) layer, ex.page_id), dst, len, (uint64_t) next_submit, err)) {
                read_ok = false;
                first_err = "kv_disk: DirectFile::submit failed: " + err;
                break;
            }
            ++next_submit;
        }

        if (completed == next_submit && !read_ok) break;

        platform::Completion comps[64];
        const int n = file_.wait(comps, 64, 5000);
        if (n < 0) {
            read_ok = false;
            if (first_err.empty()) first_err = "kv_disk: DirectFile::wait failed";
            break;
        }
        if (n == 0) {
            if (stop_requested_.load(std::memory_order_acquire)) {
                read_ok = false;
                if (first_err.empty()) first_err = "kv_disk: worker stopped during pending read";
                break;
            }
            continue;
        }
        for (int j = 0; j < n; ++j) {
            if (comps[j].tag == platform::DirectFile::WAKE_TAG) continue;
            const uint32_t idx = (uint32_t) comps[j].tag;
            const uint32_t want = (idx < n_extents) ? (extents[idx].n_pages * (uint32_t) kKvDiskPageBytes) : 0u;
            if (!comps[j].ok || comps[j].bytes != want) {
                read_ok = false;
                if (first_err.empty()) {
                    first_err = "kv_disk: short or failed disk read (bytes=" + std::to_string(comps[j].bytes) +
                                ", want=" + std::to_string(want) + ", " +
                                platform::os_error_text(comps[j].os_error) + ")";
                }
            }
            ++completed;
        }
    }

    if (!read_ok) {
        latch_error(first_err);
        return;
    }

    for (uint32_t i = 0; i < count; ++i) {
        const int32_t blk = h_miss_blocks_[i];
        const size_t slot_in_page = (blocks_per_page_ > 1) ? (size_t) (blk % blocks_per_page_) : 0u;
        const uint8_t* src = h_io_buf_ + (size_t) miss_io_idx[i] * (size_t) kKvDiskPageBytes +
                             slot_in_page * (size_t) disk_slot_bytes_;
        std::memcpy(h_stage_codes_ + (size_t) i * (size_t) disk_slot_bytes_, src, (size_t) disk_slot_bytes_);
    }

    if (half_scale_bytes_ > 0) {
        for (uint32_t i = 0; i < count; ++i) {
            const int32_t blk = h_miss_blocks_[i];
            std::memcpy(h_stage_scales_ + (size_t) i * 2 * (size_t) half_scale_elems_,
                        L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
            std::memcpy(h_stage_scales_ + ((size_t) i * 2 + 1) * (size_t) half_scale_elems_,
                        L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
        }
    }

    {
        std::lock_guard<std::mutex> lk(cnt_mu_);
        counters_.disk_reads += (uint64_t) n_pages_total;
        counters_.disk_iops += (uint64_t) n_extents;
        counters_.bytes_read += (uint64_t) n_pages_total * (uint64_t) kKvDiskPageBytes;
        counters_.read_batches += 1;
    }
}

}  // namespace basalt::kernels
