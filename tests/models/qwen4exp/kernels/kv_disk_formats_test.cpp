// tests/models/qwen4exp/kernels/kv_disk_formats_test.cpp
// Round-trip tests for KvDiskBacking across Int8, K8v5, and Q4_0 (including 2-blocks-per-4K coalescing,
// odd block counts, odd b0 continuation, mid-page rewind, and truncate_backing_for_test error latching).
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

using namespace basalt::kernels;

namespace {

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define CUDA_CHECK(expr)                                                                           \
    do {                                                                                           \
        cudaError_t _e = (expr);                                                                   \
        if (_e != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s\n", __FILE__, __LINE__,                    \
                         cudaGetErrorString(_e));                                                  \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

QsaShapes qwen4_shapes() {
    QsaShapes s{};
    s.n_head = 32;
    s.n_head_kv = 2;
    s.head_dim = 256;
    s.page_size = 4;
    s.idx_block = 4;
    s.idx_dim = 128;
    s.n_rot = 64;
    return s;
}

void fill_pattern(std::vector<uint8_t>& buf, uint32_t seed) {
    uint32_t x = seed ? seed : 1u;
    for (size_t i = 0; i < buf.size(); ++i) {
        x = x * 1664525u + 1013904223u;
        buf[i] = static_cast<uint8_t>(x >> 24);
    }
}

void test_format(KvDiskFormat fmt, const char* name, const std::string& tmp_dir) {
    std::printf("Testing KvDiskFormat::%s...\n", name);
    const QsaShapes s = qwen4_shapes();
    const KvDiskLayout lay = kv_disk_layout(s, fmt);
    const int n_layers = 2;
    const int64_t max_blocks = 64;
    const int64_t ring_blocks = 16;
    const int64_t staging_blocks = 32;

    KvDiskBacking disk;
    std::string err;
    CHECK(disk.init(tmp_dir, n_layers, max_blocks, s, err, ring_blocks, staging_blocks, fmt), err.c_str());
    CHECK(disk.bypasses_cache(), "DirectFile::bypasses_cache() must be true");

    // Memory plan must match actual allocated bytes before layer registration.
    const KvDiskBytes plan = kv_disk_bytes(s, n_layers, max_blocks, staging_blocks, fmt);
    const KvDiskBytes init_actual = disk.actual_bytes();
    CHECK(plan.pinned == init_actual.pinned, "pinned bytes mismatch");
    CHECK(plan.vram == init_actual.vram, "vram bytes mismatch");
    CHECK(init_actual.pageable == (uint64_t) staging_blocks * kKvDiskPageBytes +
                                      (uint64_t) kKvDiskFlushBatchBlocks * kKvDiskPageBytes,
          "init pageable bytes mismatch");

    // Allocate pinned host ring for layer 0.
    const size_t ring_k_sz = (size_t) ring_blocks * (size_t) lay.ring_k_bytes;
    const size_t ring_v_sz = (size_t) ring_blocks * (size_t) lay.ring_v_bytes;
    const size_t ring_s_sz = (size_t) ring_blocks * (size_t) lay.half_scale_bytes;
    uint8_t *h_rk = nullptr, *d_rk = nullptr, *h_rv = nullptr, *d_rv = nullptr;
    uint16_t *h_rks = nullptr, *d_rks = nullptr, *h_rvs = nullptr, *d_rvs = nullptr;
    CUDA_CHECK(cudaHostAlloc((void**) &h_rk, ring_k_sz, cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc((void**) &h_rv, ring_v_sz, cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostGetDevicePointer((void**) &d_rk, h_rk, 0));
    CUDA_CHECK(cudaHostGetDevicePointer((void**) &d_rv, h_rv, 0));
    std::memset(h_rk, 0, ring_k_sz);
    std::memset(h_rv, 0, ring_v_sz);
    if (fmt == KvDiskFormat::Int8) {
        CUDA_CHECK(cudaHostAlloc((void**) &h_rks, ring_s_sz, cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc((void**) &h_rvs, ring_s_sz, cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer((void**) &d_rks, h_rks, 0));
        CUDA_CHECK(cudaHostGetDevicePointer((void**) &d_rvs, h_rvs, 0));
        std::memset(h_rks, 0, ring_s_sz);
        std::memset(h_rvs, 0, ring_s_sz);
    }
    CHECK(disk.register_layer(0, h_rk, h_rv, h_rks, h_rvs, err), err.c_str());

    // Allocate GPU staging pool for 16 blocks.
    const int64_t n_blocks = 11;  // deliberately odd for Q4_0!
    const size_t st_k_sz = (size_t) max_blocks * (size_t) lay.ring_k_bytes;
    const size_t st_v_sz = (size_t) max_blocks * (size_t) lay.ring_v_bytes;
    const size_t st_s_sz = (size_t) max_blocks * (size_t) lay.half_scale_bytes;
    uint8_t *d_sk = nullptr, *d_sv = nullptr, *d_dk = nullptr, *d_dv = nullptr;
    uint16_t *d_sks = nullptr, *d_svs = nullptr, *d_dks = nullptr, *d_dvs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sk, st_k_sz));
    CUDA_CHECK(cudaMalloc(&d_sv, st_v_sz));
    CUDA_CHECK(cudaMalloc(&d_dk, st_k_sz));
    CUDA_CHECK(cudaMalloc(&d_dv, st_v_sz));
    if (fmt == KvDiskFormat::Int8) {
        CUDA_CHECK(cudaMalloc(&d_sks, st_s_sz));
        CUDA_CHECK(cudaMalloc(&d_svs, st_s_sz));
        CUDA_CHECK(cudaMalloc(&d_dks, st_s_sz));
        CUDA_CHECK(cudaMalloc(&d_dvs, st_s_sz));
    }

    std::vector<uint8_t> ref_k((size_t) n_blocks * (size_t) lay.ring_k_bytes);
    std::vector<uint8_t> ref_v((size_t) n_blocks * (size_t) lay.ring_v_bytes);
    std::vector<uint8_t> ref_ks((size_t) n_blocks * (size_t) lay.half_scale_bytes);
    std::vector<uint8_t> ref_vs((size_t) n_blocks * (size_t) lay.half_scale_bytes);
    fill_pattern(ref_k, 100u + (uint32_t) fmt * 17u);
    fill_pattern(ref_v, 200u + (uint32_t) fmt * 23u);
    if (fmt == KvDiskFormat::Int8) {
        fill_pattern(ref_ks, 300u);
        fill_pattern(ref_vs, 400u);
    }

    CUDA_CHECK(cudaMemcpy(d_sk, ref_k.data(), ref_k.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sv, ref_v.data(), ref_v.size(), cudaMemcpyHostToDevice));
    if (fmt == KvDiskFormat::Int8) {
        CUDA_CHECK(cudaMemcpy(d_sks, ref_ks.data(), ref_ks.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svs, ref_vs.data(), ref_vs.size(), cudaMemcpyHostToDevice));
    }

    QsaAttnPools stage{};
    if (fmt == KvDiskFormat::K8v5) {
        stage.k_q80 = d_sk;
        stage.v_q51 = d_sv;
    } else if (fmt == KvDiskFormat::Q4_0) {
        stage.k_q4 = d_sk;
        stage.v_q4 = d_sv;
    } else {
        stage.k_q = reinterpret_cast<int8_t*>(d_sk);
        stage.v_q = reinterpret_cast<int8_t*>(d_sv);
        stage.k_scale = d_sks;
        stage.v_scale = d_svs;
    }

    cudaStream_t cs = nullptr;
    CUDA_CHECK(cudaStreamCreate(&cs));

    // Flush [0, 7) (odd count on Q4_0: flushes 0..5 to disk, keeps 6 in ring)
    CHECK(disk.flush_from_stage(0, stage, 0, 7, cs, err), err.c_str());
    if (fmt == KvDiskFormat::Q4_0) {
        CHECK(disk.flushed_blocks(0) == 6, "Q4_0 must keep odd tail block in ring");
        // Now continue from odd b0 = 7 for count = 4 (7..10): flushes [6,8) and [8,10), keeps 10 in ring.
        QsaAttnPools src7 = stage;
        src7.k_q4 += 7 * lay.ring_k_bytes;
        src7.v_q4 += 7 * lay.ring_v_bytes;
        CHECK(disk.flush_from_stage(0, src7, 7, 4, cs, err), err.c_str());
        CHECK(disk.flushed_blocks(0) == 10, "Q4_0 odd-b0 flush must end at even 10");
    } else {
        CHECK(disk.flushed_blocks(0) == 7, "Int8/K8v5 must flush all 7 blocks");
        QsaAttnPools src7 = stage;
        if (fmt == KvDiskFormat::K8v5) {
            src7.k_q80 += 7 * lay.ring_k_bytes;
            src7.v_q51 += 7 * lay.ring_v_bytes;
        } else {
            src7.k_q += 7 * lay.ring_k_bytes;
            src7.v_q += 7 * lay.ring_v_bytes;
            src7.k_scale += 7 * lay.half_scale_elems;
            src7.v_scale += 7 * lay.half_scale_elems;
        }
        CHECK(disk.flush_from_stage(0, src7, 7, 4, cs, err), err.c_str());
        CHECK(disk.flushed_blocks(0) == 11, "Int8/K8v5 must flush all 11 blocks");
    }

    // Verify stage_to_device round-trip into clean destination pool.
    CUDA_CHECK(cudaMemset(d_dk, 0xAA, st_k_sz));
    CUDA_CHECK(cudaMemset(d_dv, 0xBB, st_v_sz));
    QsaAttnPools dst_stage{};
    if (fmt == KvDiskFormat::K8v5) {
        dst_stage.k_q80 = d_dk;
        dst_stage.v_q51 = d_dv;
    } else if (fmt == KvDiskFormat::Q4_0) {
        dst_stage.k_q4 = d_dk;
        dst_stage.v_q4 = d_dv;
    } else {
        dst_stage.k_q = reinterpret_cast<int8_t*>(d_dk);
        dst_stage.v_q = reinterpret_cast<int8_t*>(d_dv);
        dst_stage.k_scale = d_dks;
        dst_stage.v_scale = d_dvs;
    }
    CHECK(disk.stage_to_device(0, dst_stage, n_blocks, cs, err), err.c_str());

    std::vector<uint8_t> got_k(ref_k.size()), got_v(ref_v.size());
    CUDA_CHECK(cudaMemcpy(got_k.data(), d_dk, ref_k.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_v.data(), d_dv, ref_v.size(), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(ref_k.data(), got_k.data(), ref_k.size()) == 0, "K round-trip mismatch");
    CHECK(std::memcmp(ref_v.data(), got_v.data(), ref_v.size()) == 0, "V round-trip mismatch");
    if (fmt == KvDiskFormat::Int8) {
        std::vector<uint8_t> got_ks(ref_ks.size()), got_vs(ref_vs.size());
        CUDA_CHECK(cudaMemcpy(got_ks.data(), d_dks, ref_ks.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_vs.data(), d_dvs, ref_vs.size(), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(ref_ks.data(), got_ks.data(), ref_ks.size()) == 0, "K scale round-trip mismatch");
        CHECK(std::memcmp(ref_vs.data(), got_vs.data(), ref_vs.size()) == 0, "V scale round-trip mismatch");
    }

    // Verify kv_stream_resolve_disk coalescing + hit/miss + ring serving.
    const int64_t n_slots = kKvStreamMinSlots;
    KvStreamMap m{};
    m.n_blocks = max_blocks;
    m.n_slots = n_slots;
    CUDA_CHECK(cudaMalloc(&m.page_table, (size_t) max_blocks * 4));
    CUDA_CHECK(cudaMalloc(&m.slot_block, (size_t) n_slots * 4));
    CUDA_CHECK(cudaMalloc(&m.slot_stamp, (size_t) n_slots * 4));
    CUDA_CHECK(cudaMalloc(&m.slot_ref, (size_t) n_slots * 4));
    CUDA_CHECK(cudaMalloc(&m.ctl, kKvCtlInts * 4));
    CUDA_CHECK(cudaMalloc(&m.miss_block, (size_t) n_slots * 4));
    CUDA_CHECK(cudaMalloc(&m.miss_slot, (size_t) n_slots * 4));
    kv_stream_reset(m, cs);

    uint8_t *d_slk = nullptr, *d_slv = nullptr;
    uint16_t *d_slks = nullptr, *d_slvs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_slk, (size_t) n_slots * (size_t) lay.ring_k_bytes));
    CUDA_CHECK(cudaMalloc(&d_slv, (size_t) n_slots * (size_t) lay.ring_v_bytes));
    QsaAttnPools slots{};
    KvHostPools host{};
    host.ring_blocks = ring_blocks;
    if (fmt == KvDiskFormat::K8v5) {
        slots.k_q80 = d_slk; slots.v_q51 = d_slv;
        host.k_q80 = d_rk; host.v_q51 = d_rv;
    } else if (fmt == KvDiskFormat::Q4_0) {
        slots.k_q4 = d_slk; slots.v_q4 = d_slv;
        host.k_q4 = d_rk; host.v_q4 = d_rv;
    } else {
        CUDA_CHECK(cudaMalloc(&d_slks, (size_t) n_slots * (size_t) lay.half_scale_bytes));
        CUDA_CHECK(cudaMalloc(&d_slvs, (size_t) n_slots * (size_t) lay.half_scale_bytes));
        slots.k_q = reinterpret_cast<int8_t*>(d_slk); slots.v_q = reinterpret_cast<int8_t*>(d_slv);
        slots.k_scale = d_slks; slots.v_scale = d_slvs;
        host.k_q = reinterpret_cast<int8_t*>(d_rk); host.v_q = reinterpret_cast<int8_t*>(d_rv);
        host.k_scale = d_rks; host.v_scale = d_rvs;
    }

    // Request cells from blocks 0, 1, 2, 3 (on Q4_0 that's only 2 physical 4K pages!).
    const int32_t h_ids[4] = {0, 4, 8, 12};
    int32_t h_step[kStepCount] = {};
    h_step[kStepWidth] = 4;
    int32_t *d_ids = nullptr, *d_step = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ids, sizeof(h_ids)));
    CUDA_CHECK(cudaMalloc(&d_step, sizeof(h_step)));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_step, h_step, sizeof(h_step), cudaMemcpyHostToDevice));

    disk.reset_counters();
    kv_stream_resolve_disk(m, slots, host, disk.dev_for_layer(0), 0, d_ids, d_step, 1, 4, s, cs);
    CUDA_CHECK(cudaStreamSynchronize(cs));
    CHECK(!disk.has_error(), disk.last_error().c_str());

    const KvDiskCounters cnt = disk.counters();
    if (fmt == KvDiskFormat::Q4_0) {
        CHECK(cnt.disk_reads == 2 && cnt.bytes_read == 8192, "Q4_0 must coalesce blocks 0+1 and 2+3 into 2 page reads");
    } else {
        CHECK(cnt.disk_reads == 4 && cnt.bytes_read == 16384, "Int8/K8v5 must read 4 pages for 4 blocks");
    }

    std::vector<int32_t> h_pt(max_blocks);
    CUDA_CHECK(cudaMemcpy(h_pt.data(), m.page_table, (size_t) max_blocks * 4, cudaMemcpyDeviceToHost));
    for (int b = 0; b < 4; ++b) {
        const int sl = h_pt[b];
        CHECK(sl >= 0, "resolved block must be resident");
        std::vector<uint8_t> bk(lay.ring_k_bytes), bv(lay.ring_v_bytes);
        CUDA_CHECK(cudaMemcpy(bk.data(), d_slk + (size_t) sl * (size_t) lay.ring_k_bytes, lay.ring_k_bytes,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(bv.data(), d_slv + (size_t) sl * (size_t) lay.ring_v_bytes, lay.ring_v_bytes,
                              cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(bk.data(), ref_k.data() + (size_t) b * (size_t) lay.ring_k_bytes, lay.ring_k_bytes) == 0,
              "resolved K block mismatch");
        CHECK(std::memcmp(bv.data(), ref_v.data() + (size_t) b * (size_t) lay.ring_v_bytes, lay.ring_v_bytes) == 0,
              "resolved V block mismatch");
    }

    // Mid-page rewind check for Q4_0: rewind to block 3 (pos = 12) must restore blocks 2 & 3 into ring.
    if (fmt == KvDiskFormat::Q4_0) {
        bool rewound = false;
        CHECK(disk.prepare_decode_pos(12, s.page_size, rewound, err), err.c_str());
        CHECK(rewound && disk.flushed_blocks(0) == 2, "Q4_0 rewind to block 3 must align flushed_blocks to 2");
        CHECK(std::memcmp(h_rk + 2 * lay.ring_k_bytes, ref_k.data() + 2 * lay.ring_k_bytes, lay.ring_k_bytes) == 0,
              "Q4_0 mid-page rewind must restore even sibling block 2 K into ring");
        CHECK(std::memcmp(h_rv + 2 * lay.ring_v_bytes, ref_v.data() + 2 * lay.ring_v_bytes, lay.ring_v_bytes) == 0,
              "Q4_0 mid-page rewind must restore even sibling block 2 V into ring");
    }

    // Error latching via truncate_backing_for_test.
    CHECK(disk.truncate_backing_for_test(0, err), err.c_str());
    CHECK(!disk.stage_to_device(0, dst_stage, 2, cs, err), "read after truncate must fail");
    CHECK(disk.has_error(), "error must be latched after short read");

    cudaFree(d_ids); cudaFree(d_step);
    cudaFree(d_slk); cudaFree(d_slv);
    if (d_slks) cudaFree(d_slks);
    if (d_slvs) cudaFree(d_slvs);
    cudaFree(m.page_table); cudaFree(m.slot_block); cudaFree(m.slot_stamp);
    cudaFree(m.slot_ref); cudaFree(m.ctl); cudaFree(m.miss_block); cudaFree(m.miss_slot);
    cudaFree(d_sk); cudaFree(d_sv); cudaFree(d_dk); cudaFree(d_dv);
    if (d_sks) cudaFree(d_sks);
    if (d_svs) cudaFree(d_svs);
    if (d_dks) cudaFree(d_dks);
    if (d_dvs) cudaFree(d_dvs);
    cudaFreeHost(h_rk); cudaFreeHost(h_rv);
    if (h_rks) cudaFreeHost(h_rks);
    if (h_rvs) cudaFreeHost(h_rvs);
    cudaStreamDestroy(cs);
    disk.release();
    std::printf("  PASS %s\n", name);
}

}  // namespace

int main() {
    const std::string tmp_dir = (std::filesystem::temp_directory_path() / "basalt_kv_disk_fmt_test").string();
    std::filesystem::create_directories(tmp_dir);
    test_format(KvDiskFormat::Int8, "Int8", tmp_dir);
    test_format(KvDiskFormat::K8v5, "K8v5", tmp_dir);
    test_format(KvDiskFormat::Q4_0, "Q4_0", tmp_dir);
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("ALL kv_disk format tests PASSED\n");
    return 0;
}
