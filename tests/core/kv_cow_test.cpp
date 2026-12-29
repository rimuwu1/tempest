// tests/core/kv_cow_test.cpp - verifies multi-mapped Copy-on-Write shared-prefix KV on PooledKv + ElasticArray.
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/gpu/runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::core;

int main() {
    if (!vmm::cow_supported()) {
        std::printf("SKIP: vmm::cow_supported() is false on this device\n");
        return 77;
    }
    const uint64_t g = vmm::cow_granularity();
    constexpr uint64_t kExtents = 8;
    const uint64_t prefix_bytes = kExtents * g;
    const uint64_t cell_bytes = 4096;
    const int64_t total_cells = (int64_t) ((prefix_bytes + 4 * g) / cell_bytes);

    SharedKvPool shared;
    shared.pool.set_budget(16 * g);   // 16 extents max: 4 x 8-extent copies would OOM!

    std::string err;
    PooledKv sess[4];
    uint8_t* ptrs[4]{};
    for (int s = 0; s < 4; ++s) {
        ptrs[s] = static_cast<uint8_t*>(sess[s].add_cow(cell_bytes, total_cells, err, 1));
        if (!ptrs[s]) {
            std::printf("FAIL add_cow sess %d: %s\n", s, err.c_str());
            return 1;
        }
    }

    // Session 0 backs the 8-extent prefix privately, fills recognizable bytes, then promotes to shared.
    const int64_t prefix_cells = (int64_t) (prefix_bytes / cell_bytes);
    bool refused = false;
    if (!sess[0].back(prefix_cells, shared, nullptr, refused, err)) {
        std::printf("FAIL sess[0].back: %s\n", err.c_str());
        return 2;
    }
    if (shared.pool.taken() != prefix_bytes) {
        std::printf("FAIL expected pool.taken=%llu after sess[0], got %llu\n",
                    (unsigned long long) prefix_bytes, (unsigned long long) shared.pool.taken());
        return 3;
    }
    for (uint64_t e = 0; e < kExtents; ++e) {
        if (cudaMemset(ptrs[0] + e * g, (int) (0x20 + e), (size_t) g) != cudaSuccess) {
            std::printf("FAIL memset extent %llu\n", (unsigned long long) e);
            return 4;
        }
        PrefixExtentKey key{0xABCDULL, 0x12345678ULL, e};
        if (!sess[0].share_prefix_extent(0, e, key, shared, err)) {
            std::printf("FAIL share_prefix_extent %llu: %s\n", (unsigned long long) e, err.c_str());
            return 5;
        }
    }

    // Sessions 1, 2, 3 map the exact same 8 shared prefix extents -> pool.taken() stays 1x!
    for (int s = 1; s < 4; ++s) {
        for (uint64_t e = 0; e < kExtents; ++e) {
            PrefixExtentKey key{0xABCDULL, 0x12345678ULL, e};
            if (!sess[s].map_shared_prefix(0, e, key, shared, err)) {
                std::printf("FAIL map_shared_prefix s=%d e=%llu: %s\n", s, (unsigned long long) e, err.c_str());
                return 6;
            }
        }
    }
    if (shared.pool.taken() != prefix_bytes) {
        std::printf("FAIL expected 1x shared prefix (%llu B), got %llu B\n",
                    (unsigned long long) prefix_bytes, (unsigned long long) shared.pool.taken());
        return 7;
    }
    std::printf("OK 4-session shared prefix: pool.taken = %llu MiB (1x, saved 3x)\n",
                (unsigned long long) (shared.pool.taken() >> 20));

    // CoW diverge session 1 on extent 3: pool grows by exactly 1 extent (+g), others stay untouched!
    if (!sess[1].cow_diverge(0, 3 * g, 64, shared, nullptr, err)) {
        std::printf("FAIL cow_diverge sess[1]: %s\n", err.c_str());
        return 8;
    }
    if (shared.pool.taken() != prefix_bytes + g) {
        std::printf("FAIL expected pool.taken=%llu after CoW split, got %llu\n",
                    (unsigned long long) (prefix_bytes + g), (unsigned long long) shared.pool.taken());
        return 9;
    }
    uint8_t marker = 0x99;
    if (cudaMemcpy(ptrs[1] + 3 * g + 128, &marker, 1, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("FAIL write marker\n");
        return 10;
    }
    uint8_t vals[4]{};
    for (int s = 0; s < 4; ++s) {
        if (cudaMemcpy(&vals[s], ptrs[s] + 3 * g + 128, 1, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::printf("FAIL readback s=%d\n", s);
            return 11;
        }
    }
    if (vals[0] != 0x23 || vals[1] != 0x99 || vals[2] != 0x23 || vals[3] != 0x23) {
        std::printf("FAIL CoW isolation: got %02x %02x %02x %02x (expect 23 99 23 23)\n",
                    vals[0], vals[1], vals[2], vals[3]);
        return 12;
    }
    std::printf("OK CoW isolation: sess1=0x%02x, sess0/2/3=0x%02x, pool.taken=%llu MiB\n",
                vals[1], vals[0], (unsigned long long) (shared.pool.taken() >> 20));

    // Trim all 4 sessions -> pool.taken() must return to EXACTLY 0!
    for (int s = 0; s < 4; ++s) sess[s].trim(0, shared);
    if (shared.pool.taken() != 0 || shared.prefix_table.size() != 0) {
        std::printf("FAIL leak on trim(0): pool.taken=%llu table=%zu\n",
                    (unsigned long long) shared.pool.taken(), shared.prefix_table.size());
        return 13;
    }
    std::printf("OK cleanup: pool.taken=0, prefix_table.size=0\n");
    return 0;
}
