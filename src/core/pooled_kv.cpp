// src/core/pooled_kv.cpp - a session's per-position caches backed from a model's KV pool (pooled_kv.hpp).
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/vmm.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::core {

bool cells_copy(uint8_t* host, uint8_t* dev, size_t at, size_t n, size_t row, int64_t cs, bool to_host) {
    const auto one = [&](uint8_t* h, uint8_t* d, size_t k) {
        if (device_copy(to_host ? h : d, to_host ? d : h, k, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice) == cudaSuccess)
            return true;
        (void) cudaGetLastError();
        return false;
    };
    if (cs == 0) return one(host, dev + at, n);
    const auto addr = [&](size_t x) { return dev + (x / row) * (size_t) cs + x % row; };
    if (at % row != 0) {   // the rest of a cell
        const size_t k = std::min(n, row - at % row);
        if (!one(host, addr(at), k)) return false;
        host += k, at += k, n -= k;
    }
    if (size_t rows = n / row; rows > 0) {
        const auto copy2d = [&](uint8_t* h, uint8_t* d, size_t count) {
            const cudaError_t e = to_host ? cudaMemcpy2D(h, row, d, (size_t) cs, row, count, cudaMemcpyDeviceToHost)
                                          : cudaMemcpy2D(d, (size_t) cs, h, row, row, count, cudaMemcpyHostToDevice);
            return e == cudaSuccess;
        };
        // Chunk 2D copies so HIP/ROCm 2D height/extent limits (e.g. >16k rows or >128 MiB strided span) are never hit.
        constexpr size_t kMax2DRows = 4096;
        while (rows > 0) {
            const size_t step = std::min(rows, kMax2DRows);
            if (copy2d(host, addr(at), step)) {
                host += step * row, at += step * row, n -= step * row, rows -= step;
                continue;
            }
#if defined(BASALT_BACKEND_HIP)
            // ROCm 7.1 CLR rejects hipMemcpy2D when the 2D pitch*height span crosses a VMM granule boundary.
            // Drain the sticky error and split along VMM granules (single-row hipMemcpy handles straddling rows).
            (void) cudaGetLastError();
            const uint64_t gran = vmm::granularity();
            size_t rem_rows = step;
            while (rem_rows > 0) {
                uint8_t* d = addr(at);
                size_t chunk = 1;
                if (gran > 0 && (uint64_t) cs <= gran) {
                    const uint64_t rem_bytes = gran - (reinterpret_cast<uintptr_t>(d) % gran);
                    chunk = std::min(rem_rows, (size_t) (rem_bytes / (uint64_t) cs));
                }
                if (chunk > 1) {
                    if (!copy2d(host, d, chunk)) {
                        (void) cudaGetLastError();
                        return false;
                    }
                    host += chunk * row, at += chunk * row, n -= chunk * row, rem_rows -= chunk;
                } else {
                    if (!one(host, d, row)) return false;
                    host += row, at += row, n -= row, --rem_rows;
                }
            }
            rows -= step;
#else
            (void) cudaGetLastError();
            return false;
#endif
        }
    }
    return n == 0 || one(host, addr(at), n);
}

void* PooledKv::add(uint64_t per_cell, int64_t cells, std::string& err) {
    auto a = std::make_unique<ElasticArray>();
    if (!a->open(per_cell * (uint64_t) cells, err, 1)) return nullptr;
    void* p = a->data();
    arrays_.push_back(std::move(a));
    cell_.push_back(per_cell);
    fixed_.push_back(0);
    return p;
}

int64_t PooledKv::add_cells(const std::vector<uint64_t>& per_cell, int64_t cells, std::vector<void*>& at, std::string& err) {
    std::vector<uint64_t> off;
    uint64_t pos = 0;
    for (const uint64_t c : per_cell) {
        off.push_back(pos);
        pos += (c + 15) & ~(uint64_t) 15;
    }
    at.clear();
    if (pos == 0) return 0;
    uint8_t* base = static_cast<uint8_t*>(add(pos, cells, err));
    if (!base) return 0;
    if (stride_ == 0) stride_ = (int64_t) pos;
    for (const uint64_t o : off) at.push_back(base + o);
    return (int64_t) pos;
}

void* PooledKv::add_fixed(uint64_t bytes, std::string& err) {
    auto a = std::make_unique<ElasticArray>();
    if (!a->open(bytes, err, 1)) return nullptr;
    void* p = a->data();
    arrays_.push_back(std::move(a));
    cell_.push_back(0);
    fixed_.push_back(bytes);
    return p;
}

namespace {
// the bytes array i of a session backing `positions` positions maps
uint64_t want_bytes(uint64_t per_cell, uint64_t fixed, int64_t positions, uint64_t capacity) {
    return positions <= 0 ? 0 : per_cell > 0 ? std::min<uint64_t>((uint64_t) positions * per_cell, capacity) : fixed;
}
}  // namespace

bool PooledKv::back(int64_t positions, SharedKvPool& shared, void* stream, bool& refused, std::string& err, uint64_t keep_free) {
    refused = false;
    if (arrays_.empty() || positions <= backed_) return true;
    const std::lock_guard<std::mutex> lk(shared.mu);
    uint64_t grow = backed_ == 0 ? unmapped_ : 0;
    for (size_t i = 0; i < arrays_.size(); ++i) grow += arrays_[i]->growth(want_bytes(cell_[i], fixed_[i], positions, arrays_[i]->capacity()));
    if (!shared.pool.take(grow)) {
        refused = true;
        err = "the KV pool has no room for " + std::to_string((long long) positions) + " positions (" +
              std::to_string(shared.pool.free() >> 20) + " MiB free, " + std::to_string(grow >> 20) + " MiB needed)";
        return false;
    }
    bool ok = true;
    std::vector<uint64_t> before;
    for (const auto& a : arrays_) before.push_back(a->backed());
    for (size_t i = 0; i < arrays_.size() && ok; ++i)
        ok = arrays_[i]->ensure(want_bytes(cell_[i], fixed_[i], positions, arrays_[i]->capacity()), keep_free, err, stream);
    if (!ok) {   // the arrays that did map go back: trim() releases nothing past `backed_`, which stays
        uint64_t kept = 0;
        for (size_t i = 0; i < arrays_.size(); ++i) {
            if (arrays_[i]->backed() > before[i]) arrays_[i]->trim(before[i]);
            kept += arrays_[i]->backed() - before[i];
        }
        shared.pool.give(grow - kept);
        err = "the KV cells could not be mapped (" + err + ")";
        return false;
    }
    backed_ = positions;
    return true;
}

void PooledKv::trim(int64_t positions, SharedKvPool& shared) {
    if (arrays_.empty() || positions >= backed_) return;
    if (positions < 0) positions = 0;
    const std::lock_guard<std::mutex> lk(shared.mu);
    uint64_t freed = 0;
    for (size_t i = 0; i < arrays_.size(); ++i) {
        freed += arrays_[i]->trim_cow(want_bytes(cell_[i], fixed_[i], positions, arrays_[i]->capacity()),
                                      &shared.prefix_table);
    }
    shared.pool.give(freed + (positions == 0 ? unmapped_ : 0));
    backed_ = positions;
}

void* PooledKv::add_cow(uint64_t per_cell, int64_t cells, std::string& err, uint32_t step_granules) {
    auto a = std::make_unique<ElasticArray>();
    if (!a->open_cow(per_cell * (uint64_t) cells, err, step_granules)) return nullptr;
    void* p = a->data();
    arrays_.push_back(std::move(a));
    cell_.push_back(per_cell);
    fixed_.push_back(0);
    return p;
}

bool PooledKv::map_shared_prefix(size_t array_idx, uint64_t extent_idx, const PrefixExtentKey& key,
                                 SharedKvPool& shared, std::string& err) {
    if (array_idx >= arrays_.size()) { err = "map_shared_prefix: bad array index"; return false; }
    const std::lock_guard<std::mutex> lk(shared.mu);
    auto ext = shared.prefix_table.find(key);
    if (!ext) { err = "map_shared_prefix: prefix extent not found"; return false; }
    ElasticArray& a = *arrays_[array_idx];
    const uint64_t off = extent_idx * a.step();
    if (!a.map_shared(off, ext, err)) return false;
    if (cell_[array_idx] > 0) {
        const int64_t covered = (int64_t) ((off + ext->bytes) / cell_[array_idx]);
        if (covered > backed_) backed_ = covered;
    }
    return true;
}

bool PooledKv::share_prefix_extent(size_t array_idx, uint64_t extent_idx, const PrefixExtentKey& key,
                                   SharedKvPool& shared, std::string& err) {
    if (array_idx >= arrays_.size()) { err = "share_prefix_extent: bad array index"; return false; }
    const std::lock_guard<std::mutex> lk(shared.mu);
    ElasticArray& a = *arrays_[array_idx];
    return a.share_extent(extent_idx * a.step(), key, shared.prefix_table, err) != nullptr;
}

bool PooledKv::share_or_dedup_extent(size_t array_idx, uint64_t extent_idx, const PrefixExtentKey& key,
                                     SharedKvPool& shared, bool& deduplicated, std::string& err) {
    deduplicated = false;
    if (array_idx >= arrays_.size()) { err = "share_or_dedup_extent: bad array index"; return false; }
    const std::lock_guard<std::mutex> lk(shared.mu);
    ElasticArray& a = *arrays_[array_idx];
    const uint64_t off = extent_idx * a.step();
    if (a.is_shared(off, a.step())) return true;
    if (auto existing = shared.prefix_table.find(key)) {
        uint64_t freed = 0;
        if (!a.replace_with_shared(off, existing, freed, err)) return false;
        if (freed > 0) shared.pool.give(freed);
        deduplicated = freed > 0;
        return true;
    }
    return a.share_extent(off, key, shared.prefix_table, err) != nullptr;
}

bool PooledKv::cow_diverge(size_t array_idx, uint64_t byte_off, uint64_t byte_len, SharedKvPool& shared,
                           void* stream, std::string& err, uint64_t keep_free) {
    if (array_idx >= arrays_.size()) { err = "cow_diverge: bad array index"; return false; }
    const std::lock_guard<std::mutex> lk(shared.mu);
    ElasticArray& a = *arrays_[array_idx];
    const uint64_t need = a.shared_bytes_in_range(byte_off, byte_len);
    if (need == 0) return true;
    if (!shared.pool.take(need)) {
        err = "cow_diverge: pool has no room for CoW split";
        return false;
    }
    uint64_t newly = 0, released = 0;
    if (!a.ensure_writable(byte_off, byte_len, keep_free, &shared.prefix_table, newly, released, err, stream)) {
        shared.pool.give(need);
        return false;
    }
    if (newly < need) shared.pool.give(need - newly);
    else if (newly > need) (void) shared.pool.take(newly - need);
    if (released > 0) shared.pool.give(released);
    return true;
}

uint64_t PooledKv::backing() const {
    uint64_t n = 0;
    for (const auto& a : arrays_) n += a->backed();
    return n;
}

uint64_t PooledKv::cell_backing() const {
    uint64_t n = 0;
    for (size_t i = 0; i < arrays_.size(); ++i)
        if (cell_[i] > 0) n += arrays_[i]->backed();
    return n;
}

uint64_t PooledKv::fixed_bytes() const {
    uint64_t n = 0;
    for (uint64_t f : fixed_) n += f;
    return n;
}

uint64_t PooledKv::least_backing() const {
    uint64_t n = 0;
    for (size_t i = 0; i < arrays_.size(); ++i) n += arrays_[i]->growth(want_bytes(cell_[i], fixed_[i], 1, arrays_[i]->capacity())) + arrays_[i]->backed();
    return n + unmapped_;
}

uint64_t PooledKv::growth(int64_t positions) const {
    uint64_t n = backed_ == 0 && positions > 0 ? unmapped_ : 0;
    for (size_t i = 0; i < arrays_.size(); ++i) n += arrays_[i]->growth(want_bytes(cell_[i], fixed_[i], positions, arrays_[i]->capacity()));
    return n;
}

bool PooledKv::usable() const {
    for (const auto& a : arrays_)
        if (!a->usable()) return false;
    return true;
}

bool PooledKv::out_of_memory() const {
    for (const auto& a : arrays_)
        if (a->out_of_memory()) return true;
    return false;
}

uint64_t PooledKv::position_bytes() const {
    uint64_t n = 0;
    for (uint64_t c : cell_) n += c;
    return n;
}

}  // namespace basalt::core
