// include/basalt/core/elastic_array.hpp - a device array that reserves its whole address range up front and backs it with
// physical memory as it is used. The address never moves, so kernel arguments and captured graphs stay valid.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

/// Key identifying one immutable shared physical VMM extent of a prefix KV cache.
struct PrefixExtentKey {
    uint64_t model_identity = 0;
    uint64_t prefix_hash = 0;
    uint64_t extent_index = 0;
    bool operator<(const PrefixExtentKey& o) const {
        if (model_identity != o.model_identity) return model_identity < o.model_identity;
        if (prefix_hash != o.prefix_hash) return prefix_hash < o.prefix_hash;
        return extent_index < o.extent_index;
    }
};

/// Refcounted physical VMM allocation shared across concurrent live sessions.
struct SharedPrefixExtent {
    PrefixExtentKey key{};
    unsigned long long handle = 0;
    uint64_t bytes = 0;
    int device = -1;
    uint64_t refs = 0;
    bool charged_to_pool = false;
};

/// Pool-scoped registry of shared physical VMM prefix extents.
/// Caller holds the owning SharedKvPool::mu when mutating or reading.
class SharedPrefixTable {
public:
    ~SharedPrefixTable();
    std::shared_ptr<SharedPrefixExtent> find(const PrefixExtentKey& key) const;
    std::shared_ptr<SharedPrefixExtent> insert(const PrefixExtentKey& key, unsigned long long handle,
                                               uint64_t bytes, int device);
    /// Releases `ext`'s handle when `refs` drops to 0. Returns the physical bytes freed (for KvPool::give).
    uint64_t release_ref(const std::shared_ptr<SharedPrefixExtent>& ext);
    size_t size() const { return table_.size(); }

private:
    std::map<PrefixExtentKey, std::shared_ptr<SharedPrefixExtent>> table_;
};

class ElasticArray {
public:
    ElasticArray() = default;
    ~ElasticArray();
    ElasticArray(const ElasticArray&) = delete;
    ElasticArray& operator=(const ElasticArray&) = delete;

    /// Reserves `bytes` of address space; a grow maps whole steps of `step_granules` allocation granules. Without virtual
    /// memory management the whole array is allocated at once.
    bool open(uint64_t bytes, std::string& err, uint32_t step_granules = 4);
    /// Backs at least the first `bytes` bytes (rounded up to the allocation granularity; the new bytes are zeroed, on
    /// `stream`, which this waits for: null is the legacy stream, whose work queues behind whatever else runs on the card).
    /// False with `err` when the device has no memory for them with `keep_free` left; what was backed stays.
    bool ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream = nullptr);
    /// The device bytes ensure(bytes) would back beyond what is backed now (its rounding included); 0 when it backs nothing.
    uint64_t growth(uint64_t bytes) const;
    /// Gives back the whole allocations that lie past `bytes` (the device is synchronised first); the address range stays.
    /// Nothing is released when the device cannot be confirmed idle or the array's backing is uncertain.
    void trim(uint64_t bytes);
    /// Reserves `bytes` of address space for opt-in multi-mapped CoW sharing (uses vmm::cow_supported()/cow_granularity()).
    bool open_cow(uint64_t bytes, std::string& err, uint32_t step_granules = 1);
    /// Maps an existing shared physical prefix extent at `off` (aligned to step()).
    bool map_shared(uint64_t off, const std::shared_ptr<SharedPrefixExtent>& ext, std::string& err);
    /// Promotes a private extent at `off` into `shared` (or reuses an existing entry) and tracks it as shared.
    std::shared_ptr<SharedPrefixExtent> share_extent(uint64_t off, const PrefixExtentKey& key,
                                                     SharedPrefixTable& table, std::string& err);
    /// Replaces a private extent at `off` with an existing shared extent `ext`, freeing the private handle.
    bool replace_with_shared(uint64_t off, const std::shared_ptr<SharedPrefixExtent>& ext,
                             uint64_t& freed_private, std::string& err);
    /// Copy-on-Write: ensures every extent intersecting `[off, off + bytes)` is privately owned (allocates a private
    /// handle, copies the shared bytes D2D, unmaps the shared alias only on this array).
    /// Returns bytes newly allocated (for KvPool accounting), and sets `newly_allocated`.
    bool ensure_writable(uint64_t off, uint64_t bytes, uint64_t keep_free, SharedPrefixTable* table,
                         uint64_t& newly_allocated, uint64_t& released_shared, std::string& err, void* stream = nullptr);
    /// True if any extent intersecting `[off, off + bytes)` is currently shared.
    bool is_shared(uint64_t off, uint64_t bytes) const;
    /// Total bytes of shared extents intersecting `[off, off + bytes)` (used for pre-checking pool budget).
    uint64_t shared_bytes_in_range(uint64_t off, uint64_t bytes) const;
    /// Releases all extents (releasing shared refs via `table` when provided). Returns freed private+unreffed-shared bytes.
    uint64_t trim_cow(uint64_t bytes, SharedPrefixTable* table);
    /// Physical bytes mapped exclusively by this array (shared extents excluded).
    uint64_t private_backed() const;
    uint64_t step() const { return step_; }
    uint64_t granularity() const { return gran_; }
    bool is_cow() const { return cow_; }
    /// False once a new extent's map, clear or release could not be confirmed: the array is not grown or trimmed again.
    bool usable() const { return !unusable_; }
    /// The last ensure failed only because the device lacked the memory (nothing was mapped).
    bool out_of_memory() const { return out_of_memory_; }
    uint8_t* data() const { return base_; }
    uint64_t backed() const { return backed_; }
    uint64_t capacity() const { return reserved_; }

private:
    struct Extent {
        uint64_t off, bytes;
        unsigned long long handle;
        std::shared_ptr<SharedPrefixExtent> shared;   // non-null when aliased to a SharedPrefixExtent
    };
    uint8_t* base_ = nullptr;
    uint64_t reserved_ = 0, backed_ = 0, gran_ = 0, step_ = 0;
    int device_ = -1;
    bool unusable_ = false;   // a map, clear or release could not be confirmed: the range's backing is not known
    bool out_of_memory_ = false;
    bool plain_ = false;   // one cudaMalloc, no virtual memory
    bool cow_ = false;     // opened via open_cow()
    std::vector<Extent> extents_;
};

}  // namespace basalt::core
