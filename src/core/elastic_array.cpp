// src/core/elastic_array.cpp - see elastic_array.hpp.
#include "basalt/core/elastic_array.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"

#include "basalt/gpu/runtime.hpp"

#include <algorithm>
#include <limits>

namespace basalt::core {

namespace {
// The new bytes are zero before any other stream can read them.
bool clear_extent(void* data, uint64_t bytes, bool& idle, cudaStream_t stream = nullptr) {
    const cudaError_t clear = cudaMemsetAsync(data, 0, bytes, stream);
    idle = cudaStreamSynchronize(stream) == cudaSuccess;
    return clear == cudaSuccess && idle;
}
}  // namespace

SharedPrefixTable::~SharedPrefixTable() {
    for (auto& [k, ext] : table_) {
        if (ext && ext->handle != 0) {
            const OnDevice on(ext->device);
            (void) vmm::release(ext->handle);
            ext->handle = 0;
        }
    }
    table_.clear();
}

std::shared_ptr<SharedPrefixExtent> SharedPrefixTable::find(const PrefixExtentKey& key) const {
    auto it = table_.find(key);
    return it != table_.end() ? it->second : nullptr;
}

std::shared_ptr<SharedPrefixExtent> SharedPrefixTable::insert(const PrefixExtentKey& key, unsigned long long handle,
                                                              uint64_t bytes, int device) {
    auto ext = std::make_shared<SharedPrefixExtent>();
    ext->key = key;
    ext->handle = handle;
    ext->bytes = bytes;
    ext->device = device;
    ext->refs = 1;
    ext->charged_to_pool = true;
    table_[key] = ext;
    return ext;
}

uint64_t SharedPrefixTable::release_ref(const std::shared_ptr<SharedPrefixExtent>& ext) {
    if (!ext) return 0;
    if (ext->refs > 0) --ext->refs;
    if (ext->refs > 0) return 0;
    const uint64_t freed = ext->charged_to_pool ? ext->bytes : 0;
    ext->charged_to_pool = false;
    if (ext->handle != 0) {
        const OnDevice on(ext->device);
        (void) vmm::release(ext->handle);
        ext->handle = 0;
    }
    table_.erase(ext->key);
    return freed;
}

ElasticArray::~ElasticArray() {
    if (!base_) return;
    const OnDevice on_device(device_);
    if (plain_) {
        cudaFree(base_);
        return;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return;
    for (const Extent& e : extents_) {
        if (e.shared) {
            (void) vmm::unmap_only(base_ + e.off, e.bytes);
        } else {
            (void) vmm::unmap(base_ + e.off, e.bytes, e.handle);
        }
    }
    vmm::release_range(base_, reserved_);
}

bool ElasticArray::open(uint64_t bytes, std::string& err, uint32_t step_granules) {
    if (bytes == 0) bytes = 1;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    if (vmm::supported()) {
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
        const uint64_t g = vmm::granularity();
        if (g > 0 && bytes <= kMax - (g - 1)) {
            const uint64_t mult = step_granules > 0 ? (uint64_t) step_granules : 1;
            const uint64_t step = g <= kMax / mult ? g * mult : g;
            const uint64_t res = (bytes + g - 1) / g * g;
            if (uint8_t* va = vmm::reserve(res); va != nullptr) {
                device_ = dev;
                gran_ = g;
                step_ = step;
                reserved_ = res;
                base_ = va;
                return true;
            }
        }
    }
    void* p = nullptr;
    if (cudaMalloc(&p, (size_t) bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "out of device memory for the array";
        return false;
    }
    bool idle = false;
    if (!clear_extent(p, bytes, idle)) {
        if (idle) cudaFree(p);
        (void) cudaGetLastError();
        err = "cannot initialize the array";
        return false;
    }
    device_ = dev;
    base_ = (uint8_t*) p;
    reserved_ = backed_ = bytes;
    plain_ = true;
    return true;
}

uint64_t ElasticArray::growth(uint64_t bytes) const {
    if (!base_ || plain_ || gran_ == 0 || step_ == 0 || bytes <= backed_ || bytes > reserved_) return 0;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t rounded = bytes <= kMax - (step_ - 1) ? (bytes + step_ - 1) / step_ * step_ : reserved_;
    const uint64_t target = std::min(reserved_, rounded);
    return target > backed_ ? target - backed_ : 0;
}

bool ElasticArray::ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream) {
    out_of_memory_ = false;
    if (unusable_) {
        err = "the array's backing is uncertain";
        return false;
    }
    if (bytes <= backed_) return true;
    if (bytes > reserved_) {
        err = "the array is full";
        return false;
    }
    const uint64_t n = growth(bytes);
    if (n == 0) return true;
    const OnDevice on_device(device_);
    const uint64_t want = backed_ + n;
    if (keep_free > 0) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!device_memory(-1, free_b, total_b, why)) {
            err = "cannot read the free device memory: " + why;
            return false;
        }
        if (keep_free > free_b || n > free_b - keep_free) {
            err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
            return false;
        }
    }
    if (cow_) {
        // CoW arrays map one step_-sized handle per extent so each extent can be shared or CoW-split independently.
        uint64_t mapped = 0;
        while (backed_ + mapped < want) {
            const uint64_t chunk = std::min<uint64_t>(step_, want - (backed_ + mapped));
            const unsigned long long h = vmm::map(base_ + backed_ + mapped, chunk, &out_of_memory_);
            if (!h) {
                unusable_ = !out_of_memory_;
                err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be mapped";
                return false;
            }
            bool idle = false;
            if (!clear_extent(base_ + backed_ + mapped, chunk, idle, (cudaStream_t) stream)) {
                if (!idle) extents_.push_back({backed_ + mapped, chunk, h});
                unusable_ = !idle || !vmm::unmap(base_ + backed_ + mapped, chunk, h);
                err = "cannot initialize the array's new backing";
                return false;
            }
            extents_.push_back({backed_ + mapped, chunk, h});
            mapped += chunk;
        }
        backed_ = want;
        return true;
    }
    const unsigned long long h = vmm::map(base_ + backed_, n, &out_of_memory_);
    if (!h) {   // any failure but a clean out-of-memory may leave the range mapped untracked
        unusable_ = !out_of_memory_;
        err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be mapped";
        return false;
    }
    bool idle = false;
    if (!clear_extent(base_ + backed_, n, idle, (cudaStream_t) stream)) {
        if (!idle) extents_.push_back({backed_, n, h});
        unusable_ = !idle || !vmm::unmap(base_ + backed_, n, h);
        err = "cannot initialize the array's new backing";
        return false;
    }
    extents_.push_back({backed_, n, h});
    backed_ = want;
    return true;
}

void ElasticArray::trim(uint64_t bytes) {
    (void) trim_cow(bytes, nullptr);
}

bool ElasticArray::open_cow(uint64_t bytes, std::string& err, uint32_t step_granules) {
    if (bytes == 0) bytes = 1;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    if (!vmm::cow_supported()) {
        err = "multi-mapped CoW VMM is not supported on this device";
        return false;
    }
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t g = vmm::cow_granularity();
    if (g == 0 || bytes > kMax - (g - 1)) {
        err = "invalid CoW VMM granularity or size";
        return false;
    }
    const uint64_t mult = step_granules > 0 ? (uint64_t) step_granules : 1;
    const uint64_t step = g <= kMax / mult ? g * mult : g;
    const uint64_t res = (bytes + step - 1) / step * step;
    uint8_t* va = vmm::reserve(res);
    if (va == nullptr) {
        err = "vmm::reserve failed for CoW array";
        return false;
    }
    device_ = dev;
    gran_ = g;
    step_ = step;
    reserved_ = res;
    base_ = va;
    cow_ = true;
    return true;
}

bool ElasticArray::map_shared(uint64_t off, const std::shared_ptr<SharedPrefixExtent>& ext, std::string& err) {
    if (!cow_ || unusable_ || !base_ || !ext || ext->handle == 0) {
        err = "map_shared: invalid CoW array or extent";
        return false;
    }
    if (off + ext->bytes > reserved_ || (gran_ > 0 && (off % gran_ != 0 || ext->bytes % gran_ != 0))) {
        err = "map_shared: unaligned or out-of-range extent";
        return false;
    }
    if (off != backed_) {
        err = "map_shared: extent offset must match current backed boundary";
        return false;
    }
    const OnDevice on_device(device_);
    if (!vmm::map_handle(base_ + off, ext->bytes, ext->handle)) {
        unusable_ = true;
        err = "map_shared: vmm::map_handle failed";
        return false;
    }
    ++ext->refs;
    extents_.push_back({off, ext->bytes, ext->handle, ext});
    backed_ = off + ext->bytes;
    return true;
}

std::shared_ptr<SharedPrefixExtent> ElasticArray::share_extent(uint64_t off, const PrefixExtentKey& key,
                                                               SharedPrefixTable& table, std::string& err) {
    for (Extent& e : extents_) {
        if (e.off == off) {
            if (e.shared) return e.shared;
            if (auto existing = table.find(key)) {
                err = "share_extent: key already registered";
                return nullptr;
            }
            auto ext = table.insert(key, e.handle, e.bytes, device_);
            e.shared = ext;
            return ext;
        }
    }
    err = "share_extent: extent offset not found";
    return nullptr;
}

bool ElasticArray::replace_with_shared(uint64_t off, const std::shared_ptr<SharedPrefixExtent>& ext,
                                       uint64_t& freed_private, std::string& err) {
    freed_private = 0;
    if (!cow_ || unusable_ || !base_ || !ext || ext->handle == 0) {
        err = "replace_with_shared: invalid CoW array or extent";
        return false;
    }
    for (Extent& e : extents_) {
        if (e.off != off) continue;
        if (e.shared) return e.shared == ext;
        if (e.bytes != ext->bytes) {
            err = "replace_with_shared: extent byte size mismatch";
            return false;
        }
        const OnDevice on_device(device_);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            unusable_ = true;
            err = "replace_with_shared: device sync failed";
            return false;
        }
        if (!vmm::unmap(base_ + e.off, e.bytes, e.handle)) {
            unusable_ = true;
            err = "replace_with_shared: unmap(private) failed";
            return false;
        }
        if (!vmm::map_handle(base_ + e.off, ext->bytes, ext->handle)) {
            unusable_ = true;
            err = "replace_with_shared: map_handle(shared) failed";
            return false;
        }
        ++ext->refs;
        freed_private = e.bytes;
        e.handle = ext->handle;
        e.shared = ext;
        return true;
    }
    err = "replace_with_shared: extent offset not found";
    return false;
}

bool ElasticArray::is_shared(uint64_t off, uint64_t bytes) const {
    const uint64_t end = off + bytes;
    for (const Extent& e : extents_) {
        if (e.shared && e.off < end && (e.off + e.bytes) > off) return true;
    }
    return false;
}

uint64_t ElasticArray::shared_bytes_in_range(uint64_t off, uint64_t bytes) const {
    const uint64_t end = off + bytes;
    uint64_t total = 0;
    for (const Extent& e : extents_) {
        if (e.shared && e.off < end && (e.off + e.bytes) > off) total += e.bytes;
    }
    return total;
}

bool ElasticArray::ensure_writable(uint64_t off, uint64_t bytes, uint64_t keep_free, SharedPrefixTable* table,
                                   uint64_t& newly_allocated, uint64_t& released_shared, std::string& err, void* stream) {
    newly_allocated = 0;
    released_shared = 0;
    if (unusable_ || !base_) {
        err = "ensure_writable: array is unusable";
        return false;
    }
    const uint64_t end = off + bytes;
    const OnDevice on_device(device_);
    for (Extent& e : extents_) {
        if (!e.shared || e.off >= end || (e.off + e.bytes) <= off) continue;
        if (keep_free > 0) {
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (!device_memory(-1, free_b, total_b, why) || keep_free > free_b || e.bytes > free_b - keep_free) {
                err = "ensure_writable: insufficient VRAM for CoW split";
                return false;
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            unusable_ = true;
            err = "ensure_writable: device sync failed";
            return false;
        }
        // Create private backing, stage old bytes into host or temp device buffer via a temporary VA alias, then swap.
        const unsigned long long priv = vmm::create(e.bytes);
        if (!priv) {
            err = "ensure_writable: vmm::create failed";
            return false;
        }
        uint8_t* tmp_va = vmm::reserve(e.bytes);
        if (!tmp_va) {
            (void) vmm::release(priv);
            err = "ensure_writable: vmm::reserve(tmp) failed";
            return false;
        }
        if (!vmm::map_handle(tmp_va, e.bytes, priv)) {
            (void) vmm::release_range(tmp_va, e.bytes);
            (void) vmm::release(priv);
            err = "ensure_writable: vmm::map_handle(tmp) failed";
            return false;
        }
        const cudaStream_t st = static_cast<cudaStream_t>(stream);
        const cudaError_t cp = cudaMemcpyAsync(tmp_va, base_ + e.off, (size_t) e.bytes, cudaMemcpyDeviceToDevice, st);
        const cudaError_t sy = (cp == cudaSuccess) ? cudaStreamSynchronize(st) : cp;
        (void) vmm::unmap_only(tmp_va, e.bytes);
        (void) vmm::release_range(tmp_va, e.bytes);
        if (sy != cudaSuccess) {
            (void) vmm::release(priv);
            err = std::string("ensure_writable: CoW D2D copy failed: ") + cudaGetErrorString(sy);
            return false;
        }
        if (!vmm::unmap_only(base_ + e.off, e.bytes)) {
            (void) vmm::release(priv);
            unusable_ = true;
            err = "ensure_writable: unmap_only(shared) failed";
            return false;
        }
        if (!vmm::map_handle(base_ + e.off, e.bytes, priv)) {
            (void) vmm::release(priv);
            unusable_ = true;
            err = "ensure_writable: map_handle(priv) failed";
            return false;
        }
        auto old_shared = std::move(e.shared);
        e.shared.reset();
        e.handle = priv;
        newly_allocated += e.bytes;
        if (table) released_shared += table->release_ref(old_shared);
        else if (old_shared && old_shared->refs > 0) --old_shared->refs;
    }
    return true;
}

uint64_t ElasticArray::trim_cow(uint64_t bytes, SharedPrefixTable* table) {
    if (unusable_ || plain_ || !base_ || extents_.empty() || extents_.back().off < bytes) return 0;
    const OnDevice on_device(device_);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        unusable_ = true;
        return 0;
    }
    uint64_t freed = 0;
    while (!extents_.empty() && extents_.back().off >= bytes) {
        const Extent& e = extents_.back();
        if (e.shared) {
            if (!vmm::unmap_only(base_ + e.off, e.bytes)) {
                unusable_ = true;
                break;
            }
            if (table) freed += table->release_ref(e.shared);
            else if (e.shared->refs > 0) --e.shared->refs;
        } else {
            if (!vmm::unmap(base_ + e.off, e.bytes, e.handle)) {
                unusable_ = true;
                break;
            }
            freed += e.bytes;
        }
        extents_.pop_back();
    }
    backed_ = std::min(backed_, extents_.empty() ? 0 : extents_.back().off + extents_.back().bytes);
    return freed;
}

uint64_t ElasticArray::private_backed() const {
    uint64_t n = 0;
    for (const Extent& e : extents_) {
        if (!e.shared) n += e.bytes;
    }
    return n;
}

}  // namespace basalt::core
