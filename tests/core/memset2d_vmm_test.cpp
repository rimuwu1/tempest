// cudaMemset2DAsync over VMM memory: a span inside one mapping and one across two are both cleared, the bytes between
// the rows stay, and no error is left behind. Needs a GPU with VMM; skips (77) without one.
#include "basalt/core/vmm.hpp"
#include "basalt/gpu/runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace vmm = basalt::core::vmm;

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0 || !vmm::supported()) {
        (void) cudaGetLastError();
        std::puts("no GPU with VMM: skipped");
        return 77;
    }
    const uint64_t g = vmm::granularity(), seg = (uint64_t{4} << 20) / g * g + g;
    auto* base = static_cast<uint8_t*>(vmm::reserve(2 * seg));
    if (base == nullptr) { std::puts("FAIL reserve"); return 1; }
    const auto h0 = vmm::map(base, seg), h1 = vmm::map(base + seg, seg);
    if (h0 == 0 || h1 == 0) { std::puts("FAIL map"); return 1; }
    int fails = 0;
    constexpr size_t kWidth = 512, kRows = 1024;
    for (const size_t pitch : {kWidth, 2 * kWidth})
        for (const bool across : {false, true}) {
            const size_t span = pitch * kRows;
            uint8_t* at = base + seg - (across ? span / 2 + 256 : span);
            bool ok = cudaMemset(base, 0xFF, seg) == cudaSuccess && cudaMemset(base + seg, 0xFF, seg) == cudaSuccess;
            ok = ok && cudaMemset2DAsync(at, pitch, 0, kWidth, kRows, nullptr) == cudaSuccess;
            ok = ok && cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess;
            std::vector<uint8_t> all(2 * seg);
            ok = ok && cudaMemcpy(all.data(), base, seg, cudaMemcpyDeviceToHost) == cudaSuccess &&
                 cudaMemcpy(all.data() + seg, base + seg, seg, cudaMemcpyDeviceToHost) == cudaSuccess;
            size_t wrong = 0;
            const size_t off = (size_t) (at - base);
            for (size_t i = 0; ok && i < all.size(); ++i) {
                const bool in = i >= off && i < off + span && (i - off) % pitch < kWidth;
                wrong += all[i] != (in ? 0x00 : 0xFF);
            }
            if (!ok || wrong != 0) {
                std::printf("FAIL pitch %zu %s: ", pitch, across ? "across two mappings" : "in one mapping");
                if (ok) std::printf("%zu bytes wrong\n", wrong);
                else std::puts("a call failed");
                ++fails;
            }
            (void) cudaGetLastError();
        }
    vmm::unmap(base, seg, h0);
    vmm::unmap(base + seg, seg, h1);
    vmm::release_range(base, 2 * seg);
    std::printf(fails == 0 ? "memset2d_vmm_test: ok\n" : "memset2d_vmm_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
