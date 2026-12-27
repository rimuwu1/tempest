// tests/models/qwen4exp/kernels/hip_doorbell_graph_stress.cpp - the doorbell wake paths under a captured HIP graph and
// the bounded cross-block wait, on Windows HIP where a spin that outlives WDDM's TdrDelay takes the card down with it.
//
//     build/hip_doorbell_graph_stress
//
// (a) A graph captured once from signal_flag and wait_flag_ge on forked streams (the signal branch and the wait branch
//     run concurrently, so the wait genuinely spins for the doorbell), launched for 1,000 rapid rings.  Each ring
//     resets the mapped flag, launches the graph and waits for the stream: a wakeup the wait never observes leaves the
//     stream unfinished and is counted as a miss.  Zero misses required.
// (b) dec_moe_wait - the bounded dm_wait_kernel the Phase 1-3 fix lives in (dm_wait_done) - three ways, each required
//     to unblock the GPU in under 2 s: a normal wakeup (the host raises the doorbell to the ring), a
//     release_gpu_waits-style release (the host stores UINT32_MAX past every ring), and the bounded give-up (no signal:
//     the wait passes kDmWaitBoundNs, sets the sticky abort word and falls through).
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/wait_abort.hpp"

#include <basalt/gpu/runtime.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace K = basalt::kernels;
using Clock = std::chrono::steady_clock;

#define CK(x)                                                       \
    do {                                                            \
        cudaError_t e_ = (x);                                       \
        if (e_ != cudaSuccess) {                                    \
            std::printf("hip_doorbell_graph_stress: CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); \
            std::exit(1);                                           \
        }                                                           \
    } while (0)

namespace {
// true when the stream finished within `sec`; the elapsed ms land in `ms`
bool drained(cudaStream_t s, double sec, double* ms) {
    const auto t0 = Clock::now();
    while (cudaStreamQuery(s) == cudaErrorNotReady) {
        const double el = std::chrono::duration<double>(Clock::now() - t0).count();
        if (el > sec) {
            if (ms != nullptr) *ms = el * 1000.0;
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    if (ms != nullptr) *ms = std::chrono::duration<double>(Clock::now() - t0).count() * 1000.0;
    return true;
}
void store_flag(uint32_t* p, uint32_t v) {
    std::atomic_ref<uint32_t>(*p).store(v, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("hip_doorbell_graph_stress: no GPU device, skipped\n");
        return 77;
    }
    // ---- (a) 1,000 rapid rings through a captured signal/wait graph -------------------------------
    uint32_t* h_flag = nullptr;
    CK(cudaHostAlloc((void**) &h_flag, 64, cudaHostAllocMapped));
    *h_flag = 0;
    cudaEvent_t fork_ev, join_ev;
    CK(cudaEventCreateWithFlags(&fork_ev, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&join_ev, cudaEventDisableTiming));
    cudaStream_t sA, sB;
    CK(cudaStreamCreateWithFlags(&sA, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&sB, cudaStreamNonBlocking));
    CK(cudaStreamBeginCapture(sA, cudaStreamCaptureModeThreadLocal));
    CK(cudaEventRecord(fork_ev, sA));
    CK(cudaStreamWaitEvent(sB, fork_ev, 0));   // sB forks from the capture
    K::signal_flag(h_flag, 1, sB);             // the signal branch
    K::wait_flag_ge(h_flag, 1, sA);            // the wait branch, spinning for it
    CK(cudaEventRecord(join_ev, sB));
    CK(cudaStreamWaitEvent(sA, join_ev, 0));   // sA joins sB
    cudaGraph_t graph = nullptr;
    CK(cudaStreamEndCapture(sA, &graph));
    cudaGraphExec_t exec = nullptr;
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(graph));

    int misses = 0;
    const int rings = 1000;
    for (int r = 0; r < rings; ++r) {
        store_flag(h_flag, 0);
        CK(cudaGraphLaunch(exec, sA));
        double ms = 0;
        if (!drained(sA, 2.0, &ms)) ++misses;   // the wait never observed the doorbell
    }
    std::printf("hip_doorbell_graph_stress: (a) %d rings, %d missed wakeups (must be 0)\n", rings, misses);

    // ---- (b) dec_moe_wait: normal wakeup, host release, bounded give-up ---------------------------
    K::DmPlan* d_plan = nullptr;
    CK(cudaMalloc(&d_plan, sizeof(K::DmPlan)));
    CK(cudaMemset(d_plan, 0, sizeof(K::DmPlan)));
    const int32_t counts[4] = {0, 0, 0, 1};   // only the CPU tier: the wait spins on host_flag
    CK(cudaMemcpy(d_plan, counts, sizeof(counts), cudaMemcpyHostToDevice));
    uint32_t* h_words = nullptr;
    CK(cudaHostAlloc((void**) &h_words, 64, cudaHostAllocMapped));
    volatile uint32_t* peer_done = h_words;
    volatile uint32_t* host_flag = h_words + 16;
    cudaStream_t sW;
    CK(cudaStreamCreateWithFlags(&sW, cudaStreamNonBlocking));
    K::wait_abort_init();
    const bool has_word = K::wait_abort_device_word() != nullptr;

    int slow = 0;
    // (b1) normal wakeup: the host raises the doorbell to the ring while the kernel spins
    *host_flag = 0;
    K::dec_moe_wait(d_plan, peer_done, host_flag, 1, sW);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));   // let the kernel start spinning
    store_flag((uint32_t*) host_flag, 1);
    double ms1 = 0;
    if (!drained(sW, 2.0, &ms1)) ++slow;
    // (b2) release_gpu_waits style: the host stores UINT32_MAX past every ring
    *host_flag = 0;
    K::dec_moe_wait(d_plan, peer_done, host_flag, 1, sW);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    store_flag((uint32_t*) host_flag, UINT32_MAX);
    double ms2 = 0;
    if (!drained(sW, 2.0, &ms2)) ++slow;
    // (b3) bounded give-up: no signal; the wait passes its bound, sets the abort word and falls through
    K::wait_abort_clear();
    *host_flag = 0;
    K::dec_moe_wait(d_plan, peer_done, host_flag, 1, sW);
    double ms3 = 0;
    if (!drained(sW, 2.0, &ms3)) ++slow;
    const unsigned long long code = K::wait_abort_code();
    K::wait_abort_clear();
    std::printf("hip_doorbell_graph_stress: (b) wakeup %.1f ms, release %.1f ms, give-up %.1f ms (each < 2000 ms), "
                "%d over bound; abort code %s\n",
                ms1, ms2, ms3, slow, has_word ? (code != 0 ? "set" : "NOT SET") : "no word");
    const int bad = misses + slow + (has_word && code == 0 ? 1 : 0);
    return bad == 0 ? 0 : 1;
}