// One GPU, replay the receive, next send and reduction with a synthetic peer.
#define DS41_RING_TEST_CREDIT_HOOK
#include "ds41_gpu_direct_ring.hpp"
#include <cassert>
#include <cstdio>

using namespace ds41::comm;
using Op = GpuDirectRingOp;

#define CUDA_OK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); std::exit(1); } } while (0)

enum Case { Ready, Late, Stale, FaultBefore, FaultAfter, Compact, Narrow };
constexpr int N = 5120;

struct State {
    GpuDirectRingControl ctrl;
    GpuRingDevState ds;
    float src[N], peer[N], tx[N], out[N];
    Case test;
};

__global__ void finish_send(State* p) {
    const uint64_t seq = p->ds.gpu_seq_counter + 1;
    const unsigned i = ring_slot_index(seq, p->ds.initial_seq);
    if (p->test == Late) ds41_st_rel_sys_u64(&p->ctrl.slots[i].send_done_seq, seq - 3);
    if (p->test == FaultAfter) ds41_ring_latch_fault_sys_u32(&p->ctrl.fault, kRingStatusTransportFailed);
}

__global__ void produce(State* p) {
    const uint64_t seq = p->ds.gpu_seq_counter + 1;
    if (!ds41_ring_wait_send_credit_multi_cta_warp_device(&p->ctrl, &p->ds, seq, 4096)) return;
    for (unsigned j = blockIdx.x * 32 + threadIdx.x; j < N; j += gridDim.x * 32)
        p->tx[j] = p->src[j];
}

static cudaGraphExec_t capture(State* p, cudaStream_t s, unsigned threads) {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    CUDA_OK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    ds41_ring_wait_peer_flags_1thread_kernel<2><<<1, threads, 0, s>>>(
        &p->ctrl, sizeof(p->src), 4096, 0, &p->ds, p->src, sizeof(p->src), nullptr, 0, {});
    finish_send<<<1, 1, 0, s>>>(p);
    produce<<<8, 32, 0, s>>>(p);
    ds41_ring_signal_ready_kernel<<<1, 1, 0, s>>>(
        &p->ctrl, Op::ALLREDUCE_F32_1HOP, N, sizeof(float), kRingFlagDefault, &p->ds);
    ds41_ring_reduce4_f32_vec_kernel<2><<<8, 256, 0, s>>>(&p->ctrl, p->out, nullptr, N, 0, &p->ds);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaStreamEndCapture(s, &graph));
    CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_OK(cudaGraphDestroy(graph));
    return exec;
}

int main() {
    State* p = nullptr;
    cudaStream_t s{};
    CUDA_OK(cudaMalloc(&p, sizeof(State)));
    CUDA_OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    for (Case test : {Ready, Late, Stale, FaultBefore, FaultAfter, Compact, Narrow}) {
        const unsigned threads = test == Narrow ? 32 : 256;
        cudaGraphExec_t graph = capture(p, s, threads);
        for (unsigned step = 7; step <= 12; ++step) {
            State start{}, result[2]{};
            start.test = test;
            auto& ctrl = start.ctrl;
            auto& ds = start.ds;
            ctrl.world_size = 2;
            ctrl.self_rank = ds.self_rank = step & 1;
            ctrl.direct_mr_enabled = ds.direct_mr_enabled = 1;
            ctrl.initial_seq = ds.initial_seq = UINT64_MAX - 7;
            const uint64_t seq = ds.initial_seq + step;
            ds.direct_mr_credit_claim = ds.direct_mr_credit_seq =
                ctrl.gpu_seq_counter = ds.gpu_seq_counter = seq - 1;
            const unsigned cur = (step - 2) % 3, next = (step - 1) % 3;
            ds.p41a_compact_wait = test == Compact;
            const bool ar = test == Compact || (step & 1);
            ds.slot_op[cur] = unsigned(ar ? Op::ALLREDUCE_F32_1HOP : Op::ALLGATHER_BF16_1HOP);
            ctrl.slots[cur].peer_rx_flag[0][0].seq = seq - 1;
            ctrl.slots[next].send_done_seq = seq - (test == Late || test == Stale ? 6 : 3);
            ctrl.slots[next].gpu_ready_seq = seq - 3;
            if (test == FaultBefore) ctrl.fault = kRingStatusTransportFailed;
            if (test == Stale) ds.next_credit[next] = step - 3;
            ds.tx_buf[next] = reinterpret_cast<uint8_t*>(p->tx);
            ds.rx_buf[next][0] = reinterpret_cast<uint8_t*>(p->peer);
            for (int j = 0; j < N; ++j) {
                start.src[j] = float(j - 1000) / 17.f;
                start.peer[j] = float(int(step) - j) / 19.f;
                start.tx[j] = start.out[j] = -999.f;
            }
            const bool fail = test == Stale || test == FaultBefore || test == FaultAfter;
            for (int on = 0; on <= 1; ++on) {
                unsigned hits = 0;
                start.ds.next_credit_on = on;
                CUDA_OK(cudaMemcpyToSymbol(ds41_ring_test_credit_hits, &hits, sizeof(hits)));
                CUDA_OK(cudaMemcpy(p, &start, sizeof(State), cudaMemcpyHostToDevice));
                CUDA_OK(cudaDeviceSynchronize());
                CUDA_OK(cudaGraphLaunch(graph, s));
                CUDA_OK(cudaStreamSynchronize(s));
                CUDA_OK(cudaMemcpy(&result[on], p, sizeof(State), cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpyFromSymbol(&hits, ds41_ring_test_credit_hits, sizeof(hits)));
                const auto& r = result[on];
                assert(hits == unsigned(on && (test == Ready || test == FaultAfter)));
                assert(r.ds.next_credit[next] == (hits ? step : ds.next_credit[next]));
                assert(r.ctrl.fault == (test == Stale ? kRingStatusTimeout : fail ? kRingStatusTransportFailed : 0u));
                assert(bool(r.ds.fault_cached) == fail);
                assert(r.ds.gpu_seq_counter == seq - fail && r.ctrl.gpu_seq_counter == seq - fail);
                assert(r.ds.direct_mr_credit_seq == seq - fail);
                assert(r.ctrl.slots[next].gpu_ready_seq == seq - (fail ? 3 : 0));
                assert(!std::memcmp(r.tx, fail ? start.tx : start.src, sizeof(r.tx)));
                if (fail) assert(!std::memcmp(r.out, start.out, sizeof(r.out)));
                else assert(r.out[0] != start.out[0]);
            }
            assert(!std::memcmp(&result[0].ctrl, &result[1].ctrl, sizeof(start.ctrl)));
            assert(!std::memcmp(result[0].out, result[1].out, sizeof(start.out)));
        }
        CUDA_OK(cudaGraphExecDestroy(graph));
    }
    CUDA_OK(cudaStreamDestroy(s));
    CUDA_OK(cudaFree(p));
    std::puts("ring credit: 42 graph pairs passed");
}
