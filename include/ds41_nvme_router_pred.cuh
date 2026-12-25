#pragma once

// ============================================================================
// include/ds41_nvme_router_pred.cuh — GPU half of the next-layer expert predictor
//
// See `ds41_nvme_router_pred.hpp` for what it is for. Two launches per layer:
//   1. The router projection of layer L+1 on the normalized FFN input of layer L: the existing BINV router kernel
//      with the untouched gate weights, into a buffer of its own.
//   2. `pick_next_layer_cold` (1 CTA): top 6 of every row, value of every expert over the rows, experts that layer
//      L+1 has in RAM masked out, the best 1..6 into the lookahead line of the doorbell.
// With DS41_OFFLOAD_ROUTER_PRED_FIRST=2 the last CTA of the first launch does the second step itself.
// With DS41_OFFLOAD_ROUTER_PRED_REACH=2 the same two launches follow for layer L+2. They add to that line.
//
// Every value that changes from step to step is read on the device, so both launches may sit in a CUDA graph.
// ============================================================================

#include "ds41_nvme_router_pred.hpp"
#include "ds41_tp2_doorbell_abi.hpp"

#ifdef __CUDACC__

#include "ds41_decode_fused.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ds41::router_pred {

static_assert(kMaxCandidates <= ds41::tp2::kTp2DoorbellLookaheadMaxK, "A guess has to fit the hint in the doorbell");

// What a pick needs besides the scores. As the LAST object of the router kernel it is the pick itself.
struct Pick {
    const void*                    gate_bias;      // [384] of layer L+1
    const uint8_t* const*          hot_slot_ptrs;  // [384] of layer L+1, null = not in RAM
    const uint64_t*                d_req_seq;      // [1] request that layer L has just posted
    ds41::tp2::Tp2DoorbellAbi*     doorbell;
    const ds41::cold_shield::Rows* cold_shield;    // [1] (nullable) rows that layer L has cut do not vote
    uint32_t*                      arrive;         // [1] router CTAs that are done, 0 between two launches
    uint32_t                       bias_dtype, next_layer;
    int                            max_candidates;
    bool                           second;         // `next_layer` is L+2: keep the hint for L+1 and fill it up

    __device__ __forceinline__ void operator()(const float* raw_scores, int M, int tid, uint32_t* smem) const;
};

// THREADS threads of one CTA: each takes 384 / THREADS experts, or each warp one row at a time. FRESH: the scores were
// written by the same kernel, so they must not come from L1. No array on the stack: the router kernel may not have one.
template <int THREADS, bool FRESH>
__device__ __forceinline__ void pick_next_layer_cold(
    const Pick& p, const float* __restrict__ raw_scores, int M, int tid,
    uint32_t* __restrict__ sm_value, uint32_t* __restrict__ sm_best // [384], [kMaxCandidates] shared memory
) {
    constexpr int kWarps = kNumRoutedExperts / 32, kStep = THREADS / 32, kMine = kNumRoutedExperts / THREADS;
    static_assert(THREADS % 32 == 0 && kNumRoutedExperts % THREADS == 0 && THREADS >= static_cast<int>(kMaxCandidates));
    const int lane = tid & 31;
    #pragma unroll
    for (int i = 0; i < kMine; ++i) sm_value[tid + i * THREADS] = 0u;
    if (tid < static_cast<int>(kMaxCandidates)) sm_best[tid] = 0u;
    __syncthreads();

    const int shield_rows = p.cold_shield != nullptr ? p.cold_shield->rows : 0;
    const int shield_live = p.cold_shield != nullptr ? p.cold_shield->live : 0;
    for (int m = tid >> 5; m < M; m += kStep) {
        if (ds41::cold_shield::is_cut(m, shield_rows, shield_live)) continue;
        const float* row = raw_scores + static_cast<size_t>(m) * kNumRoutedExperts;
        float score[kWarps];
        #pragma unroll
        for (int t = 0; t < kWarps; ++t) {
            const int e = t * 32 + lane;
            score[t] = (FRESH ? ds41::decode_fused::detail::ld_cg_f32(row + e) : row[e]) +
                       ds41::decode_fused::detail::load_dense_elem(p.gate_bias, p.bias_dtype, e);
        }
        uint32_t used = 0u;
        for (int k = 0; k < kTopK; ++k) {
            float   best = -1e30f;
            int32_t id   = 1 << 29;
            #pragma unroll
            for (int t = 0; t < kWarps; ++t) {
                if ((used & (1u << t)) == 0u && ranks_before(score[t], t * 32 + lane, best, id)) {
                    best = score[t];
                    id   = t * 32 + lane;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   other    = __shfl_xor_sync(0xFFFFFFFFu, best, off);
                const int32_t other_id = __shfl_xor_sync(0xFFFFFFFFu, id, off);
                if (ranks_before(other, other_id, best, id)) {
                    best = other;
                    id   = other_id;
                }
            }
            if (id < kNumRoutedExperts && (id & 31) == lane) {
                used |= 1u << (id >> 5);
                atomicAdd(&sm_value[id], place_value(k));
            }
        }
    }
    __syncthreads();

    uint32_t key[kMine];
    #pragma unroll
    for (int i = 0; i < kMine; ++i) {
        const int e = tid + i * THREADS;
        key[i] = pack_key(sm_value[e], e);
        if (key[i] != 0u && ds41::tp2::abi_dev_ld_acquire_sys_ptr(p.hot_slot_ptrs + e) != nullptr) key[i] = 0u;
    }
    for (int c = 0; c < static_cast<int>(kMaxCandidates) && c < p.max_candidates; ++c) {
        #pragma unroll
        for (int i = 0; i < kMine; ++i) if (key[i] != 0u) atomicMax(&sm_best[c], key[i]);
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < kMine; ++i) if (sm_best[c] == key[i]) key[i] = 0u;
    }

    // Seqlock of one writer: odd while the fields change, even once they belong together.
    ds41::tp2::Tp2DoorbellAbi* const doorbell = p.doorbell;
    if (tid != 0 || sm_best[0] == 0u) return;
    if (ds41::tp2::abi_dev_ld_acquire_sys_u32(&doorbell->fault) != ds41::tp2::kTp2FaultNone) return;
    const uint64_t seq = ds41::tp2::abi_dev_ld_acquire_sys_u64(&doorbell->prefetch_seq);
    ds41::tp2::abi_dev_st_release_sys_u64(&doorbell->prefetch_seq, seq + 1ull);
    ds41::tp2::abi_dev_fence_acq_rel_sys();
    uint32_t next_layer = p.next_layer; // the hint holds the layer of its bitmap
    uint32_t count = 0u;
    if (p.second) {
        const bool same = doorbell->prefetch_after_seq == *p.d_req_seq && doorbell->prefetch_layer + 1u == next_layer;
        count = same ? doorbell->prefetch_count : 0u;
        for (uint32_t c = 0u; c < kMaxCandidates && sm_best[c] != 0u && count < static_cast<uint32_t>(p.max_candidates); ++c) {
            doorbell->prefetch_eids[count++] = key_eid(sm_best[c]) | ds41::tp2::kTp2DoorbellLookaheadLayer2;
        }
        if (!same) {
            for (uint32_t w = 0u; w < ds41::tp2::kTp2DoorbellBitmapWords; ++w) doorbell->prefetch_bm[w] = 0ull;
        }
        next_layer -= 1u;
    } else {
        for (uint32_t c = 0u; c < kMaxCandidates && sm_best[c] != 0u; ++c) {
            doorbell->prefetch_eids[c] = key_eid(sm_best[c]);
            ++count;
        }
        for (uint32_t w = 0u; w < ds41::tp2::kTp2DoorbellBitmapWords; ++w) {
            uint64_t bits = 0ull;
            for (uint32_t c = 0u; c < count; ++c) {
                const uint32_t eid = key_eid(sm_best[c]);
                if ((eid >> 6u) == w) bits |= 1ull << (eid & 63u);
            }
            doorbell->prefetch_bm[w] = bits;
        }
    }
    doorbell->prefetch_layer     = next_layer;
    doorbell->prefetch_count     = count;
    doorbell->prefetch_after_seq = *p.d_req_seq;
    ds41::tp2::abi_dev_st_release_sys_u64(&doorbell->prefetch_seq, seq + 2ull);
}

// In the last CTA of the router kernel: 128 threads, its shared memory is free by then.
__device__ __forceinline__ void Pick::operator()(const float* raw_scores, int M, int tid, uint32_t* smem) const {
    pick_next_layer_cold<128, true>(*this, raw_scores, M, tid, smem, smem + kNumRoutedExperts);
}

// As a kernel of its own, one CTA.
static __global__ void rt_nvme_predict_next_layer_cold_kernel(const float* __restrict__ raw_scores, int M, Pick pick) {
    __shared__ uint32_t sm_value[kNumRoutedExperts];
    __shared__ uint32_t sm_best[kMaxCandidates];
    pick_next_layer_cold<kNumRoutedExperts, false>(pick, raw_scores, M, static_cast<int>(threadIdx.x), sm_value, sm_best);
}

// `next_*` are those of layer L+1. The caller has posted the request of layer L on a stream that `stream` follows,
// and keeps `d_x_norm` and `*d_req_seq` as they are until both launches are done. With `second`, `next_*` are those of
// layer L+2, and the launches for L+1 come before on the same stream.
inline cudaError_t launch_nvme_predict_next_layer_cold(
    const __nv_bfloat16* d_x_norm,          // [M, 5120] normalized FFN input of layer L
    const __nv_bfloat16* next_gate_weight,  // [384, 5120]
    const void* next_gate_bias, uint32_t next_bias_dtype,
    const uint8_t* const* next_hot_slot_ptrs,
    const uint64_t* d_req_seq,
    ds41::tp2::Tp2DoorbellAbi* doorbell,
    float* d_raw,                           // [kRawBytes] scratch, zero before the first launch
    int next_layer, int M, int I_shared, uint32_t max_candidates, cudaStream_t stream,
    const ds41::cold_shield::Rows* d_cold_shield = nullptr,
    bool second = false,
    bool fused = false                      // the last CTA of the router kernel picks, no second launch
) {
    if (M < 1 || M > kMaxRows) return cudaErrorInvalidValue;
    const Pick pick{next_gate_bias, next_hot_slot_ptrs, d_req_seq, doorbell, d_cold_shield,
                    reinterpret_cast<uint32_t*>(d_raw + static_cast<size_t>(kMaxRows) * kNumRoutedExperts),
                    next_bias_dtype, static_cast<uint32_t>(next_layer), static_cast<int>(max_candidates), second};
    // No PDL: a dependent start would tie the kernel to whatever this stream ran before it.
    if (fused) {
        return ds41::decode_fused::launch_binv_router_only_gemv_p17e(
            d_x_norm, next_gate_weight, d_raw, M, I_shared, kHiddenSize, stream, /*pdl_override=*/0,
            /*one_wave_override=*/-1, /*m32_pdl=*/0u, pick);
    }
    const cudaError_t err = ds41::decode_fused::launch_binv_router_only_gemv_p17e(
        d_x_norm, next_gate_weight, d_raw, M, I_shared, kHiddenSize, stream, /*pdl_override=*/0);
    if (err != cudaSuccess) return err;
    rt_nvme_predict_next_layer_cold_kernel<<<1, kNumRoutedExperts, 0, stream>>>(d_raw, M, pick);
    return cudaPeekAtLastError();
}

} // namespace ds41::router_pred

#endif // __CUDACC__
