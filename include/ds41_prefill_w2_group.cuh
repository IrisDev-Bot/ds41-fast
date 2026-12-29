#pragma once
// DS41_PREFILL_W2_GROUP: the kernels that build the map of ds41_prefill_w2_group.hpp from a CSR, and the one that brings
// the small activations of the shared expert into the new order. Included once by the runtime and by the GPU tests.

#include "ds41_prefill_w2_group.hpp"

namespace ds41::w2_group {

// The CSR of a layer: pair j of active expert i, j in [offs[i], offs[i + 1]).
struct Csr {
    const int32_t* offs   = nullptr;
    const int32_t* eids   = nullptr; // ascending expert IDs
    const int32_t* active = nullptr; // how many
    const int32_t* rows   = nullptr;
    const float*   rw     = nullptr;
    const uint8_t* slot   = nullptr;
};

// One block per active expert.
static __global__ void rt_w2_group_key_kernel(Csr c, Tables t) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= *c.active) return;
    const int lo = c.offs[i], hi = c.offs[i + 1], key = expert_key(hi - lo, c.eids[i]);
    for (int j = lo + static_cast<int>(threadIdx.x); j < hi; j += static_cast<int>(blockDim.x)) atomicMin(t.key + c.rows[j], key);
}

// Counting sort, stable: how many rows of each strip have which rarest expert, and the place of a row among them.
// One block of 256 threads per strip of a rank.
static __global__ void rt_w2_group_count_kernel(Layout l, Tables t) {
    constexpr int kWarps = kStrip / 32;
    __shared__ int cnt[kWarps][kNumRoutedExperts];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int strips = static_cast<int>(Tables::strips(static_cast<size_t>(l.own)));
    const int rank = static_cast<int>(blockIdx.x) / strips, i = (static_cast<int>(blockIdx.x) % strips) * kStrip + tid;
    for (int k = tid; k < kWarps * kNumRoutedExperts; k += kStrip) cnt[k / kNumRoutedExperts][k % kNumRoutedExperts] = 0;
    __syncthreads();
    const bool     on   = i < l.live(rank);
    const uint32_t live = __ballot_sync(0xffffffffu, on);
    int row = 0, e = 0;
    uint32_t same = 0u;
    if (on) {
        row  = l.old_row(rank, i);
        e    = key_expert(t.key[row]);
        same = __match_any_sync(live, e);
        if (lane == __ffs(same) - 1) cnt[warp][e] = __popc(same);
    }
    __syncthreads();
    if (on) {
        int at = __popc(same & ((1u << lane) - 1u));
        for (int w = 0; w < warp; ++w) at += cnt[w][e];
        t.order[row] = at;
    }
    int32_t* const hist = t.hist + static_cast<size_t>(blockIdx.x) * kNumRoutedExperts;
    for (int k = tid; k < kNumRoutedExperts; k += kStrip) {
        int n = 0;
        for (int w = 0; w < kWarps; ++w) n += cnt[w][k];
        hist[k] = n;
    }
}

// The counts become first places. One block per rank, one thread per expert.
static __global__ void rt_w2_group_scan_kernel(Csr c, Layout l, Tables t) {
    __shared__ int rows[kNumRoutedExperts], key[kNumRoutedExperts];
    const int e = static_cast<int>(threadIdx.x), strips = static_cast<int>(Tables::strips(static_cast<size_t>(l.own)));
    int32_t* const hist = t.hist + static_cast<size_t>(blockIdx.x) * strips * kNumRoutedExperts + e;
    int n = 0;
    for (int s = 0; s < strips; ++s) {
        const int v = hist[s * kNumRoutedExperts];
        hist[s * kNumRoutedExperts] = n;
        n += v;
    }
    rows[e] = n;
    key[e]  = kNoKey; // nobody has this expert, so rows[] is 0
    __syncthreads();
    if (e < *c.active) key[c.eids[e]] = expert_key(c.offs[e + 1] - c.offs[e], c.eids[e]);
    __syncthreads();
    int first = 0;
    for (int k = 0; k < kNumRoutedExperts; ++k) first += key[k] < key[e] ? rows[k] : 0;
    for (int s = 0; s < strips; ++s) hist[s * kNumRoutedExperts] += first;
}

// Same blocks as the count. `self`: the rank whose table for the reduce is wanted.
static __global__ void rt_w2_group_place_kernel(Layout l, Tables t, int self) {
    const int strips = static_cast<int>(Tables::strips(static_cast<size_t>(l.own)));
    const int rank = static_cast<int>(blockIdx.x) / strips;
    const int i = (static_cast<int>(blockIdx.x) % strips) * kStrip + static_cast<int>(threadIdx.x);
    if (i >= l.own) return;
    if (i >= l.live(rank)) { // padding keeps its place, and the reduce stores its zeros where it does without groups
        t.old_of[l.new_row(rank, i)] = -1;
        if (rank == self) t.own[i] = i;
        return;
    }
    const int row = l.old_row(rank, i);
    const int to  = t.order[row] + t.hist[static_cast<size_t>(blockIdx.x) * kNumRoutedExperts + key_expert(t.key[row])];
    const int now = l.new_row(rank, to);
    t.new_of[row] = now;
    t.old_of[now] = row;
    if (rank == self) t.own[to] = i;
}

// The pairs of an expert, group by group, in their old order within a group. One block per expert.
static __global__ void rt_w2_group_pairs_kernel(Csr c, Layout l, Tables t) {
    constexpr int kWarps = kStrip / 32;
    __shared__ int next[kMaxGroups], cnt[kWarps][kMaxGroups];
    const int e = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int active = *c.active, i = e < active ? e : active;
    const int lo = c.offs[i], hi = e < active ? c.offs[i + 1] : lo;
    if (tid < kMaxGroups) next[tid] = 0;
    __syncthreads();
    int mine[kMaxGroups]{};
    for (int j = lo + tid; j < hi; j += kStrip) ++mine[l.group(t.new_of[c.rows[j]])];
    for (int g = 0; g < l.n_to; ++g) if (mine[g] > 0) atomicAdd(next + g, mine[g]);
    __syncthreads();
    if (tid == 0) {
        int at = lo;
        for (int g = 0; g < l.n_to; ++g) {
            const int n = next[g];
            t.bounds[g * kNumRoutedExperts + e] = at;
            next[g] = at;
            at += n;
        }
        t.bounds[l.n_to * kNumRoutedExperts + e] = at;
    }
    __syncthreads();
    for (int from = lo; from < hi; from += kStrip) {
        const int  j  = from + tid;
        const bool on = j < hi;
        const int  row = on ? c.rows[j] : 0, now = on ? t.new_of[row] : 0, g = on ? l.group(now) : -1;
        int before = 0;
        for (int k = 0; k < l.n_to; ++k) {
            const uint32_t with = __ballot_sync(0xffffffffu, g == k);
            if (lane == 0) cnt[warp][k] = __popc(with);
            if (g == k) before = __popc(with & ((1u << lane) - 1u));
        }
        __syncthreads();
        if (on) {
            int at = next[g] + before;
            for (int w = 0; w < warp; ++w) at += cnt[w][g];
            t.row13[at] = row;
            t.row2[at]  = now;
            t.rw[at]    = c.rw[j];
            t.slot[at]  = c.slot[j];
        }
        __syncthreads();
        if (tid < l.n_to) {
            int n = 0;
            for (int w = 0; w < kWarps; ++w) n += cnt[w][tid];
            next[tid] += n;
        }
        __syncthreads();
    }
}

// The activations of the shared expert, `width` bytes and `width / 32` scales per row, in the new order.
static __global__ void rt_w2_group_shared_kernel(
    const int32_t* __restrict__ old_of, const uint8_t* __restrict__ fp8, const uint8_t* __restrict__ scale,
    uint8_t* __restrict__ to_fp8, uint8_t* __restrict__ to_scale, int places, int width
) {
    const int per_row = static_cast<int>(blockDim.x) / 8, words = width / 16, halves = width / 64;
    const int row = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x) / per_row;
    if (row >= places) return;
    const int old = old_of[row];
    if (old < 0) return; // padding: no launch reads it
    for (int k = static_cast<int>(threadIdx.x) % per_row; k < words; k += per_row) {
        reinterpret_cast<uint4*>(to_fp8)[static_cast<size_t>(row) * words + k] =
            reinterpret_cast<const uint4*>(fp8)[static_cast<size_t>(old) * words + k];
        if (k < halves) {
            reinterpret_cast<uint16_t*>(to_scale)[static_cast<size_t>(row) * halves + k] =
                reinterpret_cast<const uint16_t*>(scale)[static_cast<size_t>(old) * halves + k];
        }
    }
}

inline cudaError_t launch_map(const Csr& c, const Layout& l, const Tables& t, int self, cudaStream_t stream) {
    const int strips = l.world * static_cast<int>(Tables::strips(static_cast<size_t>(l.own)));
    static_assert((kNoKey & 0xff) * 0x01010101 == kNoKey);
    if (const cudaError_t e = cudaMemsetAsync(t.key, kNoKey & 0xff, static_cast<size_t>(l.places()) * sizeof(int32_t), stream)) return e;
    rt_w2_group_key_kernel<<<kNumRoutedExperts, 256, 0, stream>>>(c, t);
    rt_w2_group_count_kernel<<<strips, kStrip, 0, stream>>>(l, t);
    rt_w2_group_scan_kernel<<<l.world, kNumRoutedExperts, 0, stream>>>(c, l, t);
    rt_w2_group_place_kernel<<<strips, kStrip, 0, stream>>>(l, t, self);
    rt_w2_group_pairs_kernel<<<kNumRoutedExperts, kStrip, 0, stream>>>(c, l, t);
    return cudaGetLastError();
}

inline cudaError_t launch_shared_rows(const Layout& l, const Tables& t, const uint8_t* fp8, const uint8_t* scale,
                                      uint8_t* to_fp8, uint8_t* to_scale, int width, cudaStream_t stream) {
    if (width % 64 != 0) return cudaErrorInvalidValue;
    rt_w2_group_shared_kernel<<<(l.places() + 7) / 8, 256, 0, stream>>>(t.old_of, fp8, scale, to_fp8, to_scale, l.places(), width);
    return cudaGetLastError();
}

} // namespace ds41::w2_group
