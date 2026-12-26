#pragma once
// GPU side of ds41_dense_one_copy.hpp: packed FP8 weights back to the raw bytes, and the comparison at the start.

#include "ds41_dense_one_copy.hpp"
#include "ds41_z2b_mxfp8.hpp"
#include "ds41_z2b_mxfp8_cuda.cuh"

#include <cuda_runtime.h>

namespace ds41::dense_one {

// The decoder of the check at the start (z2b_verify_roundtrip_gpu_kernel) with a store in place of the comparison. One
// block writes 8 rows, warp g one of the four groups of panels. `stride`: bytes from one row of `out` to the next.
__global__ __launch_bounds__(128) void unpack_kernel(z2b::Z2bView W, uint8_t* __restrict__ out, uint32_t stride) {
    using namespace z2b;
    __shared__ uint32_t sm_ring[kGroupsPerRowTile][kRingWords];
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u, r = lane >> 2u, t = lane & 3u;
    const uint32_t tile = blockIdx.x, P = W.K >> 6u, grp = tile * kGroupsPerRowTile + warp;
    const uint64_t pol  = ptx::evict_first_pol();
    uint32_t p0 = 0u, p1 = 0u;
    group_panels(P, warp, p0, p1);
    if (p0 >= p1) return;
    const uint32_t* const panels = W.panels + static_cast<size_t>(tile) * P * kPanelWords;
    dev::RingEscReader es;
    es.begin(sm_ring[warp], W.esc, __ldg(W.boff + grp), __ldg(W.boff + grp + 1u), lane, pol);
    uint32_t cur = 0u;
    uint8_t* const row = out + static_cast<size_t>(tile * 8u + r) * stride + 4u * t;
    const auto put = [&](uint32_t panel, const Words4& w) {
        uint32_t* const p = reinterpret_cast<uint32_t*>(row + panel * 64u);
        p[0] = w.x; p[4] = w.y; p[8] = w.z; p[12] = w.w;
    };
    for (uint32_t p = p0; p < p1; p += 2u) {
        dev::PanelPairRegs pr;
        pr.template load<true>(panels, p, p1, P, lane, pol);
        const bool two = p + 1u < p1;
        Words4 w0, w1;
        pr.decode(es, cur, two, W.t0, lane, pol, w0, w1);
        put(p, w0);
        if (two) put(p + 1u, w1);
    }
}

inline cudaError_t launch_unpack(const z2b::Z2bView& w, uint8_t* out, uint32_t stride, cudaStream_t stream) {
    if (!w.panels || !w.esc || !w.boff || !out || stride < w.K || (stride & 63u) != 0u ||
        (reinterpret_cast<uintptr_t>(out) & 63u) != 0u || !z2b::shape_ok(w.N, w.K, w.scale_mode) ||
        w.panel_layout != static_cast<uint32_t>(z2b::PanelLayout::WeftPairInterleaved)) {
        return cudaErrorInvalidValue;
    }
    unpack_kernel<<<w.N >> 3u, 128, 0, stream>>>(w, out, stride);
    return cudaPeekAtLastError();
}

// Adds the number of 16-byte words that differ. `b` has no gaps, `a` has `stride` words from one row to the next.
__global__ void count_differences_kernel(const uint4* a, uint32_t stride, const uint4* b, uint32_t row_words, uint32_t rows, uint32_t* count) {
    const uint64_t words = static_cast<uint64_t>(rows) * row_words;
    uint32_t n = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words;
         i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        const uint4 x = a[i / row_words * stride + i % row_words], y = b[i];
        n += ((x.x ^ y.x) | (x.y ^ y.y) | (x.z ^ y.z) | (x.w ^ y.w)) != 0u;
    }
    if (n != 0u) atomicAdd(count, n);
}

} // namespace ds41::dense_one
