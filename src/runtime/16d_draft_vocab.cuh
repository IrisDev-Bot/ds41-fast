// The rows of a smaller draft vocabulary side by side (DS41_DRAFT_VOCAB). Idea and policy: include/ds41_draft_vocab.hpp.
// One copy at start: tiles of the 4-bit plane, INT8 Markov rows and both row scales, in one block of memory. The draft
// kernels read it with the row count of the copy. tests/test_draft_vocab_gpu.cu checks and times them.
namespace dvoc {

namespace g16 = ds41::lmhead_g16;

using ds41::draft_vocab::Tables;

// One CTA per tile of the copy.
__global__ void dvoc_gather_kernel(
    const uint4* __restrict__ coarse, const uint4* __restrict__ mk_w, const float* __restrict__ mk_sc,
    const float* __restrict__ row_scale, const int32_t* __restrict__ row_ids, int D_mk,
    uint4* __restrict__ out_coarse, uint4* __restrict__ out_mk_w, float* __restrict__ out_mk_sc,
    float* __restrict__ out_row_scale
) {
    constexpr int UNITS = g16::kRowBytes / 16, PER_SUPER = UNITS / g16::kSupers; // the scale and 2 x 4 nibble words
    static_assert(PER_SUPER == 9 && g16::kRowBytes % 16 == 0);
    const int tile = blockIdx.x, threads = blockDim.x, mk_units = D_mk / 16;
    for (int i = threadIdx.x; i < g16::kTileRows * (UNITS + mk_units); i += threads) {
        const int c = i / (UNITS + mk_units), u = i % (UNITS + mk_units);
        const int row = tile * g16::kTileRows + c, id = row_ids[row];
        if (u < UNITS) {
            const int s = u / PER_SUPER, k = u % PER_SUPER;
            const auto at = [&](int lane_row) {
                const int off = k == 0 ? g16::tile_scale_offset(lane_row, s)
                                       : g16::tile_nibble_offset(lane_row, s, (k - 1) >> 2, (k - 1) & 3);
                return off / 16;
            };
            constexpr size_t TILE = g16::kTileBytes / 16;
            out_coarse[tile * TILE + at(c)] = coarse[(id / g16::kTileRows) * TILE + at(id % g16::kTileRows)];
        } else {
            out_mk_w[static_cast<size_t>(row) * mk_units + u - UNITS] = mk_w[static_cast<size_t>(id) * mk_units + u - UNITS];
            if (u == UNITS) {
                out_mk_sc[row]     = mk_sc[id];
                out_row_scale[row] = row_scale[id];
            }
        }
    }
}

// Allocates and fills `out`. The sources stay as they are.
inline cudaError_t build(
    Tables& out, const std::vector<int32_t>& rows, const uint8_t* coarse, const int8_t* mk_w, const float* mk_sc,
    const float* row_scale, int D_mk, cudaStream_t stream
) {
    const int n = static_cast<int>(rows.size());
    if (out.block != nullptr || n <= 0 || n % g16::kTileRows != 0 || D_mk < 16 || D_mk % 16 != 0 || !coarse || !mk_w ||
        !mk_sc || !row_scale) return cudaErrorInvalidValue;
    uint8_t* block = nullptr;
    cudaError_t st = cudaMalloc(&block, Tables::bytes(n, g16::kRowBytes, D_mk));
    if (st != cudaSuccess) return st;
    uint8_t* mk = block + static_cast<size_t>(n) * g16::kRowBytes;
    auto*    sc = reinterpret_cast<float*>(mk + static_cast<size_t>(n) * D_mk);
    auto*    ids = reinterpret_cast<int32_t*>(sc + 2 * static_cast<size_t>(n));
    st = cudaMemcpyAsync(ids, rows.data(), static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (st == cudaSuccess) {
        dvoc_gather_kernel<<<n / g16::kTileRows, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(coarse), reinterpret_cast<const uint4*>(mk_w), mk_sc, row_scale, ids, D_mk,
            reinterpret_cast<uint4*>(block), reinterpret_cast<uint4*>(mk), sc, sc + n);
        st = cudaGetLastError();
    }
    const cudaError_t done = cudaStreamSynchronize(stream); // `rows` may still be read, also after an error
    if (st == cudaSuccess) st = done;
    if (st != cudaSuccess) {
        (void)cudaFree(block);
        return st;
    }
    out = {block, block, reinterpret_cast<const int8_t*>(mk), sc, sc + n, ids, n};
    return cudaSuccess;
}

} // namespace dvoc
