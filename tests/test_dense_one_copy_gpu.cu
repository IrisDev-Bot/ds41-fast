// tests/test_dense_one_copy_gpu.cu: the packed dense matrices for prefill (DS41_DENSE_ONE_COPY) on one GB10
//
//   test_dense_one_copy_gpu --weights dense8.bin [--copies 8]
//
//   unpack   every byte of a matrix that is packed and unpacked again, without gaps and with a longer row (one half of
//            wo_b next to the other). Nothing outside of the rows changes.
//   rows     the packed kernels of a decode step against the kernels that a prompt of up to 48 rows takes. They must give
//            the same bytes, or such a prompt may not use them.
//
// Both with the whole matrices of one node and with the half that each of two nodes reads.
// dense8.bin holds, layer after layer, wq_b, wo_a, wo_b and shared W2, weights then scales, in the shape of one node.
// The launchers are the shipped ones: the test compiles the part of the runtime that has them.
// Exit code: 0 all bytes equal, 1 a difference, 2 a CUDA error, 3 no weights.
#define DS41_TP4_RUNTIME_LINEAR_ONLY
#include "../src/ds41_tp4_runtime.cu"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace ds41::runtime::one_copy_test {
namespace one = ds41::dense_one;
namespace z2b = ds41::z2b;

#define GPU(...) do { const cudaError_t e_ = (__VA_ARGS__); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA failure at line %d: %s\n", __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

using BF    = __nv_bfloat16;
using Bytes = std::vector<uint8_t>;
constexpr int H = kHiddenSize, Q = kQLoraRank, OR = kOLoraRank, GK = 4096, MaxM = 48;
constexpr int kRows[] = {1, 2, 3, 8, 9, 16, 17, 25, 32, 33, 48};
cudaStream_t s{};
int bad = 0;

template <class T> struct Buf {
    T* p{}; size_t n;
    explicit Buf(size_t c) : n(c) { GPU(cudaMalloc(&p, n * sizeof(T))); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
};

// Random activations: E4M3 without NaN, block scales over nine powers of two.
__global__ void fill(uint8_t* p, size_t n, unsigned seed, bool scales) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        unsigned x = unsigned(i) * 0x9e3779b9u + seed;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        p[i] = scales ? uint8_t(119 + x % 9) : uint8_t((x & 128) | ((x >> 8) % 127));
    }
}

struct Matrix {
    int rows, cols;
    Bytes hw, hs;
    Buf<uint8_t> w, sw;
    z2b::Z2bDeviceTensor z{};
    Matrix(int r, int c) : rows(r), cols(c), hw(size_t(r) * c), hs(hw.size() / 1024), w(hw.size()), sw(hs.size()) {}
    ~Matrix() { z2b::free_z2b_tensor(z); }
    void read(FILE* f) {
        if (std::fread(hw.data(), 1, hw.size(), f) != hw.size() || std::fread(hs.data(), 1, hs.size(), f) != hs.size()) {
            std::fprintf(stderr, "short weights file\n"); std::exit(3);
        }
        place();
    }
    void cut(const Matrix& from, int row, int col) {
        for (int r = 0; r < rows; ++r) std::memcpy(&hw[size_t(r) * cols], &from.hw[size_t(row + r) * from.cols + col], cols);
        for (int r = 0; r < rows / 32; ++r) std::memcpy(&hs[size_t(r) * cols / 32], &from.hs[size_t(row / 32 + r) * from.cols / 32 + col / 32], cols / 32);
        place();
    }
    void place() {
        GPU(cudaMemcpy(w.p, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(sw.p, hs.data(), hs.size(), cudaMemcpyHostToDevice));
        z2b::free_z2b_tensor(z);
        z2b::Z2bBlob b;
        if (!z2b::encode_mxfp8(hw.data(), hs.data(), rows, cols, z2b::ScaleMode::Block32x32Raw8, z2b::Z2bEncodeOptions{}, b) || !b.compressed) {
            std::fprintf(stderr, "a matrix does not pack\n"); std::exit(3);
        }
        GPU(z2b::upload_z2b_tensor(b, z));
    }
    Fp8WeightView raw() const {
        Fp8WeightView v{};
        v.weight = w.p; v.scale = sw.p; v.rows = rows; v.cols = cols;
        return v;
    }
};

void unpack(const char* name, int copy, const Matrix& m) {
    for (const int gap : {0, 64, m.cols}) {
        const size_t stride = size_t(m.cols) + gap, bytes = stride * m.rows + 4096;
        Buf<uint8_t> out(bytes);
        GPU(cudaMemsetAsync(out.p, 0x5a, bytes, s));
        GPU(one::launch_unpack(m.z.view, out.p + 2048, uint32_t(stride), s));
        GPU(cudaStreamSynchronize(s));
        Bytes got(bytes);
        GPU(cudaMemcpy(got.data(), out.p, bytes, cudaMemcpyDeviceToHost));
        size_t wrong = 0, outside = 0;
        for (size_t i = 0; i < bytes; ++i) {
            const size_t at = i - 2048, r = at / stride, c = at % stride;
            const bool in = i >= 2048 && at < stride * m.rows && c < size_t(m.cols);
            wrong   += in && got[i] != m.hw[r * m.cols + c];
            outside += !in && got[i] != 0x5a;
        }
        if (wrong || outside) { ++bad; std::printf("[FAIL] unpack %s copy %d gap %d: %zu bytes differ, %zu outside\n", name, copy, gap, wrong, outside); }
    }
}

struct Out { void* p; size_t row; };
Bytes read(const std::vector<Out>& outs, int m) {
    GPU(cudaStreamSynchronize(s));
    Bytes all;
    for (const auto& o : outs) {
        const size_t at = all.size();
        all.resize(at + o.row * m);
        GPU(cudaMemcpy(all.data() + at, o.p, o.row * m, cudaMemcpyDeviceToHost));
    }
    return all;
}

struct Four { Matrix qb, oa, ob, w2; };

int compared = 0, refused = 0;

// `heads`: 64 on one node, 32 on each of two.
void rows(int layer, int heads, const Four& f) {
    static Buf<uint8_t> aq(size_t(MaxM) * Q), saq(aq.n / 32), ao(size_t(MaxM) * 8 * GK), sao(ao.n / 32), ab(size_t(MaxM) * 8 * OR), sab(ab.n / 32),
                        a2(size_t(MaxM) * kMoeInterSize), sa2(a2.n / 32), om(size_t(MaxM) * 8 * OR), som(om.n / 32);
    static Buf<BF> oq(size_t(MaxM) * 64 * kHeadDim), scratch(size_t(MaxM) * 8 * OR);
    static Buf<uint32_t> ctr(8 * OR / 32);
    static Buf<float> fo(size_t(MaxM) * H), freq(32);
    static Buf<int32_t> pos(MaxM);
    std::vector<int32_t> hp(MaxM);
    std::vector<float> hf(32);
    for (int i = 0; i < MaxM; ++i) hp[i] = 4711 + i;
    for (int i = 0; i < 32; ++i) hf[i] = float(std::pow(10000., -i / 32.));
    GPU(cudaMemcpy(pos.p, hp.data(), pos.n * 4, cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(freq.p, hf.data(), freq.n * 4, cudaMemcpyHostToDevice));
    GPU(cudaMemsetAsync(ctr.p, 0, ctr.n * 4, s));
    unsigned seed = 41u + 100u * unsigned(layer);
    for (auto* b : {&aq, &ao, &ab, &a2}) fill<<<256, 256, 0, s>>>(b->p, b->n, seed += 12, false);
    for (auto* b : {&saq, &sao, &sab, &sa2}) fill<<<256, 256, 0, s>>>(b->p, b->n, seed += 12, true);
    const int groups = heads / 8;
    for (const int m : kRows) {
        const auto compare = [&](const char* name, const std::vector<Out>& outs, auto prefill, auto packed) {
            for (const auto& o : outs) GPU(cudaMemsetAsync(o.p, 0x5a, o.row * m, s));
            GPU(prefill());
            const Bytes ref = read(outs, m);
            for (const auto& o : outs) GPU(cudaMemsetAsync(o.p, 0xa5, o.row * m, s));
            if (const cudaError_t e = packed(); e != cudaSuccess) {
                if (e != cudaErrorNotSupported) GPU(e);
                (void)cudaGetLastError();
                ++refused;
                return;
            }
            const Bytes got = read(outs, m);
            size_t d = 0;
            for (size_t i = 0; i < got.size(); ++i) d += got[i] != ref[i];
            ++compared;
            if (d) { ++bad; std::printf("[FAIL] %s, %d heads, layer %d, %d rows: %zu of %zu bytes differ from prefill\n", name, heads, layer, m, d, got.size()); }
        };
        const bool pdl = m <= 16;
        compare("wq_b", {{oq.p, size_t(heads) * kHeadDim * 2}},
            [&] { return ds41::prefill_attn_opt::launch_prefill_wq_b_rope_fused(aq.p, saq.p, f.qb.w.p, f.qb.sw.p, oq.p, pos.p, freq.p, m, heads * kHeadDim, Q, 0, s); },
            [&] { return z2b::launch_z2b_rope_bf16_decode<kHeadDim>(aq.p, saq.p, f.qb.z.view, oq.p, m, pos.p, freq.p, pdl, true, s); });
        compare("wo_a", {{om.p, size_t(groups) * OR}, {som.p, size_t(groups) * OR / 32}},
            [&] { return ds41::prefill_attn_opt::launch_prefill_wo_a_quant(ao.p, sao.p, f.oa.w.p, f.oa.sw.p, om.p, som.p, m, OR, GK, groups, groups * GK, GK, groups * OR, OR, 0, OR, s); },
            [&] { return z2b::launch_z2b_wo_a_fp8_decode(ao.p, sao.p, f.oa.z.view, scratch.p, ctr.p, om.p, som.p, m, OR, groups, pdl, s); });
        compare("wo_b", {{fo.p, size_t(H) * 4}},
            [&] { return launch_linear_fp8_prequant(ab.p, sab.p, f.ob.raw(), fo.p, false, m, H, groups * OR, 0, 0, s, 1, 0, 0, 0, 0, 0, nullptr, nullptr, false, true); },
            [&] { z2b::Z2bDecodeLaunchConfig cfg{}; cfg.enable_pdl = pdl; return z2b::launch_linear_z2b_mxfp8_decode(ab.p, sab.p, f.ob.z.view, fo.p, m, cfg, s); });
        compare("shared W2", {{fo.p, size_t(H) * 4}},
            [&] { return launch_linear_fp8_prequant(a2.p, sa2.p, f.w2.raw(), fo.p, false, m, H, f.w2.cols, 0, 0, s, 1, 0, 0, 0, 0, 0, nullptr, nullptr, false, true); },
            [&] { return z2b::launch_z2b_shared_w2_decode(a2.p, sa2.p, f.w2.z.view, fo.p, m, pdl, true, nullptr, nullptr, {}, s); });
    }
}

int run(int argc, char** argv) {
    const char* file = nullptr;
    int copies = 8;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string o = argv[i];
        if (o == "--weights") file = argv[i + 1]; else if (o == "--copies") copies = std::atoi(argv[i + 1]);
        else { std::fprintf(stderr, "unknown %s\n", o.c_str()); return 3; }
    }
    FILE* f = file ? std::fopen(file, "rb") : nullptr;
    if (!f) { std::fprintf(stderr, "--weights <dense8.bin>\n"); return 3; }
    GPU(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    Four whole{{64 * kHeadDim, Q}, {8 * OR, GK}, {H, 8 * OR}, {H, kMoeInterSize}};
    Four half{{32 * kHeadDim, Q}, {4 * OR, GK}, {H, 4 * OR}, {H, kMoeInterSize / 2}};
    for (int c = 0; c < copies; ++c) {
        for (Matrix* m : {&whole.qb, &whole.oa, &whole.ob, &whole.w2}) m->read(f);
        const int n = c & 1; // the half of node n
        half.qb.cut(whole.qb, n * half.qb.rows, 0);
        half.oa.cut(whole.oa, n * half.oa.rows, 0);
        half.ob.cut(whole.ob, 0, n * half.ob.cols);
        half.w2.cut(whole.w2, 0, n * half.w2.cols);
        for (const Four* x : {&whole, &half}) {
            unpack("wq_b", c, x->qb); unpack("wo_a", c, x->oa); unpack("wo_b", c, x->ob); unpack("shared W2", c, x->w2);
        }
        rows(c, 64, whole);
        rows(c, 32, half);
        std::printf("layer %d of %d done, %d differences so far\n", c + 1, copies, bad);
        std::fflush(stdout);
    }
    std::fclose(f);
    std::printf("%s: %d matrices unpacked in 3 ways, %d comparisons with the prefill kernels, %d refused\n", bad ? "FAIL" : "PASS", copies * 8, compared, refused);
    return bad ? 1 : 0;
}
} // namespace ds41::runtime::one_copy_test

int main(int argc, char** argv) { return ds41::runtime::one_copy_test::run(argc, argv); }
