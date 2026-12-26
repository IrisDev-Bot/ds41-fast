// tests/test_grammar_redraw_gpu.cu - the masked draw behind a pass equals a mask inside the pass, bit for bit, on one GB10.
//
// A pass keeps the hidden state of each row with its four streams mixed (rt_capture_last_hidden_kernel). Where a JSON schema
// refuses the winner of a row, sample_rows_masked() draws again from that state. For 16 rows per pass, on the head shards of
// one, two, three and four ranks, greedy and at several temperatures, with equal rows in the head (exact ties):
//   1. the final norm of the stored state has the bits of the norm in the pass;
//   2. the free winner of a row, if its mask allows it, is the winner under the mask, with the same score bits;
//   3. any other row, drawn again among up to eight rows of the pass, gives the token and the score bits of the mask in the pass;
//   4. a row that is not finite or all zero is reported in both ways.
// That the 4-bit head gives the free winner of the dense head, ties included, is the subject of bench_lmhead_g16_2stage_gpu.
// Prints the time of a redraw at the end.
#include "../src/ds41_tp4_runtime.cu"

#include <random>

namespace ds41::runtime {
namespace {
#define REQUIRE(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
#define CU(e) REQUIRE((e) == cudaSuccess)
constexpr int H = kHiddenSize, M = 16, V = kVocabSize, kN = ds41::grammar::kMaxMaskedRows;
constexpr uint32_t kWords = ds41::grammar::vocab_words(V);

template <class T> T* dev(size_t n) { T* p = nullptr; CU(cudaMalloc(&p, n * sizeof(T))); CU(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> void put(T* d, const std::vector<T>& h) { CU(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> std::vector<T> get(const T* d, size_t n) { std::vector<T> h(n); CU(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

// Weights around zero from a hash. Token ids that are 7 modulo 1000 repeat token 7: ties across every shard.
__global__ void fill_head(__nv_bfloat16* w) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(V) * H) return;
    size_t gid = i / H;
    const size_t k = i % H;
    if (gid % 1000u == 7u) gid = 7u;
    uint64_t x = (gid * H + k + 1u) * 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    w[i] = __float2bfloat16((static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.02f);
}

struct Sampled { std::vector<double> score; std::vector<int32_t> id; };
struct Draw { // as in sample_rows_masked() and in the pass before it
    __nv_bfloat16 *h4 = dev<__nv_bfloat16>(size_t(M) * 4 * H), *x = dev<__nv_bfloat16>(size_t(M) * H);
    float *mix = dev<float>(M * 4), *temps = dev<float>(M), *logits = dev<float>(size_t(M) * V);
    uint64_t *seeds = dev<uint64_t>(M), *pos = dev<uint64_t>(M);
    uint32_t *masks = dev<uint32_t>(size_t(M) * kWords), *bad = dev<uint32_t>(M);
    uint8_t* active = dev<uint8_t>(M);
    double* score = dev<double>(M);
    int32_t* id = dev<int32_t>(M);
    void norm(const __nv_bfloat16* w, int n) {
        rt_mhc_pre_mix_rmsnorm_kernel<<<n, 256>>>(h4, mix, w, pack::DTYPE_BF16, x, n, H, kRmsNormEps);
        rt_row_fault_kernel<<<n, 256>>>(x, bad, n, H);
    }
    void head(const __nv_bfloat16* w, int rows, int n) {
        CU(launch_linear_dense<false, 0>(x, w, pack::DTYPE_BF16, logits, n, rows, H, 1.0f, nullptr, nullptr));
    }
    template <bool Masked> Sampled argmax(int rows, int offset, int n) {
        rt_lm_head_local_argmax_kernel<Masked><<<n, 256>>>(logits, seeds, pos, temps, score, id, n, rows, offset,
                                                           Masked ? masks : nullptr, Masked ? active : nullptr, Masked ? int(kWords) : 0);
        CU(cudaGetLastError());
        return {get(score, n), get(id, n)};
    }
};
bool same_bits(double a, double b) { return std::memcmp(&a, &b, 8) == 0; }

int run() {
    std::mt19937_64 rng(20u);
    auto* w = dev<__nv_bfloat16>(size_t(V) * H);
    auto* norm_w = dev<__nv_bfloat16>(H);
    fill_head<<<static_cast<unsigned>((size_t(V) * H + 255u) / 256u), 256>>>(w);
    std::vector<__nv_bfloat16> nw(H);
    for (auto& v : nw) v = __float2bfloat16(0.5f + float(rng() % 1000u) * 1e-3f);
    put(norm_w, nw);
    auto* stored = dev<__nv_bfloat16>(size_t(M) * H);
    Draw pass, again;
    {
        std::vector<float> one(M * 4, 0.0f);
        for (int m = 0; m < M; ++m) one[size_t(m) * 4] = 1.0f;
        put(again.mix, one);
        put(again.active, std::vector<uint8_t>(M, 1u));
        put(pass.active, std::vector<uint8_t>(M, 1u));
    }
    long kept = 0, redrawn = 0, tied = 0, tie_moves = 0, broken = 0;
    std::normal_distribution<float> gauss;
    const int kRounds = 60;
    for (int round = 0; round < kRounds; ++round) {
        std::vector<__nv_bfloat16> h(size_t(M) * 4 * H);
        std::vector<float> mix(M * 4), temps(M);
        std::vector<uint64_t> seeds(M), pos(M);
        const float size = std::pow(10.0f, float(int(rng() % 5u)) - 2.0f);
        for (auto& v : h) v = __float2bfloat16(gauss(rng) * size);
        // A few rows point at the repeated token, so that the best score is a tie.
        const auto w7 = get(w + size_t(7) * H, H);
        for (int m = 0; m < M; ++m) {
            for (int s = 0; s < 4; ++s) mix[size_t(m) * 4 + s] = gauss(rng) * 0.5f + 0.25f;
            temps[m] = m % 3 == 0 ? 0.0f : m % 3 == 1 ? 1.0f : 0.3f + 0.1f * float(rng() % 10u);
            seeds[m] = rng();
            pos[m]   = rng() % 1000000u;
            if (m % 4 != 0) continue;
            const float sum = mix[size_t(m) * 4] + mix[size_t(m) * 4 + 1] + mix[size_t(m) * 4 + 2] + mix[size_t(m) * 4 + 3];
            for (int s = 0; s < 4; ++s) {
                for (int d = 0; d < H; ++d) {
                    auto& v = h[(size_t(m) * 4 + s) * H + d];
                    v = __float2bfloat16(__bfloat162float(v) * 0.05f + (sum > 0.0f ? 60.0f : -60.0f) * size * __bfloat162float(w7[d]));
                }
            }
        }
        if (round % 5 == 4) { // rows the pass must report
            for (int s = 0; s < 4; ++s) for (int d = 0; d < H; ++d) h[(size_t(5) * 4 + s) * H + d] = __float2bfloat16(0.0f);
            h[size_t(10) * 4 * H + 77] = __float2bfloat16(std::numeric_limits<float>::infinity());
        }
        put(pass.h4, h); put(pass.mix, mix); put(pass.temps, temps); put(pass.seeds, seeds); put(pass.pos, pos);
        rt_capture_last_hidden_kernel<<<dim3((H + 255) / 256, M), 256>>>(pass.h4, pass.mix, nullptr, stored, nullptr, M, M, H);
        pass.norm(norm_w, M);
        const auto bad = get(pass.bad, M);
        const auto x_pass = get(pass.x, size_t(M) * H);

        for (int world = 1; world <= 4; ++world) {
            for (int rank = 0; rank < world; ++rank) {
                if (world > 1 && rank != int(rng() % unsigned(world))) continue;
                const int base = (V / 32 / world) * 32; // whole words are enough here, the shipped shards are tested elsewhere
                const int offset = rank * base, rows = rank + 1 == world ? V - offset : base;
                const auto* shard = w + size_t(offset) * H;
                pass.head(shard, rows, M);
                const auto free = pass.argmax<false>(rows, offset, M);
                // Masks: dense, thin, single tokens, and for the ties all repeated tokens but the smaller ones.
                std::vector<uint32_t> masks(size_t(M) * kWords);
                for (int m = 0; m < M; ++m) {
                    uint32_t* mask = masks.data() + size_t(m) * kWords;
                    const int kind = int(rng() % 4u);
                    if (kind == 0) for (uint32_t i = 0; i < kWords; ++i) mask[i] = uint32_t(rng());
                    if (kind == 1) for (uint32_t i = 0; i < kWords; ++i) mask[i] = uint32_t(rng() & rng() & rng() & rng() & rng() & rng());
                    if (kind == 2) for (int k = 0; k < 3; ++k) { const int t = offset + int(rng() % unsigned(rows)); mask[t >> 5] |= 1u << (t & 31); }
                    if (kind == 3) {
                        const int first = offset + int(rng() % unsigned(rows));
                        for (int t = first; t < V; ++t) mask[t >> 5] |= 1u << (t & 31);
                    }
                }
                put(pass.masks, masks);
                const auto want = pass.argmax<true>(rows, offset, M);
                std::vector<int> refused;
                for (int m = 0; m < M; ++m) {
                    const bool finite = free.score[m] < 1e299;
                    const int32_t t = free.id[m];
                    if (finite && ds41::grammar::bit_allowed(masks.data() + size_t(m) * kWords, kWords, t)) {
                        REQUIRE(want.id[m] == t && same_bits(want.score[m], free.score[m]));
                        ++kept;
                        tied += temps[m] == 0.0f && t % 1000 == 7;
                    } else {
                        refused.push_back(m);
                        tie_moves += finite && t % 1000 == 7 && want.id[m] % 1000 == 7 && same_bits(want.score[m], free.score[m]);
                    }
                }
                std::shuffle(refused.begin(), refused.end(), rng);
                for (size_t off = 0; off < refused.size(); off += kN) {
                    const int n = int(std::min<size_t>(kN, refused.size() - off));
                    std::vector<float> t(n);
                    std::vector<uint64_t> s(n), p(n);
                    std::vector<uint32_t> k(size_t(n) * kWords);
                    for (int i = 0; i < n; ++i) {
                        const int m = refused[off + size_t(i)];
                        CU(cudaMemcpy(again.h4 + size_t(i) * 4 * H, stored + size_t(m) * H, H * 2, cudaMemcpyDeviceToDevice));
                        t[i] = temps[m]; s[i] = seeds[m]; p[i] = pos[m];
                        std::copy_n(masks.data() + size_t(m) * kWords, kWords, k.data() + size_t(i) * kWords);
                    }
                    put(again.temps, t); put(again.seeds, s); put(again.pos, p); put(again.masks, k);
                    again.norm(norm_w, n);
                    const auto x = get(again.x, size_t(n) * H);
                    const auto b = get(again.bad, n);
                    again.head(shard, rows, n);
                    const auto got = again.argmax<true>(rows, offset, n);
                    for (int i = 0; i < n; ++i) {
                        const int m = refused[off + size_t(i)];
                        REQUIRE(b[i] == bad[m]);
                        broken += b[i] != 0u;
                        REQUIRE(b[i] != 0u || std::memcmp(x.data() + size_t(i) * H, x_pass.data() + size_t(m) * H, H * 2) == 0);
                        REQUIRE(b[i] != 0u || (got.id[i] == want.id[m] && same_bits(got.score[i], want.score[m])));
                        ++redrawn;
                    }
                }
            }
        }
    }
    std::printf("rows whose free winner is allowed: %ld, the same token and score under the mask (%ld greedy ties)\n", kept, tied);
    std::printf("rows drawn again: %ld, the same as with the mask in the pass (%ld moved to an equal token, %ld reported)\n", redrawn, tie_moves, broken);
    REQUIRE(kept > 500 && redrawn > 500 && tied > 20 && tie_moves > 5 && broken > 20);

    for (int world = 1; world <= 4; ++world) {
        const int rows = V / world;
        std::printf("redraw on 1 of %d:", world);
        for (int n : {1, 2, 4, 8}) {
            std::vector<double> ms;
            for (int i = 0; i < 40; ++i) {
                CU(cudaDeviceSynchronize());
                const auto a = std::chrono::steady_clock::now();
                again.norm(norm_w, n);
                again.head(w, rows, n);
                rt_lm_head_local_argmax_kernel<true><<<n, 256>>>(again.logits, again.seeds, again.pos, again.temps, again.score, again.id,
                                                                 n, rows, 0, again.masks, again.active, int(kWords));
                CU(cudaDeviceSynchronize());
                ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
            }
            std::sort(ms.begin(), ms.end());
            std::printf("  %d rows %.2f ms", n, ms[ms.size() / 2]);
        }
        std::printf("\n");
    }
    std::printf("PASS test_grammar_redraw_gpu\n");
    return 0;
}
} // namespace
} // namespace ds41::runtime

int main() { return ds41::runtime::run(); }
