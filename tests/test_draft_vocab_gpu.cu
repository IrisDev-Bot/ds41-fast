// make test-draft-vocab-gpu on one GB10. The smaller draft vocabulary (DS41_DRAFT_VOCAB) at the shard sizes of one and
// two nodes: the shipped copy, draft head and Markov rollout (src/runtime/16d_draft_vocab.cuh, 16c_dspark_head_g16.cuh,
// include/ds41_dspark_fast_body.cuh). Synthetic weights, no model needed, about 4 GB.
//
// The reference is the drafter over all rows with the scores of the dropped rows set to NaN, which both the selection
// and the rollout leave out. Must hold (exit 1):
//   copy      the scan of the copied plane gives every kept row the bits of the scan of the whole plane
//   head      after the refinement all logits of the kept rows have the bits of the reference
//   rollout   the best candidates of every step have the same ids and the same bits, the drafted tokens are the same, and
//             the mass of the rest differs by rounding only (another split of the sum over the CTAs)
//   control   with the ids left in the order of the copy the comparison must fail
// Then the time of head and rollout with a cold L2, all rows against the kept rows, order a b b a.
#include "ds41_tp4_runtime.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_block_verify_cuda.cuh"
#include "ds41_csa2_longctx.cuh"
#include "ds41_csa2_prefill_prune.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_c1_decode.hpp"
#include "ds41_conc_unify.hpp"
#include "ds41_prefill_cdfp16_gate.hpp"
#include "ds41_decode_stage_telemetry.hpp"
#include "ds41_decode_ar_overlap.hpp"
#include "ds41_dspark_body_opt.cuh"
#include "ds41_dspark_int8_head.cuh"
#include "ds41_cert_head_tc_cuda.cuh"
#include "ds41_numeric_guard.hpp"
#include "ds41_glp.hpp"
#include "kernels/ds41_glp.cu"
#include "ds41_hfd_fastweights_cuda.cuh"
#include "ds41_pb_cert_bv_cuda.cuh"
#include "ds41_router_l2_prefetch_cuda.cuh"
#include "ds41_pdl_fused_epilogue.cuh"
#include "ds41_dspark_fast_body.cuh"
#include "ds41_dspark_gumbel_1ag.cuh"
#include "ds41_c1_gpu_pipeline.cuh"
#include "ds41_predraft_compact.hpp"
#include "ds41_hybrid_toprace.hpp"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_sp_a2a_kernels.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_ced_w2_slotbuf.cuh"
#include "ds41_ced_w2_tiled.cuh"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_pp_profile.cuh"
#include "ds41_prefill_moe_tma.cuh"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w1w3_pipe.cuh"
#include "ds41_engram_dedup.hpp"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include "ds41_prefill_w2_resw2.cuh"
#include "ds41_prefill_w2_cdfp16_cuda.cuh"
#include "ds41_prefill_wob_canon4.cuh"
#include "ds41_prefill_superbatch.cuh"
#include "ds41_scratch_arena.hpp"
#include "ds41_sharded_reads.cuh"
#include "ds41_spec_fork_exact.hpp"
#include "ds41_vision_roce_bcast.hpp"
#include "ds41_wormhole_roce.cuh"
#include "ds41_z2b_runtime_bridge.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <math_constants.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "../src/runtime/01_device_primitives.cuh"
#include "../src/runtime/02_env_flags.cuh"
#include "../src/runtime/03_device_mem_mma.cuh"
#include "../src/runtime/04_prefill_wire_philox.cuh"
#include "../src/runtime/06_norm_rope_quant.cuh"
#include "../src/runtime/07_linear_mxfp8.cuh"
#include "../src/runtime/16_lm_head.cuh"
#include "../src/runtime/16b_lm_head_g16.cuh"
#include "../src/runtime/16c_dspark_head_g16.cuh"
#include "../src/runtime/16d_draft_vocab.cuh"

namespace dv = ds41::draft_vocab;
namespace g16 = ds41::lmhead_g16;
namespace p17 = ds41::dspark_p17f;
namespace gt8 = ds41::gumbel_top8;
using Cand = gt8::RankTop12LseCand;
using Out = gt8::DsparkTop8Out;

#define CUDA(call) do { const cudaError_t ec = (call); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(ec)); \
    std::exit(1); } } while (0)

constexpr int H = g16d::K, D = 256, kDepth = 5, kMaxRows = 20, kVocab = dv::kIds;
constexpr int kFlushU4 = 4 << 20; // 64 MiB
int g_bad = 0;

__device__ float noise(uint64_t stream, uint64_t a, uint32_t b) { // unit variance, sum of four uniforms
    const uint64_t u = ds41::cert_p17c::philox_bits52(stream, a, b);
    const int sum = static_cast<int>(u & 8191u) + static_cast<int>((u >> 13) & 8191u) +
                    static_cast<int>((u >> 26) & 8191u) + static_cast<int>((u >> 39) & 8191u);
    return (static_cast<float>(sum) / 8192.0f - 2.0f) * 1.7320508f;
}
__global__ void synth_kernel(__nv_bfloat16* out, int cols, float sd, uint64_t stream) { // one row per CTA
    for (int k = threadIdx.x; k < cols; k += blockDim.x) {
        out[static_cast<size_t>(blockIdx.x) * cols + k] = __float2bfloat16_rn(sd * noise(stream, blockIdx.x, k));
    }
}
__global__ void table_kernel(const __nv_bfloat16* w, int8_t* q, float* scale) { // INT8 rows, as the engine makes them
    __shared__ float sm_max;
    float m = 0.0f;
    if (threadIdx.x == 0) sm_max = 0.0f;
    __syncthreads();
    const __nv_bfloat16* row = w + static_cast<size_t>(blockIdx.x) * D;
    for (int k = threadIdx.x; k < D; k += blockDim.x) m = fmaxf(m, fabsf(__bfloat162float(row[k])));
    atomicMax(reinterpret_cast<int*>(&sm_max), __float_as_int(m)); // not negative: ordered as integers
    __syncthreads();
    const float s = sm_max > 0.0f ? sm_max / 127.0f : 1.0f;
    for (int k = threadIdx.x; k < D; k += blockDim.x) q[static_cast<size_t>(blockIdx.x) * D + k] = static_cast<int8_t>(__float2int_rn(__bfloat162float(row[k]) / s));
    if (threadIdx.x == 0) scale[blockIdx.x] = s;
}
// Scores of the rows that are not in `kept_row` become NaN.
__global__ void mask_kernel(float* y, const uint8_t* kept_row, int V, int rows) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < static_cast<size_t>(V) * rows; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        if (!kept_row[i % V]) y[i] = CUDART_NAN_F;
    }
}
__global__ void flush_l2_kernel(uint4* buf) { // the L2 then holds clean lines of something else
    uint32_t sum = 0u;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kFlushU4; i += gridDim.x * blockDim.x) sum += buf[i].x;
    if (sum == 0xFFFFFFFFu) buf[0].x = sum;
}
struct Inputs { int32_t prev[kMaxRows]; float temp[kMaxRows], top_p[kMaxRows], conf[kMaxRows]; uint64_t seed[kMaxRows], pos[kMaxRows]; };
__global__ void seed_y_kernel(const Out* root, Inputs* in) { // rt_dspark_seed_y_kernel of the engine
    in->prev[1] = root->fork_alt_id >= 0 ? root->fork_alt_id : root->primary_id;
    in->seed[1] = in->seed[0]; in->pos[1] = in->pos[0]; in->temp[1] = in->temp[0]; in->top_p[1] = in->top_p[0];
}

cudaStream_t S;
int g_sms = 48;
template <class T> T* dev(size_t n) {
    void* p = nullptr;
    CUDA(cudaMalloc(&p, n * sizeof(T)));
    CUDA(cudaMemset(p, 0, n * sizeof(T)));
    return static_cast<T*>(p);
}
template <class T> std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    CUDA(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
void sync() { CUDA(cudaPeekAtLastError()); CUDA(cudaStreamSynchronize(S)); }
void need(bool ok, const char* what) { if (!ok) { std::printf("FAIL %s\n", what); ++g_bad; } }

struct Shard {
    int rank, world, V, first, ctas;
    std::vector<int32_t> rows;
    dv::Tables small{};
    const __nv_bfloat16 *head, *embed;
    uint8_t *coarse, *kept_row;
    float *row_scale, *mk_sc;
    int8_t* mk_w;
    int32_t* cand = dev<int32_t>(g16d::dg::kCandBytes / 4);
    Cand *part = dev<Cand>(static_cast<size_t>(kMaxRows) * 64), *top = dev<Cand>(static_cast<size_t>(kDepth) * kMaxRows);
    Out* out = dev<Out>((kDepth + 1) * kMaxRows);
    Inputs *in = dev<Inputs>(1), h_in{};

    Shard(int r, int w, const __nv_bfloat16* all_head, const __nv_bfloat16* all_embed, const __nv_bfloat16* all_mk)
        : rank(r), world(w), V(kVocab / w), first(r * V), ctas(std::min(64, g_sms)), rows(dv::shard_rows(first, V)),
          head(all_head + static_cast<size_t>(first) * H), embed(all_embed) {
        coarse = dev<uint8_t>(static_cast<size_t>(V) * g16::kRowBytes);
        auto* residual = dev<uint8_t>(static_cast<size_t>(V) * g16::kRowBytes);
        auto *b1 = dev<float>(V), *b2 = dev<float>(V), *wn = dev<float>(V), *bd = dev<float>(V);
        auto* w8 = dev<int8_t>(static_cast<size_t>(V) * H);
        row_scale = dev<float>(V); mk_sc = dev<float>(V); mk_w = dev<int8_t>(static_cast<size_t>(V) * D);
        g16rt::g16_build_kernel<<<V, g16::kBlocks, 0, S>>>(head, coarse, residual, b1, b2);
        rt_cert_int8_build_kernel<<<V, 256, 0, S>>>(head, w8, row_scale, wn, bd, V, H);
        table_kernel<<<V, 256, 0, S>>>(all_mk + static_cast<size_t>(first) * D, mk_w, mk_sc);
        sync();
        for (void* p : {static_cast<void*>(residual), static_cast<void*>(b1), static_cast<void*>(b2), static_cast<void*>(wn), static_cast<void*>(bd), static_cast<void*>(w8)}) CUDA(cudaFree(p));
        CUDA(dvoc::build(small, rows, coarse, mk_w, mk_sc, row_scale, D, S));
        std::vector<uint8_t> k(static_cast<size_t>(V));
        for (const int32_t v : rows) k[static_cast<size_t>(v)] = 1;
        kept_row = dev<uint8_t>(V);
        CUDA(cudaMemcpy(kept_row, k.data(), k.size(), cudaMemcpyHostToDevice));
        CUDA(g16d::configure(V));
    }
    int rows_of(bool kept) const { return kept ? small.rows : V; }

    g16d::Head view(bool kept) const {
        g16d::Head h;
        h.coarse = kept ? small.coarse : coarse;
        h.bf16 = head;
        h.row_scale = kept ? small.row_scale : row_scale;
        h.row_ids = kept ? small.row_ids : nullptr;
        h.vocab_local = rows_of(kept);
        h.cand = cand;
        h.sms = g_sms;
        return h;
    }
    void scan(bool kept, const __nv_bfloat16* x, float* y, int m, int cap = -1) const { CUDA(g16d::launch(view(kept), x, y, m, S, cap)); }
    // All rows, but the dropped ones never enter the selection.
    void reference(const __nv_bfloat16* x, float* y, int m) const {
        scan(false, x, y, m, 0);
        mask_kernel<<<1024, 256, 0, S>>>(y, kept_row, V, m);
        const int cap = g16d::dg::refine_cap(m);
        g16d::g16d_select_kernel<int><<<m, 512, 0, S>>>(y, cand, cap, V);
        CUDA(g16d::launch_refine(view(false), reinterpret_cast<g16d::HeadBf16>(head), x, y, m, S, cap, V));
    }

    void draw(std::mt19937_64& rng) {
        const float temps[] = {0.0f, 0.3f, 0.6f, 1.0f, 1.0f, 1.3f}, top_ps[] = {1.0f, 0.95f, 0.8f};
        for (int b = 0; b < kMaxRows; ++b) {
            h_in.prev[b] = static_cast<int32_t>(rng() % kVocab); h_in.temp[b] = temps[rng() % 6]; h_in.top_p[b] = top_ps[rng() % 3];
            h_in.conf[b] = static_cast<float>(rng() % 1000) * 1e-3f; h_in.seed[b] = rng(); h_in.pos[b] = rng() % 320000;
        }
    }
    void upload() { CUDA(cudaMemcpyAsync(in, &h_in, sizeof(Inputs), cudaMemcpyHostToDevice, S)); }
    // The chain of the engine: each token is drafted from the one before. With two nodes this is one of them, alone.
    void rollout(bool kept, const float* y, int chats, int paired, bool map_ids = true) {
        const int k_local = gt8::asym_rank_k_local(rank, world), n = rows_of(kept);
        const p17::RowMap map{small.row_ids, first};
        gt8::Top8SwitchConfig cfg;
        for (int j = 0; j < kDepth; ++j) {
            const bool two = j > 0 && j <= paired;
            const int r = two ? 2 : chats;
            Cand* tj = top + j * kMaxRows;
            if (j == 1 && two) seed_y_kernel<<<1, 1, 0, S>>>(out, in);
            p17::launch_dspark_markov_asym_p17f_part(
                y, in->prev, embed, kVocab, embed, kVocab, in->temp, part, r, kDepth, j, n, kept ? 0 : first, D, ctas, k_local, S,
                nullptr, 1.0f, 1.0f, two ? 0 : -1, -1, nullptr, nullptr, nullptr, nullptr, kept ? small.mk_w : mk_w,
                kept ? small.mk_sc : mk_sc, nullptr, in->seed, in->pos, 0, p17::mk_keep_rows(n, D, ctas, p17::kDefaultMkL2KeepMib));
            p17::launch_dspark_asym_lse_final_pack_p17f(part, tj, r, ctas, 0, k_local, S, in->seed, in->pos, in->temp, j, 0,
                                                       kept && map_ids ? &map : nullptr);
            p17::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<r, 32, 0, S>>>(
                tj, 1, in->seed, in->pos, in->temp, in->top_p, in->conf, cfg, j, out, j + 1 < kDepth ? in->prev : nullptr, r,
                j * chats, nullptr, nullptr, nullptr, 0, nullptr, two ? kDepth + j - 1 : -1);
        }
        CUDA(cudaGetLastError());
    }
};

bool same(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

void check_head(Shard& s, const __nv_bfloat16* x, float* y_all, float* y_small) {
    long bad_scan = 0, bad_ref = 0, refined = 0;
    const int counts[] = {1, 3, 5, 8, 9, 16, 20, 33, 56};
    for (const int m : counts) {
        s.scan(false, x, y_all, m, 0); s.scan(true, x, y_small, m, 0); sync();
        auto a = down(y_all, static_cast<size_t>(m) * s.V), b = down(y_small, static_cast<size_t>(m) * s.small.rows);
        const auto raw = b;
        const auto differing = [&] {
            long n = 0;
            for (int r = 0; r < m; ++r) for (int i = 0; i < s.small.rows; ++i) {
                n += !same(a[static_cast<size_t>(r) * s.V + s.rows[static_cast<size_t>(i)]], b[static_cast<size_t>(r) * s.small.rows + i]);
            }
            return n;
        };
        bad_scan += differing();
        s.reference(x, y_all, m); s.scan(true, x, y_small, m); sync();
        a = down(y_all, a.size()); b = down(y_small, b.size());
        bad_ref += differing();
        for (size_t i = 0; i < b.size(); ++i) refined += !same(b[i], raw[i]);
    }
    std::printf("rank %d of %d: %d of %d rows, scan %ld and refined logits %ld with other bits, %ld refined\n",
                s.rank, s.world, s.small.rows, s.V, bad_scan, bad_ref, refined);
    need(bad_scan == 0, "the copied plane gives other scores");
    need(bad_ref == 0, "the refined logits differ from the reference");
    need(refined > 100L * static_cast<long>(std::size(counts)), "hardly any logit was refined: the test proves nothing");
}

void check_rollout(Shard& s, const __nv_bfloat16* x, float* y_all, float* y_small, int rounds) {
    std::mt19937_64 rng(20261226 + s.first);
    long steps = 0, other_ids = 0, other_bits = 0, other_token = 0, control = 0;
    double worst = 0.0;
    const int k_local = gt8::asym_rank_k_local(s.rank, s.world);
    const int shapes[][2] = {{1, 0}, {1, 2}, {1, 4}, {2, 0}, {4, 0}, {8, 0}, {11, 0}};
    for (const auto& sh : shapes) {
        const int m = sh[0] * kDepth;
        s.reference(x, y_all, m); s.scan(true, x, y_small, m); sync();
        for (int round = 0; round < rounds; ++round) {
            s.draw(rng);
            std::vector<Cand> t[3]; std::vector<Out> o[3];
            for (int a = 0; a < 3; ++a) {
                CUDA(cudaMemsetAsync(s.top, 0, sizeof(Cand) * kDepth * kMaxRows, S)); CUDA(cudaMemsetAsync(s.out, 0, sizeof(Out) * (kDepth + 1) * kMaxRows, S));
                s.upload(); s.rollout(a != 0, a ? y_small : y_all, sh[0], sh[1], a != 2); sync();
                t[a] = down(s.top, kDepth * kMaxRows); o[a] = down(s.out, (kDepth + 1) * kMaxRows);
            }
            bool wrong = false;
            for (int j = 0; j < kDepth; ++j) for (int r = 0; r < (j > 0 && j <= sh[1] ? 2 : sh[0]); ++r) {
                const Cand &a = t[0][j * kMaxRows + r], &b = t[1][j * kMaxRows + r];
                ++steps;
                for (int k = 0; k < k_local; ++k) {
                    other_ids += a.id[k] != b.id[k] || a.id[k] < s.first || a.id[k] >= s.first + s.V;
                    other_bits += !same(a.v[k], b.v[k]);
                }
                worst = std::max(worst, static_cast<double>(std::fabs(a.res_lse - b.res_lse)));
                wrong |= std::memcmp(a.id, t[2][j * kMaxRows + r].id, sizeof(int32_t) * k_local) != 0;
            }
            for (int i = 0; i < kDepth * sh[0] + sh[1]; ++i) other_token += o[0][i].primary_id != o[1][i].primary_id;
            control += wrong;
        }
    }
    std::printf("rank %d of %d: rollout, %ld steps, other candidates %ld, other candidate bits %ld, other drafts %ld, "
                "rest of the mass within %.1e (log), control failed %ld times\n",
                s.rank, s.world, steps, other_ids, other_bits, other_token, worst, control);
    need(other_ids == 0 && other_bits == 0, "the rollout finds other candidates");
    need(other_token == 0, "the rollout drafts other tokens");
    need(worst < 2e-4, "the mass of the rest differs by more than rounding");
    need(control == static_cast<long>(std::size(shapes)) * rounds, "the comparison does not notice wrong ids");
}

void timing(Shard& s, const __nv_bfloat16* x, float* y_all, float* y_small, int reps) {
    static uint4* flush = dev<uint4>(kFlushU4);
    cudaEvent_t ev[3];
    for (auto& e : ev) CUDA(cudaEventCreate(&e));
    std::mt19937_64 rng(7);
    s.draw(rng);
    for (float& t : s.h_in.temp) t = 1.0f;
    for (const int paired : {0, 2}) {
        std::vector<double> t[2][2]; // [arm][head, rollout]
        for (int r = -2; r < reps; ++r) for (const int arm : {0, 1, 1, 0}) {
            s.upload();
            flush_l2_kernel<<<g_sms * 4, 256, 0, S>>>(flush);
            float* y = arm ? y_small : y_all;
            CUDA(cudaEventRecord(ev[0], S)); s.scan(arm, x, y, kDepth);
            CUDA(cudaEventRecord(ev[1], S)); s.rollout(arm, y, 1, paired);
            CUDA(cudaEventRecord(ev[2], S)); sync();
            for (int i = 0; i < 2; ++i) {
                float ms = 0.0f;
                CUDA(cudaEventElapsedTime(&ms, ev[i], ev[i + 1]));
                if (r >= 0) t[arm][i].push_back(ms * 1e3);
            }
        }
        double med[2][2];
        for (int a = 0; a < 2; ++a) for (int i = 0; i < 2; ++i) { std::sort(t[a][i].begin(), t[a][i].end()); med[a][i] = t[a][i][t[a][i].size() / 2]; }
        std::printf("time, us: rank %d of %d, 5 draft rows, %d paired: head %7.1f -> %7.1f, rollout %6.1f -> %6.1f, together %7.1f\n", s.rank, s.world,
                    paired, med[0][0], med[1][0], med[0][1], med[1][1], med[1][0] + med[1][1] - med[0][0] - med[0][1]);
    }
}

int run(int argc, char** argv) { // [rounds of comparisons] [repetitions of a time]
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 12, reps = argc > 2 ? std::atoi(argv[2]) : 40;
    CUDA(cudaStreamCreateWithFlags(&S, cudaStreamNonBlocking));
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    g_sms = prop.multiProcessorCount;
    auto* head = dev<__nv_bfloat16>(static_cast<size_t>(kVocab) * H);
    auto *embed = dev<__nv_bfloat16>(static_cast<size_t>(kVocab) * D), *mk = dev<__nv_bfloat16>(static_cast<size_t>(kVocab) * D);
    auto* x = dev<__nv_bfloat16>(static_cast<size_t>(g16d::dg::kMaxRows) * H);
    synth_kernel<<<kVocab, 256, 0, S>>>(head, H, 0.01f, 1u);
    synth_kernel<<<kVocab, 256, 0, S>>>(embed, D, 0.3f, 2u);
    synth_kernel<<<kVocab, 256, 0, S>>>(mk, D, 0.3f, 3u);
    synth_kernel<<<g16d::dg::kMaxRows, 256, 0, S>>>(x, H, 3.0f, 4u);
    sync();
    auto *y_all = dev<float>(static_cast<size_t>(g16d::dg::kMaxRows) * kVocab), *y_small = dev<float>(static_cast<size_t>(g16d::dg::kMaxRows) * kVocab);
    for (const auto& [rank, world] : {std::pair{0, 1}, std::pair{0, 2}, std::pair{1, 2}}) {
        Shard s(rank, world, head, embed, mk);
        check_head(s, x, y_all, y_small);
        check_rollout(s, x, y_all, y_small, rounds);
        timing(s, x, y_all, y_small, reps);
        for (void* p : {static_cast<void*>(s.small.block), static_cast<void*>(s.coarse), static_cast<void*>(s.mk_w)}) CUDA(cudaFree(p));
    }
    std::printf("%s\n", g_bad ? "FAIL" : "PASS");
    return g_bad ? 1 : 0;
}

} // namespace
int draft_vocab_test(int argc, char** argv) { return run(argc, argv); }
} // namespace ds41::runtime

int main(int argc, char** argv) { return ds41::runtime::draft_vocab_test(argc, argv); }
