#pragma once
// First version for the live test, by core. The one of agent packed replaces it.
#include "ds41_page_kinds.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
namespace ds41::page_kinds {
struct Report { int n[3] = {0, 0, 0}; float separation = 0.f, ms = 0.f; int tests = 0; const char* why = nullptr; };
struct Known { std::vector<const uint8_t*> page[2]; };
namespace sort_detail {
struct Pair { const uint8_t* a; const uint8_t* b; };
struct Sync { uint32_t arrived, go, failed, pad; };
inline constexpr int kRowsPerThread = 5;
// Reads the pairs one after the other, all blocks at the same time, and writes the cycles for each. 4 KiB rows, the two pages in turn.
static __global__ __launch_bounds__(256, 4) void pair_times_kernel(const Pair* pair, uint32_t n, Sync* s, uint32_t* cycles, uint32_t* sink) {
    __shared__ uint32_t stop;
    long long before = 0;
    Pair p = pair[0];
    if (threadIdx.x == 0) stop = 0u;
    for (uint32_t k = 0u;; ++k) {
        __syncthreads();
        if (threadIdx.x == 0) {
            if (atomicAdd(&s->arrived, 1u) + 1u == (k + 1u) * gridDim.x) atomicExch(&s->go, k + 1u);
            const long long t = clock64();
            while (*const_cast<volatile uint32_t*>(&s->go) <= k) if (clock64() - t > 1'000'000'000LL) { stop = 1u; atomicExch(&s->failed, 1u); break; }
            if (blockIdx.x == 0) { const long long now = clock64(); if (k != 0u) cycles[k - 1u] = static_cast<uint32_t>(now - before); before = now; }
        }
        __syncthreads();
        if (stop != 0u || k == n) return;
        const Pair next = pair[k + 1u < n ? k + 1u : k];
        uint4 v[kRowsPerThread];
        #pragma unroll
        for (int u = 0; u < kRowsPerThread; ++u) {
            const uint32_t j = blockIdx.x + u * gridDim.x;
            v[u] = __ldg(reinterpret_cast<const uint4*>(((j & 1u) ? p.b : p.a) + static_cast<size_t>(j >> 1) * 4096u) + threadIdx.x);
        }
        uint32_t x = 0u;
        #pragma unroll
        for (int u = 0; u < kRowsPerThread; ++u) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
        if (x == 0x9E3779B9u) *sink = x;
        p = next;
    }
}
#include "ds41_page_split.inc"
inline double middle(std::vector<float> v, double q) { std::nth_element(v.begin(), v.begin() + static_cast<long>(q * (v.size() - 1)), v.end()); return v[static_cast<size_t>(q * (v.size() - 1))]; }
} // namespace sort_detail
inline bool sort_pages(const void* base_, size_t n, double limit_ms, uint8_t* kinds, Report* r, const Known* known = nullptr) {
    using namespace sort_detail;
    const auto t0 = std::chrono::steady_clock::now();
    const auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
    const uint8_t* base = static_cast<const uint8_t*>(base_);
    constexpr uint32_t kMax = 4096u;
    int sm = 0, dev = 0; Pair* d_pair = nullptr; uint32_t* d_cycles = nullptr; Sync* d_sync = nullptr;
    std::fill(kinds, kinds + n, uint8_t{0});
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || 4 * sm * kRowsPerThread > 1024) { r->why = "unknown GPU"; return false; }
    bool ok = cudaMalloc(&d_pair, kMax * sizeof(Pair)) == cudaSuccess && cudaMalloc(&d_cycles, kMax * 4u) == cudaSuccess && cudaMalloc(&d_sync, sizeof(Sync)) == cudaSuccess;
    const auto done = [&](bool good, const char* why) { if (d_pair) cudaFree(d_pair); if (d_cycles) cudaFree(d_cycles); if (d_sync) cudaFree(d_sync); r->why = why; r->ms = static_cast<float>(ms()); return good; };
    const auto run = [&](const std::vector<Pair>& p, std::vector<float>& out) {
        out.resize(p.size()); std::vector<uint32_t> c(kMax);
        for (size_t at = 0; at < p.size(); at += kMax) {
            const uint32_t m = static_cast<uint32_t>(std::min<size_t>(kMax, p.size() - at)); Sync s{};
            if (cudaMemcpy(d_pair, p.data() + at, m * sizeof(Pair), cudaMemcpyHostToDevice) != cudaSuccess || cudaMemset(d_sync, 0, sizeof(Sync)) != cudaSuccess) return false;
            pair_times_kernel<<<4 * sm, 256>>>(d_pair, m, d_sync, d_cycles, &d_sync->pad);
            if (cudaMemcpy(c.data(), d_cycles, m * 4u, cudaMemcpyDeviceToHost) != cudaSuccess || cudaMemcpy(&s, d_sync, sizeof(Sync), cudaMemcpyDeviceToHost) != cudaSuccess || s.failed) return false;
            for (uint32_t i = 0; i < m; ++i) out[at + i] = static_cast<float>(c[i]);
        }
        r->tests += static_cast<int>(p.size());
        return true;
    };
    if (!ok) return done(false, "no memory for the sorting");
    Known own; std::vector<float> t;
    if (known == nullptr || known->page[0].size() < 16u || known->page[1].size() < 16u) {
        constexpr int kN = 64;
        if (n < 2u * kN) return done(false, "too few pages");
        std::vector<Pair> p; std::vector<std::pair<int, int>> id; const auto page = [&](int i) { return base + static_cast<size_t>(i) * (n / kN) * kPageBytes; };
        for (int pass = 0; pass < 3; ++pass) for (int q = 0; q < kN - 1; ++q) for (int i = 0; i < kN / 2; ++i) { const auto [a, b] = round_robin(kN, q, i); id.push_back({a, b}); p.push_back({page(a), page(b)}); }
        if (!run(p, t)) return done(false, "a test read failed");
        std::vector<float> m(kN * kN, 0.f); std::vector<uint8_t> k; const size_t one = p.size() / 3u;
        for (size_t i = 0; i < one; ++i) { float x[3] = {t[i], t[i + one], t[i + 2u * one]}; std::sort(x, x + 3); const auto [a, b] = id[i]; m[a * kN + b] = m[b * kN + a] = x[1]; }
        const bool two = split(m, kN, k);
        std::fprintf(stderr, "[ds41_memory] sort: first 64 pages, %.0f to %.0f cycles a pair, kinds %d and %d, %s\n", middle(t, .05), middle(t, .95), static_cast<int>(std::count(k.begin(), k.end(), 0)), static_cast<int>(std::count(k.begin(), k.end(), 1)), two ? "two kinds" : "no two kinds");
        if (!two) return done(false, "no two kinds found");
        for (int i = 0; i < kN; ++i) own.page[k[i]].push_back(page(i));
        known = &own;
    }
    // Each page beside one page of each kind, in groups of 64 so that none comes from the L2.
    std::vector<double> d(n, 0.0); std::vector<float> size; size_t u[2] = {0u, 0u};
    constexpr int kPasses = 3;
    for (int pass = 0; pass < kPasses; ++pass) {
        std::vector<Pair> p;
        for (size_t at = 0; at < n; at += 64u) for (int k = 0; k < 2; ++k) for (size_t i = at; i < std::min(n, at + 64u); ++i) {
            const auto& ref = known->page[k]; const uint8_t* x = base + i * kPageBytes; const uint8_t* q = ref[u[k]++ % ref.size()];
            if (q == x) q = ref[u[k]++ % ref.size()];
            p.push_back({x, q});
        }
        if (!run(p, t)) return done(false, "a test read failed");
        size_t c = 0u; const double mid = middle(t, .5);
        for (size_t at = 0; at < n; at += 64u) for (int k = 0; k < 2; ++k) for (size_t i = at; i < std::min(n, at + 64u); ++i) { const double x = std::clamp((t[c++] - mid) / mid, -0.1, 0.1); d[i] += (k == 0 ? x : -x) / kPasses; }
    }
    std::vector<float> all(d.begin(), d.end()), mag; for (double x : d) mag.push_back(static_cast<float>(std::fabs(x)));
    int bin[24] = {0}; for (double x : d) ++bin[std::clamp(static_cast<int>((x + 0.12) * 100.0), 0, 23)];
    std::fprintf(stderr, "[ds41_memory] sort: time beside kind 1 minus beside kind 2, bins of 1 %% from -12 %%:"); for (int b : bin) std::fprintf(stderr, " %d", b); std::fprintf(stderr, "\n");
    for (size_t i = 0; i < n; ++i) { kinds[i] = d[i] < 0.0 ? 1 : 2; ++r->n[kinds[i]]; }
    r->separation = static_cast<float>(middle(mag, .5)); (void)limit_ms;
    if (r->separation < 0.01f) return done(false, "the two kinds are not clear");
    return done(true, nullptr);
}
} // namespace ds41::page_kinds
