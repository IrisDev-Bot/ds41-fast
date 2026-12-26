// tests/test_page_kinds_gpu.cu — memory pages of one kind for each layer (DS41_PAGE_KINDS) on one GB10
//
//   test_page_kinds_gpu [--gib N]     size of the slab, 5 GiB if not given
//
//  1. Host copies that cross the borders of pages arrive, and a kernel reads the same bytes at the same places.
//  2. Random pages of one half of the layers read faster than random pages of both halves, and than those of cudaMalloc.
//  3. A second slab numbers the kinds like the first. All memory goes back, also after a slab that does not fit.
#include "ds41_kv_vmm.hpp"
#include "ds41_page_kinds.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>

namespace pk = ds41::page_kinds;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

__host__ __device__ static uint32_t word_at(size_t i) { return static_cast<uint32_t>(i * 2654435761ull ^ (i >> 32)); }
__global__ void fill_words(uint32_t* p, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) p[i] = word_at(i);
}
__global__ void count_wrong(const uint32_t* p, size_t n, uint32_t* wrong) {
    uint32_t bad = 0u;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) bad += p[i] != word_at(i);
    if (bad != 0u) atomicAdd(wrong, bad);
}
// Reads the 128 pages at `page` once, their rows of 4 KiB mixed.
constexpr int kSet = 128;
__global__ void read_set(const uint8_t* const* page, uint32_t* sink) {
    uint32_t x = 0u;
    for (uint32_t i = blockIdx.x; i < kSet * 512u; i += 4u * gridDim.x) {
        uint4 v[4];
        #pragma unroll
        for (uint32_t u = 0; u < 4u; ++u) {
            const uint32_t j = i + u * gridDim.x, r = (j * 40503u) & (kSet * 512u - 1u);
            v[u] = j < kSet * 512u ? __ldg(reinterpret_cast<const uint4*>(page[r >> 9] + static_cast<size_t>(r & 511u) * 4096u) + threadIdx.x) : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    if (x == 0x9E3779B9u) *sink = x;
}
// GB/s of random sets of `pages`, the mean of 40.
static double set_speed(std::vector<const uint8_t*> pages) {
    static std::mt19937 rng(5);
    const uint8_t** d_page = nullptr;
    cudaEvent_t     ev[41];
    CK(cudaMalloc(&d_page, 41 * kSet * sizeof(void*)));
    std::vector<const uint8_t*> sets;
    for (int i = 0; i < 41; ++i) {
        std::shuffle(pages.begin(), pages.end(), rng);
        sets.insert(sets.end(), pages.begin(), pages.begin() + kSet);
        CK(cudaEventCreate(&ev[i]));
    }
    CK(cudaMemcpy(d_page, sets.data(), sets.size() * sizeof(void*), cudaMemcpyHostToDevice));
    for (int i = 0; i < 41; ++i) { // the first one warms up
        read_set<<<192, 256>>>(d_page + i * kSet, reinterpret_cast<uint32_t*>(d_page));
        CK(cudaEventRecord(ev[i]));
    }
    CK(cudaDeviceSynchronize());
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, ev[0], ev[40]));
    for (auto& e : ev) CK(cudaEventDestroy(e));
    CK(cudaFree(d_page));
    return 40.0 * kSet * static_cast<double>(pk::kPageBytes) / ms * 1e-6;
}
static uint64_t free_mib() { uint64_t m = 0u; CHECK(ds41::kv_vmm::read_proc_memavailable_mib_noalloc(m)); return m; }
static std::vector<const uint8_t*> pages_of(const void* p, size_t from, size_t n) {
    std::vector<const uint8_t*> v;
    for (size_t i = 0; i < n; ++i) v.push_back(static_cast<const uint8_t*>(p) + (from + i) * pk::kPageBytes);
    return v;
}
static std::vector<const uint8_t*> both(std::vector<const uint8_t*> a, const std::vector<const uint8_t*>& b) { a.insert(a.end(), b.begin(), b.end()); return a; }

int main(int argc, char** argv) {
    size_t gib = 5u;
    if (argc == 3 && !std::strcmp(argv[1], "--gib")) gib = static_cast<size_t>(std::atol(argv[2]));
    const size_t per_layer = (gib << 30) / 40u, last = per_layer + 77'777u; // no whole pages
    const size_t bytes = 39u * per_layer + last, n = pk::pages_for(bytes), ten = 10u * per_layer / pk::kPageBytes;
    std::vector<pk::Span> spans;
    for (int l = 0; l < 40; ++l) spans.push_back({static_cast<size_t>(l) * per_layer, l == 39 ? last : per_layer, l});
    CK(cudaSetDevice(0));
    uint32_t* d_wrong = nullptr;
    CK(cudaMalloc(&d_wrong, 4));
    CK(cudaMemset(d_wrong, 0, 4));
    void* plain = nullptr;
    CK(cudaMalloc(&plain, bytes));
    CK(cudaMemset(plain, 1, bytes));
    const double plain_gb_s = set_speed(pages_of(plain, 0u, n - 1u));
    CK(cudaFree(plain));

    const uint64_t before = free_mib();
    CHECK(pk::alloc(size_t{1} << 40, spans, 0, "too large") == nullptr);
    CHECK(pk::alloc(0u, {}, 0, "empty") == nullptr);
    CHECK(free_mib() + 256u > before);

    void* const p = pk::alloc(bytes, spans, 0, "test");
    CHECK(p != nullptr);
    if (p != nullptr) {
        std::printf("%zu MiB in pages hold %lld MiB\n", bytes >> 20, static_cast<long long>(before) - static_cast<long long>(free_mib()));
        const size_t step = (size_t{64} << 20) - 4096u; // so that copies cross the borders
        const size_t probe = std::min(bytes, size_t{3} << 30);
        std::vector<uint32_t> buf(step / 4u), back(step / 4u);
        for (size_t at = 0; at < probe; at += step) {
            const size_t m = std::min(step, probe - at) & ~size_t{3};
            for (size_t i = 0; i < m / 4u; ++i) buf[i] = word_at(at / 4u + i);
            CK(cudaMemcpy(static_cast<uint8_t*>(p) + at, buf.data(), m, cudaMemcpyHostToDevice));
        }
        uint32_t wrong = 1u;
        count_wrong<<<192, 256>>>(static_cast<const uint32_t*>(p), probe / 4u, d_wrong);
        CK(cudaMemcpy(&wrong, d_wrong, 4, cudaMemcpyDeviceToHost));
        CHECK(wrong == 0u);
        fill_words<<<192, 256>>>(static_cast<uint32_t*>(p), bytes / 4u); // no two places on one page of memory
        count_wrong<<<192, 256>>>(static_cast<const uint32_t*>(p), bytes / 4u, d_wrong);
        CK(cudaMemcpy(&wrong, d_wrong, 4, cudaMemcpyDeviceToHost));
        CHECK(wrong == 0u);
        for (size_t at = 0; at < probe; at += step) {
            const size_t m = std::min(step, probe - at) & ~size_t{3};
            CK(cudaMemcpy(back.data(), static_cast<uint8_t*>(p) + at, m, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < m / 4u; ++i) wrong += back[i] != word_at(at / 4u + i);
        }
        CHECK(wrong == 0u);

        // The kinds are rarely half and half: layers in the middle may have either.
        const auto one = pages_of(p, 0u, ten), two = pages_of(p, n - 1u - ten, ten);
        const double a = set_speed(one), b = set_speed(two), mixed = set_speed(both(one, two));
        std::printf("random sets of 128 pages, GB/s: first ten layers %.1f, last ten layers %.1f, both %.1f, from cudaMalloc %.1f\n", a, b, mixed, plain_gb_s);
        CHECK(std::min(a, b) > 1.05 * mixed);
        CHECK(std::min(a, b) > plain_gb_s);

        const size_t small = size_t{2} << 30;
        std::vector<pk::Span> two_layers{{0u, small / 2u, 0}, {small / 2u, small / 2u, 39}};
        void* const q = pk::alloc(small, two_layers, 0, "second slab");
        CHECK(q != nullptr);
        if (q != nullptr) {
            const auto  first = pages_of(q, 0u, 400u); // the kind of layer 0, unless there were too few pages
            const double same = set_speed(both(first, pages_of(p, 0u, 400u))), other = set_speed(both(first, pages_of(p, n - 401u, 400u)));
            std::printf("second slab, GB/s: its first layer with the first layers %.1f, with the last ones %.1f\n", same, other);
            CHECK(same > 1.04 * other);
            pk::release(q);
        }
        pk::release(p);
    }
    std::printf("free memory: %llu MiB before, %llu after\n", static_cast<unsigned long long>(before), static_cast<unsigned long long>(free_mib()));
    CHECK(free_mib() + 512u > before);
    CK(cudaFree(d_wrong));
    std::printf("%s test_page_kinds_gpu\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
