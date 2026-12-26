// tests/test_page_kinds_gpu.cu — memory pages of one kind for each layer (DS41_PAGE_KINDS) on one GB10
//
//   test_page_kinds_gpu [--gib N]     4 to 88 GiB for the 40 layers, 5 if not given, and 1.2 GiB more
//
//  1. Host copies that cross the borders of pages arrive, and a kernel reads the same bytes at the same places.
//  2. Random pages of one half of the layers read faster than random pages of both halves, and than those of cudaMalloc.
//  3. A second slab numbers the kinds like the first, and so do pages from the stock.
//  4. All memory goes back: after a slab that does not fit, and when any of the calls that take or map memory fails.
#include "ds41_kv_vmm.hpp"
#include "ds41_page_kinds.hpp"

#include <cuda.h>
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
    if (gib < 4u || gib > 88u) { std::fprintf(stderr, "--gib 4 to 88\n"); return 2; }
    // 40 layers that do not end with a page, 300 pages that nobody reads behind layer 19 and some at the end.
    const size_t per_layer = (gib << 30) / 40u + 77'777u, cold = 300u * pk::kPageBytes;
    const size_t bytes = 40u * per_layer + 2u * cold, n = pk::pages_for(bytes), ten = 10u * per_layer / pk::kPageBytes;
    std::vector<pk::Span> spans;
    for (int l = 0; l < 40; ++l) spans.push_back({static_cast<size_t>(l) * per_layer + (l < 20 ? 0u : cold), per_layer, l});
    const size_t hot_end = (40u * per_layer + cold) / pk::kPageBytes;
    constexpr uint64_t kKeepMiB = 4096u;
    CK(cudaSetDevice(0));
    uint32_t* d_wrong = nullptr;
    CK(cudaMalloc(&d_wrong, 4));
    CK(cudaMemset(d_wrong, 0, 4));
    // cudaMalloc does not refuse memory that is not there: Linux would end processes instead.
    if (free_mib() < (bytes >> 20) + (bytes >> 26) + 2u * kKeepMiB) { std::fprintf(stderr, "too little free memory for this size\n"); return 2; }
    void* plain = nullptr;
    CK(cudaMalloc(&plain, bytes));
    CK(cudaMemset(plain, 1, bytes));
    const double plain_gb_s = set_speed(pages_of(plain, 0u, n - 1u));
    CK(cudaFree(plain));

    const uint64_t before = free_mib();
    const auto refused = [](pk::Slab slab) { return slab.p == nullptr && !slab.lost && pk::slabs_held() == 0u; };
    CHECK(refused(pk::alloc(size_t{1} << 40, spans, kKeepMiB, 0, "too large")));
    CHECK(refused(pk::alloc(0u, {}, kKeepMiB, 0, "empty")));
    {
        // Every step can fail: a page, the addresses, a mapping, the access, each of it for the sorting and for the slab.
        const size_t          small = size_t{4} << 30, half = size_t{1} << 30;
        const int             hot   = 1024; // pages, one large piece behind them
        std::vector<pk::Span> two{{0u, half, 0}, {half, half, 39}};
        for (const int steps : {0, 1, 700, hot, hot + 1, hot + 500, 2 * hot + 1, 2 * hot + 2, 2 * hot + 3, 2 * hot + 4, 3 * hot, 3 * hot + 4, 3 * hot + 5}) {
            pk::fail_after(steps);
            CHECK(refused(pk::alloc(small, two, kKeepMiB, 0, "made to fail")));
        }
        pk::fail_after(3 * hot + 6);
        const pk::Slab ok = pk::alloc(small, two, kKeepMiB, 0, "just enough steps");
        CHECK(ok.p != nullptr);
        pk::release(ok.p);
        std::array<size_t, pk::kLayers> most{};
        most.fill(size_t{60} << 20);
        for (const int steps : {600, 1200, 1201, 2000, 2401}) {
            pk::fail_after(steps);
            unsigned long long h = 0u;
            CHECK(pk::stock(most, kKeepMiB, 0) && !pk::take(0, h));
        }
        pk::fail_after(-1);
        CHECK(pk::slabs_held() == 0u);
    }
    std::printf("free memory after the refused slabs: %+lld MiB\n", static_cast<long long>(free_mib()) - static_cast<long long>(before));
    CHECK(free_mib() + 256u > before);

    void* const p = pk::alloc(bytes, spans, kKeepMiB, 0, "test").p;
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
        fill_words<<<192, 256>>>(static_cast<uint32_t*>(p), bytes / 4u); // finds two places on one page of memory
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
        const auto one = pages_of(p, 0u, ten), two = pages_of(p, hot_end - ten, ten);
        const double a = set_speed(one), b = set_speed(two), mixed = set_speed(both(one, two));
        std::printf("random sets of 128 pages, GB/s: first ten layers %.1f, last ten layers %.1f, both %.1f, from cudaMalloc %.1f\n", a, b, mixed, plain_gb_s);
        CHECK(std::min(a, b) > 1.05 * mixed);
        CHECK(std::min(a, b) > plain_gb_s);

        const size_t small = size_t{2} << 30;
        std::vector<pk::Span> two_layers{{0u, small / 2u, 0}, {small / 2u, small / 2u, 39}};
        void* const q = pk::alloc(small, two_layers, kKeepMiB, 0, "second slab").p;
        CHECK(q != nullptr);
        if (q != nullptr) {
            const auto  first = pages_of(q, 0u, 400u); // the kind of layer 0, unless there were too few pages
            const double same = set_speed(both(first, pages_of(p, 0u, 400u))), other = set_speed(both(first, pages_of(p, hot_end - 400u, 400u)));
            std::printf("second slab, GB/s: its first layer with the first layers %.1f, with the last ones %.1f\n", same, other);
            CHECK(same > 1.04 * other);
            pk::release(q);
        }

        // Pages from the stock: 128 for layer 0 and 128 for layer 39.
        std::array<size_t, pk::kLayers> most{};
        most.fill(size_t{60} << 20);
        CHECK(pk::stock(most, kKeepMiB, 0));
        CUmemGenericAllocationHandle h[256] = {};
        int                          got    = 0;
        while (got < 256 && pk::take(got < 128 ? 0 : 39, h[got])) ++got;
        CHECK(got == 256);
        size_t taken = 0u;
        CHECK(pk::give_back_rest(&taken));
        CHECK(taken == 256u);
        unsigned long long none = 0u;
        CHECK(!pk::take(0, none));
        CUdeviceptr     at = 0u;
        CUmemAccessDesc access{};
        access.location = {CU_MEM_LOCATION_TYPE_DEVICE, 0};
        access.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CHECK(cuMemAddressReserve(&at, 256u * pk::kPageBytes, 0u, 0u, 0u) == CUDA_SUCCESS);
        for (int i = 0; i < got; ++i) CHECK(cuMemMap(at + static_cast<size_t>(i) * pk::kPageBytes, pk::kPageBytes, 0u, h[i], 0u) == CUDA_SUCCESS);
        const bool readable = got == 256 && cuMemSetAccess(at, 256u * pk::kPageBytes, &access, 1u) == CUDA_SUCCESS;
        CHECK(readable);
        if (readable) {
            const void* const q0 = reinterpret_cast<const void*>(at);
            const double same = set_speed(both(pages_of(q0, 0u, 128u), pages_of(p, 0u, 128u))), other = set_speed(both(pages_of(q0, 128u, 128u), pages_of(p, 0u, 128u)));
            std::printf("stock, GB/s: pages for layer 0 with the first layers %.1f, pages for layer 39 with the first layers %.1f\n", same, other);
            CHECK(same > 1.04 * other);
        }
        CK(cudaDeviceSynchronize());
        (void)cuMemUnmap(at, 256u * pk::kPageBytes);
        for (int i = 0; i < got; ++i) CHECK(cuMemRelease(h[i]) == CUDA_SUCCESS);
        CHECK(cuMemAddressFree(at, 256u * pk::kPageBytes) == CUDA_SUCCESS);
        pk::release(p);
        CHECK(pk::slabs_held() == 0u);
    }
    std::printf("free memory: %llu MiB before, %llu after\n", static_cast<unsigned long long>(before), static_cast<unsigned long long>(free_mib()));
    CHECK(free_mib() + 512u > before);
    CK(cudaFree(d_wrong));
    // At the end, because nothing comes from here any more after it: the driver takes nothing back.
    pk::keep_everything(true);
    pk::fail_after(1500);
    CHECK(pk::alloc(size_t{4} << 30, {{0u, size_t{4} << 30, 0}}, kKeepMiB, 0, "kept").lost);
    pk::fail_after(-1);
    pk::keep_everything(false);
    CHECK(pk::slabs_held() == 1u);
    CHECK(pk::alloc(size_t{4} << 30, {{0u, size_t{4} << 30, 0}}, kKeepMiB, 0, "after it").lost);
    std::array<size_t, pk::kLayers> none{};
    CHECK(!pk::stock(none, kKeepMiB, 0));
    std::printf("%s test_page_kinds_gpu\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
