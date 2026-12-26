// GPU side of ds41_page_kinds.hpp: takes the pages, has them sorted (ds41_page_sort.cuh) and maps them.
#include "ds41_kv_vmm.hpp"
#include "ds41_page_kinds.hpp"
#include "ds41_page_sort.cuh"

#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <mutex>
#include <utility>

namespace ds41::page_kinds {
namespace detail {

inline constexpr double   kSortMs      = 3000.0;
inline constexpr uint64_t kKeepFreeMiB = 1024u;
inline constexpr size_t   kKnownPages  = 64u;

// Pages mapped at one address range.
struct Mapping {
    CUdeviceptr base   = 0u;
    size_t      pages  = 0u;
    size_t      mapped = 0u;

    bool reserve(size_t n) {
        pages = n;
        return cuMemAddressReserve(&base, n * kPageBytes, 0u, 0u, 0u) == CUDA_SUCCESS;
    }
    bool add(CUmemGenericAllocationHandle h) {
        if (cuMemMap(base + mapped * kPageBytes, kPageBytes, 0u, h, 0u) != CUDA_SUCCESS) return false;
        ++mapped;
        return true;
    }
    bool open(const CUmemAccessDesc& access) { return cuMemSetAccess(base, pages * kPageBytes, &access, 1u) == CUDA_SUCCESS; }
    void close() noexcept { // the handles keep the memory
        if (mapped != 0u && cuMemUnmap(base, mapped * kPageBytes) != CUDA_SUCCESS) {
            for (size_t p = 0; p < mapped; ++p) (void)cuMemUnmap(base + p * kPageBytes, kPageBytes);
        }
        if (base != 0u) (void)cuMemAddressFree(base, pages * kPageBytes);
        *this = Mapping{};
    }
};

struct Slab {
    Mapping                                   at;
    std::vector<CUmemGenericAllocationHandle> handles;
};

struct Store {
    std::mutex        lock;
    std::vector<Slab> slabs;
    Known             known; // pages of the first sorted slab: later slabs number the kinds as it does
    const void*       known_from = nullptr;
};
inline Store& store() { static Store s; return s; }

} // namespace detail

void* alloc(size_t bytes, const std::vector<Span>& spans, int rank, const char* what) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    auto       mark = t0;
    const auto lap = [&] { const auto t = std::exchange(mark, Clock::now()); return std::chrono::duration<double>(mark - t).count(); };
    auto&      s  = detail::store();
    std::lock_guard<std::mutex> guard(s.lock);
    const std::vector<int> layer = layers_of(bytes, spans);
    const size_t           n     = layer.size();
    detail::Slab           slab;
    detail::Mapping        first;
    const auto fail = [&](const char* why) -> void* {
        first.close();
        slab.at.close();
        for (auto h : slab.handles) (void)cuMemRelease(h);
        std::fprintf(stderr, "[ds41_memory] rank=%d %s: memory pages as they come, not sorted by kind (%s)\n", rank, what, why);
        return nullptr;
    };

    (void)cudaFree(nullptr); // makes the CUDA context of this thread
    CUdevice dev = 0;
    uint64_t free_mib = 0u;
    if (n == 0u || cuCtxGetDevice(&dev) != CUDA_SUCCESS) return fail("no device");
    // cuMemCreate does not refuse what is not there: the kernel would end processes instead.
    if (!ds41::kv_vmm::read_proc_memavailable_mib_noalloc(free_mib) || free_mib < detail::kKeepFreeMiB + (n * kPageBytes >> 20)) {
        return fail("not enough free memory");
    }
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = dev;
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    slab.handles.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        CUmemGenericAllocationHandle h = 0u;
        if (cuMemCreate(&h, kPageBytes, &prop, 0u) != CUDA_SUCCESS) return fail("no memory");
        slab.handles.push_back(h);
    }
    const double taken = lap();
    bool ok = first.reserve(n);
    for (size_t i = 0; ok && i < n; ++i) ok = first.add(slab.handles[i]);
    if (!ok || !first.open(access)) return fail("no mapping");

    const double mapped = lap();
    std::vector<uint8_t> kind(n, 0u);
    Report               sorted{};
    const bool           known = s.known_from != nullptr;
    if (!sort_pages(reinterpret_cast<const void*>(first.base), n, detail::kSortMs, kind.data(), &sorted, known ? &s.known : nullptr)) {
        return fail(sorted.why != nullptr ? sorted.why : "no two kinds found");
    }
    const double sorting = lap();
    first.close();
    const std::vector<uint32_t> at = place(kind, layer);
    ok = slab.at.reserve(n);
    for (size_t p = 0; ok && p < n; ++p) ok = slab.at.add(slab.handles[at[p]]);
    if (!ok || !slab.at.open(access)) return fail("no second mapping");

    const uint8_t* const base = reinterpret_cast<const uint8_t*>(slab.at.base);
    if (!known) {
        for (size_t p = 0; p < n; ++p) {
            const uint8_t k = kind[at[p]];
            if (k != 0u && s.known.page[k - 1u].size() < detail::kKnownPages) s.known.page[k - 1u].push_back(base + p * kPageBytes);
        }
        s.known_from = base;
    }
    std::fprintf(stderr, "[ds41_memory] rank=%d %s: %zu MiB sorted by the kind of the memory page: %d and %d pages, %d unknown, %d layers "
                 "with both kinds, %.1f s (take %.1f, map %.1f, sort %.1f, map again %.1f)\n", rank, what, n * kPageBytes >> 20, sorted.n[1], sorted.n[2], sorted.n[0],
                 mixed_layers(kind, layer, at), std::chrono::duration<double>(Clock::now() - t0).count(), taken, mapped, sorting, lap());
    s.slabs.push_back(std::move(slab));
    return const_cast<uint8_t*>(base);
}

void release(void* p) {
    auto& s = detail::store();
    std::lock_guard<std::mutex> guard(s.lock);
    for (size_t i = 0; i < s.slabs.size(); ++i) {
        if (reinterpret_cast<void*>(s.slabs[i].at.base) != p) continue;
        (void)cudaDeviceSynchronize(); // cudaFree waits, cuMemUnmap does not
        if (s.known_from == p) {
            s.known      = Known{};
            s.known_from = nullptr;
        }
        s.slabs[i].at.close();
        for (auto h : s.slabs[i].handles) (void)cuMemRelease(h);
        s.slabs.erase(s.slabs.begin() + static_cast<long>(i));
        return;
    }
}

} // namespace ds41::page_kinds
