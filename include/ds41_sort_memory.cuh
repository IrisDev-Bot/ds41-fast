#pragma once

// ============================================================================
// include/ds41_sort_memory.cuh: put the free memory of a Spark in order
//
// The 2 MiB pages of a GB10 are of two kinds, and memory of one kind is read about 9 % faster than a mix (see
// ds41_page_sort.hpp). The driver hands pages out roughly in the order in which they were given back. So this takes the free
// memory page by page, finds the kind of each, gives back all pages of one kind and then all of the other. What is
// allocated next with a plain cudaMalloc, in this process or the next one, comes in long stretches of one kind.
//
// Nothing is written, no root rights, no files. If the process ends in the middle, the driver takes everything back.
// ============================================================================

#include "ds41_page_sort.cuh"

#include <cuda.h>

namespace ds41::sort_memory {

enum class Order { kOneThenTwo, kTwoThenOne, kTurns }; // kTurns: page by page in turn, only to compare with

struct Result {
    size_t      pages = 0;
    double      take_ms = 0.0, give_ms = 0.0;
    page_sort::Report sort;
    const char* why = ""; // why nothing was put in order, empty if it was
};

// MemAvailable, 0 if it cannot be read.
inline size_t available_bytes() {
    long kib = 0;
    char line[128];
    if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
        while (std::fgets(line, sizeof line, f)) if (std::sscanf(line, "MemAvailable: %ld", &kib) == 1) break;
        std::fclose(f);
    }
    return static_cast<size_t>(kib) << 10;
}

// Pages of 2 MiB, mapped one after the other in one address range. Gives back what it still has at its end.
class Pages {
public:
    Pages() = default;
    Pages(const Pages&) = delete;
    Pages& operator=(const Pages&) = delete;
    ~Pages() { (void)unmap(); for (const auto h : handles_) if (h) (void)cuMemRelease(h); }

    // Up to `most` pages, fewer if less than `leave` bytes of memory would stay available. false: a driver error.
    bool take(size_t most, size_t leave) {
        CUdevice dev = 0;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        size_t least = 0;
        if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) return false;
        prop.location.id = dev;
        if (cuMemGetAllocationGranularity(&least, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || least != page_sort::kPageBytes) return false;
        if (cuMemAddressReserve(&base_, most * page_sort::kPageBytes, 0, 0, 0) != CUDA_SUCCESS) return false;
        reserved_ = most * page_sort::kPageBytes;
        handles_.reserve(most);
        while (handles_.size() < most) {
            if (handles_.size() % 256 == 0 && available_bytes() < leave + 256 * page_sort::kPageBytes) break;
            CUmemGenericAllocationHandle h = 0;
            const CUresult e = cuMemCreate(&h, page_sort::kPageBytes, &prop, 0);
            if (e == CUDA_ERROR_OUT_OF_MEMORY) break;
            if (e != CUDA_SUCCESS) return false;
            handles_.push_back(h);
            if (cuMemMap(base_ + mapped_, page_sort::kPageBytes, 0, h, 0) != CUDA_SUCCESS) return false;
            mapped_ += page_sort::kPageBytes;
        }
        CUmemAccessDesc access{};
        access.location = prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        return mapped_ == 0 || cuMemSetAccess(base_, mapped_, &access, 1) == CUDA_SUCCESS;
    }

    bool unmap() {
        bool ok = true;
        if (mapped_) ok = cuMemUnmap(base_, mapped_) == CUDA_SUCCESS;
        mapped_ = 0;
        if (reserved_) ok = cuMemAddressFree(base_, reserved_) == CUDA_SUCCESS && ok;
        reserved_ = 0;
        return ok;
    }

    // Page i goes back to the driver. After unmap().
    bool give_back(size_t i) {
        const CUmemGenericAllocationHandle h = handles_[i];
        handles_[i] = 0;
        return h == 0 || cuMemRelease(h) == CUDA_SUCCESS;
    }

    const void* base() const noexcept { return reinterpret_cast<const void*>(base_); }
    size_t size() const noexcept { return handles_.size(); }

private:
    CUdeviceptr base_ = 0;
    size_t      mapped_ = 0, reserved_ = 0;
    std::vector<CUmemGenericAllocationHandle> handles_;
};

// Puts all free memory but `leave_bytes` in order. The GPU has to be idle and a CUDA context current. About 2 s to take
// 100 GiB, 3 s to sort and 1 s to give back. true: there are long stretches of one kind now. false: nothing was changed on
// purpose, `why` says the reason, and every page is back with the driver all the same.
inline bool sort_free_memory(size_t leave_bytes, double limit_ms, Order order, Result* result) {
    Result r;
    const auto now = []() { return std::chrono::steady_clock::now(); };
    const auto ms  = [&now](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(now() - t).count(); };
    bool ok = false;
    try {
        Pages pages;
        auto t = now();
        const size_t available = available_bytes(), most = available > leave_bytes ? (available - leave_bytes) / page_sort::kPageBytes : 0;
        if (most < static_cast<size_t>(page_sort::kMinPages)) r.why = "too little free memory";
        else if (!pages.take(most, leave_bytes)) r.why = "the driver did not give the pages";
        r.take_ms = ms(t);
        r.pages = pages.size();
        std::vector<uint8_t> kinds(pages.size(), page_sort::kUnknown);
        if (!*r.why && !page_sort::sort_pages(pages.base(), pages.size(), limit_ms, kinds.data(), &r.sort)) r.why = r.sort.why;
        else if (!*r.why && r.sort.one_kind) r.why = "practically one kind already";
        t = now();
        std::vector<size_t> list[3];
        for (size_t i = 0; i < kinds.size(); ++i) list[kinds[i]].push_back(i);
        const int first = order == Order::kTwoThenOne ? 2 : 1;
        std::vector<size_t> back;
        back.reserve(kinds.size());
        if (order == Order::kTurns) {
            for (size_t i = 0; i < std::max(list[1].size(), list[2].size()); ++i)
                for (int k = 1; k <= 2; ++k) if (i < list[k].size()) back.push_back(list[k][i]);
            back.insert(back.end(), list[0].begin(), list[0].end());
        } else {
            for (const int k : {first, 0, 3 - first}) back.insert(back.end(), list[k].begin(), list[k].end()); // unknown ones at the border
        }
        bool given = pages.unmap();
        for (const size_t i : back) given = pages.give_back(i) && given;
        if (!given && !*r.why) r.why = "the driver did not take the pages back in order";
        r.give_ms = ms(t);
        ok = !*r.why;
    } catch (const std::bad_alloc&) { r.why = "no host memory"; }
    std::fprintf(stderr, "[ds41_pages] free memory %s: %zu MiB taken in %.2f s, given back in %.2f s%s%s\n", ok ? "put in order" : "not put in order",
                 r.pages * (page_sort::kPageBytes >> 20), r.take_ms * 1e-3, r.give_ms * 1e-3, ok ? "" : " | ", r.why);
    if (result) *result = r;
    return ok;
}

} // namespace ds41::sort_memory
