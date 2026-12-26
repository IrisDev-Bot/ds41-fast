#pragma once

// ============================================================================
// include/ds41_sort_memory.cuh: put the free memory of a Spark in order
//
// The 2 MiB pages of a GB10 are of two kinds, and memory of one kind is read about 9 % faster than a mix (see
// ds41_page_sort.hpp). The driver hands pages out roughly in the order in which they were given back. So this takes the free
// memory page by page, finds the kind of each, gives back all pages of one kind and then all of the other. What is
// allocated next with a plain cudaMalloc, in this process or the next one, comes in long stretches of one kind.
//
// Nothing is written, no root rights, no files. If the process ends in the middle, the driver takes everything back. Linux
// gives file cache away for it, as it does for every large allocation.
// ============================================================================

#include "ds41_page_sort.cuh"

#include <cuda.h>

#include <memory>

namespace ds41::sort_memory {

enum class Order { kOneThenTwo, kTwoThenOne, kTurns }; // kTurns: page by page in turn, only to compare with

enum class State {
    kSorted,    // done
    kNotNeeded, // practically all memory is of one kind already
    kNotDone,   // `why` says the reason. All memory is back with the driver
    kBroken,    // the GPU or the driver does not answer as it should, and memory may still be in use: end the process
};

struct Result {
    State       state = State::kNotDone;
    const char* why = "";
    size_t      pages = 0;
    size_t      available = 0; // bytes that were free while the pages were taken
    double      take_ms = 0.0, give_ms = 0.0;
    page_sort::Report sort;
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

inline constexpr size_t kSpareBytes = size_t{1} << 30; // not taken either: the sorting itself, what others need meanwhile
inline constexpr size_t kTableBytes = 60000;             // what the driver needs for every page of its own, measured with 595 on DGX OS 7
inline constexpr size_t kLookEvery  = 64;                // pages between two looks at the free memory
inline constexpr double kTakeMs     = 4000.0;            // longest time to take the pages, 100 GiB need 2,000

// Pages of 2 MiB, mapped one after the other in one address range. What could not be given back stays noted.
class Pages {
public:
    Pages() = default;
    Pages(const Pages&) = delete;
    Pages& operator=(const Pages&) = delete;

    // Up to `most` pages, fewer if less than `floor` bytes of memory would stay available. Returns why not, or an empty text.
    const char* take(size_t most, size_t floor, double limit_ms) {
        const char* const no = "the driver did not give the pages";
        const auto start = std::chrono::steady_clock::now();
        const auto late = [&]() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() > limit_ms; };
        CUdevice dev = 0;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        size_t least = 0;
        if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) return no;
        prop.location.id = dev;
        if (cuMemGetAllocationGranularity(&least, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || least != page_sort::kPageBytes) return no;
        handles_.reserve(most);
        if (cuMemAddressReserve(&base_, most * page_sort::kPageBytes, 0, 0, 0) != CUDA_SUCCESS) return no;
        reserved_ = most * page_sort::kPageBytes;
        while (handles_.size() < most) {
            if (handles_.size() % kLookEvery == 0) { // with access given first: page and access tables cost 3 % on top
                if (!open_to_gpu(dev)) return no;
                if (available_bytes() < floor + std::min(kLookEvery, most - handles_.size()) * (page_sort::kPageBytes + kTableBytes)) break;
                if (late()) return kLate;
            }
            CUmemGenericAllocationHandle h = 0;
            const CUresult e = cuMemCreate(&h, page_sort::kPageBytes, &prop, 0);
            if (e == CUDA_ERROR_OUT_OF_MEMORY) break;
            if (e != CUDA_SUCCESS) return no;
            handles_.push_back(h);
            if (cuMemMap(base_ + mapped_, page_sort::kPageBytes, 0, h, 0) != CUDA_SUCCESS) return no;
            mapped_ += page_sort::kPageBytes;
        }
        if (!open_to_gpu(dev)) return no;
        if (late()) return kLate;
        return handles_.size() * 10 >= most * 9 ? "" : "only a part of the free memory could be taken"; // sorting a part leaves the rest as it was
    }

    // Back to the driver in this order (every page once). false: something is still there, and stays until the process ends.
    bool give_back(const std::vector<size_t>& order) {
        if (mapped_) { if (cuMemUnmap(base_, mapped_) != CUDA_SUCCESS) return false; mapped_ = 0; }
        if (reserved_) { if (cuMemAddressFree(base_, reserved_) != CUDA_SUCCESS) return false; reserved_ = 0; }
        for (const size_t i : order) { if (cuMemRelease(handles_[i]) != CUDA_SUCCESS) return false; }
        return true;
    }

    const void* base() const noexcept { return reinterpret_cast<const void*>(base_); }
    size_t size() const noexcept { return handles_.size(); }

private:
    static constexpr const char* kLate = "taking the pages took too long"; // the memory is in small pieces
    // The GPU may use what was mapped since the last call.
    bool open_to_gpu(CUdevice dev) {
        if (open_ == mapped_) return true;
        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = dev;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (cuMemSetAccess(base_ + open_, mapped_ - open_, &access, 1) != CUDA_SUCCESS) return false;
        open_ = mapped_;
        return true;
    }
    CUdeviceptr base_ = 0;
    size_t      mapped_ = 0, open_ = 0, reserved_ = 0;
    std::vector<CUmemGenericAllocationHandle> handles_;
};

// Puts all free memory but `leave_bytes` in order. The GPU has to be idle, a CUDA context current, and nobody else may take
// memory meanwhile: if the free memory falls below `leave_bytes` anyway, everything goes back at once. About 2 s to take
// 100 GiB, 3 s to sort and 1 s to give back.
// `go_on` is asked once, when the memory is taken. kSorted: there are long stretches of one kind now.
inline Result sort_free_memory(size_t leave_bytes, double limit_ms, Order order, bool (*go_on)() noexcept = nullptr) {
    Result r;
    const auto now = []() { return std::chrono::steady_clock::now(); };
    const auto ms  = [&now](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(now() - t).count(); };
    const auto enough = [](const void* leave) { return available_bytes() >= *static_cast<const size_t*>(leave); };
    std::unique_ptr<Pages> pages;
    std::vector<size_t> back;
    try {
        const size_t floor = leave_bytes > SIZE_MAX - kSpareBytes ? SIZE_MAX : leave_bytes + kSpareBytes, available = available_bytes(), most = available > floor ? (available - floor) / (page_sort::kPageBytes + kTableBytes) : 0;
        std::vector<uint8_t> kinds(most, page_sort::kUnknown);
        std::vector<size_t> list[3];
        for (auto& l : list) l.reserve(most);
        back.reserve(most); // from here to the giving back only the sorting takes host memory, and it catches that itself
        pages = std::make_unique<Pages>();
        auto t = now();
        if (most < static_cast<size_t>(page_sort::kMinPages)) r.why = "too little free memory";
        else r.why = pages->take(most, floor, kTakeMs);
        if (!*r.why && go_on && !go_on()) r.why = "somebody else uses the GPU";
        r.take_ms = ms(t);
        r.available = available_bytes();
        r.pages = pages->size();
        if (!*r.why && !page_sort::sort_pages(pages->base(), pages->size(), limit_ms, kinds.data(), &r.sort, nullptr, {}, enough, &leave_bytes)) r.why = r.sort.why;
        const bool sorted = !*r.why && !r.sort.one_kind;
        t = now();
        if (sorted) for (size_t i = 0; i < pages->size(); ++i) list[kinds[i]].push_back(i);
        if (!sorted) for (size_t i = 0; i < pages->size(); ++i) back.push_back(i);
        else if (order == Order::kTurns) {
            for (size_t i = 0; i < std::max(list[1].size(), list[2].size()); ++i)
                for (int k = 1; k <= 2; ++k) if (i < list[k].size()) back.push_back(list[k][i]);
            back.insert(back.end(), list[0].begin(), list[0].end());
        } else {
            const int first = order == Order::kOneThenTwo ? 1 : 2;
            for (const int k : {first, 0, 3 - first}) back.insert(back.end(), list[k].begin(), list[k].end()); // the unknown ones at the border
        }
        if (r.sort.broken) { r.state = State::kBroken; r.why = "the GPU does not answer"; }
        else if (!pages->give_back(back)) { r.state = State::kBroken; r.why = "the driver did not take the memory back"; }
        else r.state = sorted ? State::kSorted : !*r.why ? State::kNotNeeded : State::kNotDone;
        r.give_ms = ms(t);
    } catch (const std::bad_alloc&) { r.why = "no host memory"; } // only before anything is taken
    if (r.state == State::kBroken) (void)pages.release(); // the driver takes all of it back when the process ends
    static const char* const text[] = {"put in order", "left as it is, one kind", "not put in order", "NOT GIVEN BACK"};
    std::fprintf(stderr, "[ds41_pages] free memory %s: %zu MiB taken in %.2f s, %zu MiB left, given back in %.2f s%s%s\n", text[static_cast<int>(r.state)],
                 r.pages * (page_sort::kPageBytes >> 20), r.take_ms * 1e-3, r.available >> 20, r.give_ms * 1e-3, *r.why ? " | " : "", r.why);
    return r;
}

} // namespace ds41::sort_memory
