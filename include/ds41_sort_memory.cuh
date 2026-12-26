#pragma once

// ============================================================================
// include/ds41_sort_memory.cuh: memory of one kind from a plain cudaMalloc
//
// The 2 MiB pages of a GB10 are of two kinds, and memory of one kind is read about 9 % faster than a mix (see
// ds41_page_sort.hpp). The driver hands out first what was given back last, roughly in that order. So SortedMemory takes the
// free memory page by page, finds the kind of each, and for every large allocation it gives back just as many pages of one
// kind and calls cudaMalloc at once. sort_free_memory gives everything back kind after kind, for who allocates later: that
// comes in long stretches of one kind too, but other users of memory in between fray them.
//
// Held pages cost 58 KiB of tables each (3 %), what comes from cudaMalloc does not. Nothing is written, no root rights, no
// files. If the process ends in the middle, the driver takes everything back. Linux gives file cache away for it, as it does
// for every large allocation.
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

    // No mapping any more, the pages are still held. false: something is still there, and stays until the process ends.
    bool unmap() {
        if (mapped_) { if (cuMemUnmap(base_, mapped_) != CUDA_SUCCESS) return false; mapped_ = open_ = 0; }
        if (reserved_) { if (cuMemAddressFree(base_, reserved_) != CUDA_SUCCESS) return false; reserved_ = 0; }
        return true;
    }
    // Page i back to the driver, after unmap(). Every page once.
    bool give_back(size_t i) { return cuMemRelease(handles_[i]) == CUDA_SUCCESS; }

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

// The free memory of a Spark, sorted by kind and held page by page.
class SortedMemory {
public:
    SortedMemory() = default;
    SortedMemory(const SortedMemory&) = delete;
    SortedMemory& operator=(const SortedMemory&) = delete;
    ~SortedMemory() { (void)end(); }

    // Takes all free memory but `leave_bytes` and sorts it. The GPU has to be idle, a CUDA context current, and nobody else may
    // take memory meanwhile: if the free memory falls below `leave_bytes` anyway, everything goes back at once. About 2 s to
    // take 100 GiB and 3 s to sort. `go_on` is asked once, when the memory is taken.
    // kSorted: the pages are held until malloc() and end(). Any other state: nothing is held, malloc() is a plain cudaMalloc.
    // kBroken: the process has to end.
    Result take(size_t leave_bytes, double limit_ms, bool (*go_on)() noexcept = nullptr) {
        if (pages_) return fail("taken already");
        const auto enough = [](const void* leave) { return available_bytes() >= *static_cast<const size_t*>(leave); };
        try {
            const size_t floor = leave_bytes > SIZE_MAX - kSpareBytes ? SIZE_MAX : leave_bytes + kSpareBytes, available = available_bytes();
            const size_t most = available > floor ? (available - floor) / (page_sort::kPageBytes + kTableBytes) : 0;
            if (most < static_cast<size_t>(page_sort::kMinPages)) return fail("too little free memory");
            std::vector<uint8_t> kinds(most, page_sort::kUnknown);
            for (auto& l : list_) l.reserve(most);
            pages_ = std::make_unique<Pages>(); // from here on only the sorting takes host memory, and it catches that itself
            const auto start = std::chrono::steady_clock::now();
            const char* why = pages_->take(most, floor, kTakeMs);
            if (!*why && go_on && !go_on()) why = "somebody else uses the GPU";
            result_.take_ms = since(start);
            result_.available = available_bytes();
            result_.pages = pages_->size();
            if (!*why && !page_sort::sort_pages(pages_->base(), pages_->size(), limit_ms, kinds.data(), &result_.sort, nullptr, {}, enough, &leave_bytes)) why = result_.sort.why;
            const bool sorted = !*why && !result_.sort.one_kind;
            for (size_t i = pages_->size(); i > 0; --i) list_[sorted ? kinds[i - 1] : 0].push_back(i - 1); // given back from the end
            if (result_.sort.broken) return broken("the GPU does not answer");
            if (!pages_->unmap()) return broken("the driver did not unmap the memory");
            result_.state = sorted ? State::kSorted : !*why ? State::kNotNeeded : State::kNotDone;
            result_.why = why;
            if (!sorted) (void)end();
        } catch (const std::bad_alloc&) { return fail("no host memory"); } // only before anything is taken
        return result_;
    }

    size_t held_bytes() const noexcept { return (list_[0].size() + list_[1].size() + list_[2].size()) * page_sort::kPageBytes; }
    const Result& result() const noexcept { return result_; }

    // A plain cudaMalloc that gets memory of one kind, as long as there is enough. It stays with a kind until that is used up,
    // so in a row of allocations the kind changes once. If the driver has no memory, everything goes back and it is asked once
    // more: this never fails where a plain cudaMalloc would not. Not thread-safe, nobody else may allocate at the same moment.
    cudaError_t malloc(void** p, size_t bytes) {
        const size_t need = (bytes + page_sort::kPageBytes - 1) / page_sort::kPageBytes;
        if (list_[kind_].size() < need && list_[3 - kind_].size() > list_[kind_].size()) kind_ = 3 - kind_;
        size_t left = need;
        for (const int k : {kind_, 0, 3 - kind_}) if (!release(k, left)) return cudaErrorMemoryAllocation; // broken: the process has to end
        const cudaError_t e = cudaMalloc(p, bytes);
        if (e == cudaSuccess || held_bytes() == 0) return e;
        (void)cudaGetLastError();
        return end().state == State::kBroken ? e : cudaMalloc(p, bytes);
    }

    // Gives back what is left, kind after kind (the unknown pages between them) or in turn.
    Result end(Order order = Order::kOneThenTwo) {
        if (!pages_ || result_.state == State::kBroken) return result_;
        const auto start = std::chrono::steady_clock::now();
        const int first = order == Order::kTwoThenOne ? 2 : 1;
        bool ok = true;
        if (order == Order::kTurns) while (ok && (!list_[1].empty() || !list_[2].empty())) { size_t one = 1, two = 1; ok = release(1, one) && release(2, two); }
        for (const int k : {first, 0, 3 - first}) { size_t all = list_[k].size(); ok = ok && release(k, all); }
        result_.give_ms = since(start);
        if (!ok) return broken("the driver did not take the memory back");
        pages_.reset();
        static const char* const text[] = {"sorted", "left as it is, one kind", "not sorted"};
        std::fprintf(stderr, "[ds41_pages] free memory %s: %zu MiB taken in %.2f s, %zu MiB left meanwhile, rest given back in %.2f s%s%s\n", text[static_cast<int>(result_.state)],
                     result_.pages * (page_sort::kPageBytes >> 20), result_.take_ms * 1e-3, result_.available >> 20, result_.give_ms * 1e-3, *result_.why ? " | " : "", result_.why);
        return result_;
    }

private:
    static double since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
    Result fail(const char* why) { result_.state = State::kNotDone; result_.why = why; std::fprintf(stderr, "[ds41_pages] free memory not sorted: %s\n", why); return result_; }
    Result broken(const char* why) {
        result_.state = State::kBroken; result_.why = why;
        for (auto& l : list_) l.clear();
        (void)pages_.release(); // the driver takes all of it back when the process ends
        std::fprintf(stderr, "[ds41_pages] free memory NOT GIVEN BACK, this process has to end: %s\n", why);
        return result_;
    }
    // Up to `count` pages of a kind back to the driver, count is what is missing then.
    bool release(int kind, size_t& count) {
        auto& l = list_[kind];
        for (; count > 0 && !l.empty(); --count) {
            const size_t i = l.back();
            l.pop_back();
            if (!pages_->give_back(i)) { (void)broken("the driver did not take a page back"); return false; }
        }
        return true;
    }

    std::unique_ptr<Pages> pages_;
    std::vector<size_t>    list_[3]; // pages that are held: unknown, kind 1, kind 2
    int                    kind_ = 1;
    Result                 result_;
};

// Puts all free memory but `leave_bytes` in order for whoever allocates next: see SortedMemory::take.
inline Result sort_free_memory(size_t leave_bytes, double limit_ms, Order order, bool (*go_on)() noexcept = nullptr) {
    SortedMemory memory;
    const Result r = memory.take(leave_bytes, limit_ms, go_on);
    return r.state == State::kSorted ? memory.end(order) : r;
}

} // namespace ds41::sort_memory
