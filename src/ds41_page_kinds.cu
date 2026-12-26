// GPU side of ds41_page_kinds.hpp: takes the pages, has them sorted (ds41_page_sort.cuh) and maps the slab.
#include "ds41_kv_vmm.hpp"
#include "ds41_page_kinds.hpp"
#include "ds41_page_sort.cuh"

#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <numeric>

namespace ds41::page_kinds {
namespace {

constexpr double kSortMs     = 3000.0;
constexpr size_t kKnownPages = 64u;

std::atomic<int>  g_steps_left{-1};
std::atomic<bool> g_keep{false}; // for tests: nothing can be given back
bool step() noexcept { return g_steps_left.load() < 0 || g_steps_left.fetch_sub(1) > 0; }

// Physical memory and the one address range it is mapped at. Owns both. What cannot be given back stays in the Store, which is
// never destroyed: the memory then belongs to the process until it ends, and nothing touches it while the GPU may still read.
class Pages {
public:
    explicit Pages(const CUmemAllocationProp& prop) : prop_(prop) {}
    Pages(const Pages&) = delete;
    Pages& operator=(const Pages&) = delete;
    ~Pages() { (void)close(); }

    uint8_t* base() const noexcept { return reinterpret_cast<uint8_t*>(base_); }
    size_t   size() const noexcept { return handles_.size(); }

    bool take(size_t bytes) {
        handles_.push_back({0u, 0u}); // first the room: a handle without an owner would be lost
        if (!step() || cuMemCreate(&handles_.back().handle, bytes, &prop_, 0u) != CUDA_SUCCESS) { handles_.pop_back(); return false; }
        handles_.back().bytes = bytes;
        return true;
    }
    // Maps the handles in this order, one after the other.
    bool map(const std::vector<uint32_t>& order) noexcept {
        size_t all = 0u;
        for (const uint32_t i : order) all += handles_[i].bytes;
        if (!step() || cuMemAddressReserve(&base_, all, kPageBytes, 0u, 0u) != CUDA_SUCCESS) { base_ = 0u; return false; }
        reserved_ = all;
        for (const uint32_t i : order) {
            if (!step() || cuMemMap(base_ + mapped_, handles_[i].bytes, 0u, handles_[i].handle, 0u) != CUDA_SUCCESS) return false;
            mapped_ += handles_[i].bytes;
        }
        CUmemAccessDesc access{};
        access.location = prop_.location;
        access.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        return step() && cuMemSetAccess(base_, mapped_, &access, 1u) == CUDA_SUCCESS;
    }
    // The memory stays, without an address. False: it still has one.
    bool unmap() noexcept {
        if (g_keep.load() || (mapped_ != 0u && cuMemUnmap(base_, mapped_) != CUDA_SUCCESS)) return false;
        mapped_ = 0u;
        if (base_ != 0u && cuMemAddressFree(base_, reserved_) != CUDA_SUCCESS) return false;
        base_ = 0u;
        return true;
    }
    // False: something is still held, and this object still knows it.
    bool close() noexcept {
        if (!unmap()) return false;
        while (!handles_.empty() && (handles_.back().bytes == 0u || cuMemRelease(handles_.back().handle) == CUDA_SUCCESS)) handles_.pop_back();
        return handles_.empty();
    }
    // The caller owns this one from now on. Only without addresses.
    CUmemGenericAllocationHandle hand_over(size_t i) noexcept {
        handles_[i].bytes = 0u;
        return handles_[i].handle;
    }

private:
    struct Handle { CUmemGenericAllocationHandle handle; size_t bytes; };
    CUmemAllocationProp prop_;
    std::vector<Handle> handles_;
    CUdeviceptr         base_     = 0u;
    size_t              reserved_ = 0u;
    size_t              mapped_   = 0u;
};

struct Store {
    std::mutex                          lock;
    bool                                lost = false; // something could not be given back: no more memory from here
    std::vector<std::unique_ptr<Pages>> slabs;
    page_sort::Known                    known; // pages of the first slab: the next slabs number the kinds as it does
    const uint8_t*                      known_from = nullptr;
    std::unique_ptr<Pages>              stock;       // pages for take()
    std::array<std::vector<uint32_t>, 3> pile;       // of the stock, by kind
    int                                 border = 0;  // layers below it take kind 1
    size_t                              taken  = 0u; // pages of the stock
};
Store& store() { static Store& s = *new Store; return s; }

struct Failed { const char* why; };
void need(bool ok, const char* why) { if (!ok) throw Failed{why}; }

// cuMemCreate does not refuse memory that is not there: Linux would end processes instead.
void room_for(size_t pages, size_t handles, uint64_t keep_free_mib) {
    uint64_t free_mib = 0u;
    need(ds41::kv_vmm::read_proc_memavailable_mib_noalloc(free_mib) &&
         free_mib >= keep_free_mib + ((pages * kPageBytes + handles * kHandleBytes) >> 20), "not enough free memory");
}

CUmemAllocationProp on_this_gpu() {
    CUdevice dev = 0;
    // cudaFree(nullptr) makes the CUDA context of this thread, if it has none.
    need(cudaFree(nullptr) == cudaSuccess && cuCtxGetDevice(&dev) == CUDA_SUCCESS, "no device");
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = dev;
    return prop;
}

// Takes n pages with a handle each and finds their kinds. `later`: pages that the caller takes afterwards.
std::vector<uint8_t> sorted_pages(Pages& mem, size_t n, size_t later, uint64_t keep_free_mib, const Store& s, page_sort::Report& r) {
    need(n >= static_cast<size_t>(page_sort::kMinPages), "too few pages to sort");
    for (size_t i = 0; i < n; ++i) {
        if (i % 256u == 0u) room_for(n - i + later, n - i, keep_free_mib);
        need(mem.take(kPageBytes), "no memory");
    }
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    need(mem.map(order), "no mapping");
    std::vector<uint8_t> kind(n);
    const bool ok = page_sort::sort_pages(mem.base(), n, kSortMs, kind.data(), &r, s.known_from ? &s.known : nullptr);
    need(mem.unmap(), "no way back");
    need(ok, "two kinds could not be shown");
    need(static_cast<size_t>(r.pages[0]) * 50u <= n, "more than 2 % of the pages are unclear");
    return kind;
}

double seconds_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }

void build(Pages& slab, const std::vector<int>& layer, uint64_t keep_free_mib, int rank, const char* what, Store& s) {
    const auto start = std::chrono::steady_clock::now();
    std::vector<int> hot_layer; // of the places that get a page of their own
    for (const int l : layer) if (l != kCold) hot_layer.push_back(l);
    page_sort::Report          r;
    const std::vector<uint8_t> kind = sorted_pages(slab, hot_layer.size(), layer.size() - hot_layer.size(), keep_free_mib, s, r);

    const std::vector<uint32_t> at = place(kind, hot_layer);
    std::vector<uint32_t>       order;
    std::vector<size_t>         place_of(kind.size()); // where a page went
    for (size_t p = 0, h = 0; p < layer.size();) {
        if (layer[p] != kCold) {
            place_of[at[h]] = p++;
            order.push_back(at[h++]);
            continue;
        }
        size_t end = p;
        while (end < layer.size() && layer[end] == kCold) ++end;
        room_for(end - p, 0u, keep_free_mib);
        need(slab.take((end - p) * kPageBytes), "no memory");
        order.push_back(static_cast<uint32_t>(slab.size() - 1u));
        p = end;
    }
    need(slab.map(order), "no mapping");

    if (s.known_from == nullptr) {
        page_sort::Known known;
        for (size_t i = 0; i < kind.size(); ++i) {
            if (kind[i] == 0u) continue;
            auto& pages = known.page[kind[i] - 1];
            if (pages.size() < kKnownPages) pages.push_back(slab.base() + place_of[i] * kPageBytes);
        }
        s.known      = std::move(known);
        s.known_from = slab.base();
    }
    std::fprintf(stderr, "[ds41_memory] rank=%d %s: %zu MiB, %zu MiB of it sorted by the kind of the memory page: %d and %d pages, "
                 "%d unknown, %d layers with both kinds | one kind reads %.0f and %.0f GB/s, mixed %.0f | %.2f s\n", rank, what,
                 layer.size() * kPageBytes >> 20, kind.size() * kPageBytes >> 20, r.pages[1], r.pages[2], r.pages[0],
                 mixed_layers(kind, hot_layer, at), r.gbps[0], r.gbps[1], r.gbps[2], seconds_since(start));
}

// Runs `make` on new pages. Null if anything failed.
template <class Make>
std::unique_ptr<Pages> made(Store& s, int rank, const char* what, const Make& make) {
    const char*            why = "no host memory";
    std::unique_ptr<Pages> mem;
    try {
        s.slabs.reserve(s.slabs.size() + 1u); // room for what comes out, or for what cannot be given back
        mem = std::make_unique<Pages>(on_this_gpu());
        make(*mem);
        return mem;
    } catch (const Failed& f) {
        why = f.why;
    } catch (const std::exception&) {
    }
    if (mem != nullptr && !mem->close()) {
        s.slabs.push_back(std::move(mem));
        s.lost = true;
    }
    std::fprintf(stderr, "[ds41_memory] rank=%d %s: memory pages are not sorted by kind: %s%s\n", rank, what, why,
                 s.lost ? ", and some of the memory could not be given back" : "");
    return nullptr;
}

} // namespace

Slab alloc(size_t bytes, const std::vector<Span>& spans, uint64_t keep_free_mib, int rank, const char* what) {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    Slab out;
    if (s.lost) return {nullptr, true};
    if (auto slab = made(s, rank, what, [&](Pages& mem) { build(mem, layers_of(bytes, spans), keep_free_mib, rank, what, s); })) {
        out.p = slab->base();
        s.slabs.push_back(std::move(slab)); // made() has reserved the room
    }
    out.lost = s.lost;
    return out;
}

bool stock(const std::array<size_t, kLayers>& bytes, uint64_t keep_free_mib, int rank) {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    if (s.lost || s.stock) return !s.lost;
    const size_t all  = std::accumulate(bytes.begin(), bytes.end(), size_t{0});
    const auto   from = std::chrono::steady_clock::now();
    s.taken = 0u;
    s.stock = made(s, rank, "packed weights", [&](Pages& mem) {
        page_sort::Report          r;
        const std::vector<uint8_t> kind = sorted_pages(mem, pages_for(all), 0u, keep_free_mib, s, r);
        for (auto& p : s.pile) p.clear();
        for (size_t i = kind.size(); i-- > 0u;) s.pile[kind[i]].push_back(static_cast<uint32_t>(i));
        s.border = border_of(bytes, s.pile[1].size(), s.pile[2].size());
        std::fprintf(stderr, "[ds41_memory] rank=%d packed weights: %zu MiB sorted by the kind of the memory page: %d and %d pages, %d unknown, "
                     "layers below %d take the first kind | one kind reads %.0f and %.0f GB/s, mixed %.0f | %.2f s\n", rank, all >> 20,
                     r.pages[1], r.pages[2], r.pages[0], s.border, r.gbps[0], r.gbps[1], r.gbps[2], seconds_since(from));
    });
    return !s.lost;
}

bool take(int layer, unsigned long long& handle) noexcept {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    if (!s.stock) return false;
    const size_t want = layer < s.border ? 1u : 2u;
    for (const size_t k : {want, size_t{0}, 3u - want}) {
        if (s.pile[k].empty()) continue;
        handle = s.stock->hand_over(s.pile[k].back());
        s.pile[k].pop_back();
        ++s.taken;
        return true;
    }
    return false;
}

bool give_back_rest(size_t* taken) noexcept {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    if (taken) *taken = s.stock ? s.taken : 0u;
    for (auto& p : s.pile) p.clear();
    if (s.stock && !s.stock->close()) s.lost = true; // it stays there
    else s.stock.reset();
    return !s.lost;
}

void release(void* p) {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    const auto it = std::find_if(s.slabs.begin(), s.slabs.end(), [&](const auto& slab) { return p != nullptr && slab->base() == p; });
    if (it == s.slabs.end()) return;
    if (s.known_from == p) {
        s.known_from = nullptr;
        s.known      = {};
    }
    // cudaFree waits for the GPU, these calls do not. If the GPU no longer answers, the memory stays.
    if (cudaDeviceSynchronize() != cudaSuccess || !(*it)->close()) {
        std::fprintf(stderr, "[ds41_memory] memory with sorted pages could not be given back\n");
        s.lost = true;
        return;
    }
    s.slabs.erase(it);
}

void   fail_after(int steps) { g_steps_left.store(steps); }
void   keep_everything(bool on) { g_keep.store(on); }
size_t slabs_held() {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    return s.slabs.size();
}

} // namespace ds41::page_kinds
