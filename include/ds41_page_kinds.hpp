#pragma once
// ============================================================================
// Everything a layer reads in memory pages of one kind (DS41_PAGE_KINDS)
//
// The 2 MiB pages of a GB10 are of two kinds, about half each, probably the two ranks of its memory chips. Pages of one
// kind read together arrive at 257 to 259 GB/s, both kinds mixed at 234. The driver hands them out as they come, after
// some days mixed everywhere. src/ds41_page_kinds.cu takes the pages that decode steps read one by one, finds the kind of
// each and maps them so that each layer has one kind. The addresses stay contiguous, only physical pages change places, no
// byte of a weight does. The rest of a slab comes in large pieces: a handle of 2 MiB costs 24 to 38 KiB of kernel memory.
//
// This part has no CUDA in it: which page goes where.
// ============================================================================
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

namespace ds41::page_kinds {

inline constexpr size_t kPageBytes = size_t{2} << 20;
inline constexpr int    kLayers    = 40;
inline constexpr int    kDraft     = kLayers; // the draft model and the LM head
inline constexpr int    kCold      = -1;      // not read by decode, or not worth a handle for each page

inline constexpr size_t kHandleBytes = size_t{38} << 10; // kernel memory for one page with its own handle, at most

// DS41_PAGE_KINDS: 0 or unset = off, 1 = the dense weights and the draft matrices, 2 = the experts as well.
inline int mode(const char* env) noexcept { return env != nullptr ? std::clamp(std::atoi(env), 0, 2) : 0; }

// A part of a slab that decode steps read together.
struct Span {
    size_t at    = 0u;
    size_t bytes = 0u;
    int    layer = kCold;
};

inline size_t pages_for(size_t bytes) noexcept { return (bytes + kPageBytes - 1u) / kPageBytes; }

// For each page of the slab the layer that has the most bytes in it. The spans do not overlap.
inline std::vector<int> layers_of(size_t slab_bytes, std::vector<Span> spans) {
    std::vector<int> out(pages_for(slab_bytes), kCold);
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.at < b.at; });
    std::vector<std::pair<int, size_t>> in_page; // layer, bytes
    size_t page = 0u;
    const auto finish = [&] {
        const auto most = std::max_element(in_page.begin(), in_page.end(), [](auto& a, auto& b) { return a.second < b.second; });
        if (most != in_page.end()) out[page] = most->first;
        in_page.clear();
    };
    for (const Span& s : spans) {
        if (s.layer < 0 || s.layer > kDraft) continue;
        const size_t end = std::min(s.at + s.bytes, slab_bytes);
        for (size_t at = s.at; at < end;) {
            const size_t p = at / kPageBytes, n = std::min(end, (p + 1u) * kPageBytes) - at;
            if (p != page) { finish(); page = p; }
            const auto same = std::find_if(in_page.begin(), in_page.end(), [&](auto& x) { return x.first == s.layer; });
            if (same != in_page.end()) same->second += n; else in_page.push_back({s.layer, n});
            at += n;
        }
    }
    finish();
    return out;
}

// kind[i]: 1 or 2 for each page of memory, 0 if unknown. layer[p]: 0 to kDraft for each place. Returns the page of memory for
// each place. Layers from the front take kind 1, layers from the back kind 2. When one kind runs out, the layers in the middle
// take the other, so the border lies where the memory puts it, one layer is mixed and no page is left over. The draft model
// comes last and takes the kind that has more left.
inline std::vector<uint32_t> place(const std::vector<uint8_t>& kind, const std::vector<int>& layer) {
    std::array<std::vector<uint32_t>, 3> pile;
    for (size_t i = kind.size(); i-- > 0u;) pile[kind[i]].push_back(static_cast<uint32_t>(i));
    std::array<std::vector<uint32_t>, kLayers + 1> places;
    for (size_t p = 0; p < layer.size(); ++p) places[static_cast<size_t>(layer[p])].push_back(static_cast<uint32_t>(p));
    std::vector<uint32_t> out(layer.size());
    const auto fill = [&](int l, size_t want) {
        for (const uint32_t p : places[static_cast<size_t>(l)]) {
            size_t k = want;
            if (pile[k].empty()) k = 3u - want;
            if (pile[k].empty()) k = 0u;
            out[p] = pile[k].back();
            pile[k].pop_back();
        }
    };
    for (int l = 0; l < kLayers / 2; ++l) {
        fill(l, 1u);
        fill(kLayers - 1 - l, 2u);
    }
    fill(kDraft, pile[1].size() >= pile[2].size() ? 1u : 2u);
    return out;
}

// The first layer that takes kind 2, for layers that take their pages one after the other from piles of these sizes.
inline int border_of(const std::array<size_t, kLayers>& bytes, size_t kind1, size_t kind2) noexcept {
    size_t all = 0u, sum = 0u;
    for (const size_t b : bytes) all += b;
    const double first = static_cast<double>(all) * static_cast<double>(kind1) / static_cast<double>(std::max<size_t>(kind1 + kind2, 1u));
    int l = 0;
    for (; l < kLayers; ++l) {
        sum += bytes[static_cast<size_t>(l)];
        if (static_cast<double>(sum) > first) break;
    }
    return l;
}

// Layers that got both kinds.
inline int mixed_layers(const std::vector<uint8_t>& kind, const std::vector<int>& layer, const std::vector<uint32_t>& at) {
    std::array<unsigned, kLayers + 1> seen{};
    for (size_t p = 0; p < layer.size(); ++p) seen[static_cast<size_t>(layer[p])] |= kind[at[p]];
    return static_cast<int>(std::count(seen.begin(), seen.end(), 3u));
}

// ---- src/ds41_page_kinds.cu ----

struct Slab {
    void* p    = nullptr; // null: take cudaMalloc
    bool  lost = false;   // memory could not be given back, now or before: do not start
};

// `bytes` of device memory at one address range, mapped so that each layer of `spans` has pages of one kind. Leaves at least
// keep_free_mib of the memory free, or takes nothing. The memory goes back with release().
Slab alloc(size_t bytes, const std::vector<Span>& spans, uint64_t keep_free_mib, int rank, const char* what);
void release(void* p);

// Sorted pages for memory that is filled later, layer after layer: `bytes` is the most that each layer will need. False: some
// memory could not be given back, do not start. If nothing could be sorted there is no stock, and take() says no.
bool stock(const std::array<size_t, kLayers>& bytes, uint64_t keep_free_mib, int rank);
// One page of 2 MiB for this layer, a CUmemGenericAllocationHandle that the caller gives back with cuMemRelease().
bool take(int layer, unsigned long long& handle) noexcept;
// The pages that nobody took. `taken`: the number of the others. False: some memory could not be given back, do not start.
bool give_back_rest(size_t* taken = nullptr) noexcept;

// For tests: the next `steps` calls that take or map memory work, then one fails. Negative: none fails.
void   fail_after(int steps);
void   keep_everything(bool on); // as if the driver took nothing back
size_t slabs_held();

} // namespace ds41::page_kinds
