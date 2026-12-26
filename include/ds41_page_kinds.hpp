#pragma once
// ============================================================================
// Everything a layer reads in memory pages of one kind (DS41_PAGE_KINDS)
//
// The 2 MiB pages of a GB10 are of two kinds, about half each, probably the two ranks of its memory chips. Pages of one
// kind read together arrive at 257 to 259 GB/s, both kinds mixed at 234. The driver hands them out as they come, after
// some days mixed everywhere. src/ds41_page_kinds.cu takes the pages of a slab one by one, finds the kind of each and maps
// them so that each layer has one kind. The addresses stay contiguous, only physical pages change places, no byte of a
// weight does. If anything fails the slab comes from cudaMalloc.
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
inline constexpr int    kDraft     = kLayers; // the draft model, and from here on its experts, one number per draft layer
inline constexpr int    kCold      = -1;      // not read by decode

// DS41_PAGE_KINDS: 1 = on, 0 or unset = off.
inline bool enabled(const char* env) noexcept { return env != nullptr && std::atoi(env) != 0; }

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
        if (s.layer == kCold) continue;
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

// kind[i]: 1 or 2 for each page of memory, 0 if unknown. Returns the page of memory for each place. The first half of the
// layers wants kind 1, the second kind 2. The two layers in the middle choose last, so where the halves do not fit only
// one layer is mixed. Then the draft model takes the kind that has more left, and places that nobody reads take the rest.
inline std::vector<uint32_t> place(const std::vector<uint8_t>& kind, const std::vector<int>& layer) {
    std::array<std::vector<uint32_t>, 3> pile;
    for (size_t i = kind.size(); i-- > 0u;) pile[kind[i]].push_back(static_cast<uint32_t>(i));
    int last = kCold;
    for (const int l : layer) last = std::max(last, l);
    std::vector<std::vector<uint32_t>> places(static_cast<size_t>(std::max(last, kLayers - 1)) + 1u);
    std::vector<uint32_t> cold, out(layer.size());
    for (size_t p = 0; p < layer.size(); ++p) (layer[p] < 0 ? cold : places[static_cast<size_t>(layer[p])]).push_back(static_cast<uint32_t>(p));
    const auto fill = [&](const std::vector<uint32_t>& to, size_t want) {
        for (const uint32_t p : to) {
            size_t k = want;
            if (pile[k].empty()) k = want == 0u ? 1u : 3u - want;
            if (pile[k].empty()) k = want == 0u ? 2u : 0u;
            auto& from = pile[k];
            out[p] = from.back();
            from.pop_back();
        }
    };
    for (int l = 0; l < kLayers / 2; ++l) {
        fill(places[static_cast<size_t>(l)], 1u);
        fill(places[static_cast<size_t>(kLayers - 1 - l)], 2u);
    }
    for (size_t l = kDraft; l < places.size(); ++l) fill(places[l], pile[1].size() >= pile[2].size() ? 1u : 2u);
    fill(cold, 0u);
    return out;
}

// Layers that got both kinds.
inline int mixed_layers(const std::vector<uint8_t>& kind, const std::vector<int>& layer, const std::vector<uint32_t>& at) {
    std::vector<unsigned> seen;
    for (size_t p = 0; p < layer.size(); ++p) {
        if (layer[p] < 0) continue;
        seen.resize(std::max(seen.size(), static_cast<size_t>(layer[p]) + 1u), 0u);
        seen[static_cast<size_t>(layer[p])] |= kind[at[p]];
    }
    return static_cast<int>(std::count(seen.begin(), seen.end(), 3u));
}

// ---- src/ds41_page_kinds.cu ----

// `bytes` of device memory at one address range, mapped so that each layer of `spans` has pages of one kind. Null if
// anything failed: then nothing is held any more and the caller takes cudaMalloc. Goes back with release().
void* alloc(size_t bytes, const std::vector<Span>& spans, int rank, const char* what);
void  release(void* p);

} // namespace ds41::page_kinds
