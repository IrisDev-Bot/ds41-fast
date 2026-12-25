#pragma once
// ============================================================================
// include/ds41_image_window.hpp: image rows chunk by chunk (ds41_engine_submit_image_source).
//
// A submit with ds41_engine_submit_images() brings all image rows at once, so one request may
// need at most 32 images and 16,384 image rows. With a source the engine asks for the pictures
// itself, right before the prefill chunk that reads them, and frees their rows behind it. The
// memory then depends on the chunk and not on the conversation, and only the context limits the
// number of pictures.
//
// Pure C++17, host-tested (tests/test_image_window_host.cpp).
// ============================================================================

#include "ds41_fast.h"
#include "ds41_prefix_image.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

namespace ds41::image_window {

// Pictures the source opens at once: enough for one per rank with DS41_VISION_DP, and at most ~86 MiB of patches.
// A multiple of the ranks, so that none of them waits: 4, 4, 3 and 4 for one to four ranks.
inline constexpr uint32_t kOpenAtOnce = 4u;
inline constexpr uint32_t portion(uint32_t world) noexcept {
    return world >= 1u && world <= kOpenAtOnce ? kOpenAtOnce / world * world : 1u;
}

// The images [first, last) and their rows. An image that crosses a border of [lo, hi) belongs to it with all its rows.
struct Window {
    size_t first = 0u, last = 0u;
    size_t rows = 0u;
    bool empty() const noexcept { return first == last; }
};

inline Window window(const prefix_image::Marks& m, int64_t lo, int64_t hi) noexcept {
    Window w;
    while (w.first < m.size() && m[w.first].end() <= lo) ++w.first;
    for (w.last = w.first; w.last < m.size() && m[w.last].start < hi; ++w.last) w.rows += static_cast<size_t>(m[w.last].len);
    return w;
}

// Rows of the largest window of `chunk` positions at or behind `start`, wherever the chunks begin.
inline size_t largest_window_rows(const prefix_image::Marks& m, int32_t start, int32_t chunk) noexcept {
    size_t most = 0u, rows = 0u, last = 0u;
    for (size_t first = 0u; first < m.size(); ++first) {
        if (m[first].end() <= start) {
            last = first + 1u;
            continue;
        }
        // The last chunk position that still reads this image begins at its last row.
        const int64_t hi = std::max<int64_t>(start, m[first].end() - 1) + chunk;
        for (; last < m.size() && m[last].start < hi; ++last) rows += static_cast<size_t>(m[last].len);
        most = std::max(most, rows);
        rows -= static_cast<size_t>(m[first].len);
    }
    return most;
}

// Bytes of image rows over all requests, against vision::kVisionMaxOutstandingSlabBytes. The rows of a submit with all
// images stay until its prefill is over. Of the prompts with a source only one has rows at a time, because a chunk that has
// started runs to its end before another prompt goes on: they count as the largest of their windows.
struct RowBytes {
    uint64_t held = 0u, window = 0u;
    void add(uint64_t bytes, bool source) noexcept {
        if (source) window = std::max(window, bytes);
        else held += bytes;
    }
    uint64_t total() const noexcept { return held + window; }
};

// The images of one prompt and the callbacks of the caller, which are released with it.
class Source {
public:
    explicit Source(const ds41_image_source_t& cb) noexcept : cb_(cb) {}
    Source(const Source&) = delete;
    Source& operator=(const Source&) = delete;
    ~Source() { cb_.release(cb_.ctx); }

    void describe(const ds41_image_ref_t* images, size_t n) {
        refs_.assign(images, images + n);
        for (auto& im : refs_) take(im, ds41_image_ref_t{});
    }

    // Opens the images of `w` in portions. `load(images, n, row)` gets each portion with its first row in the window.
    template <typename Load>
    ds41_status_t read(const Window& w, uint32_t world, Load&& load) const {
        size_t row = 0u;
        for (size_t first = w.first; first < w.last;) {
            const size_t n = std::min<size_t>(portion(world), w.last - first);
            std::vector<ds41_image_ref_t> part(refs_.begin() + static_cast<std::ptrdiff_t>(first),
                                               refs_.begin() + static_cast<std::ptrdiff_t>(first + n));
            ds41_status_t st = cb_.open(cb_.ctx, first, n, part.data());
            if (st == DS41_OK) {
                for (size_t i = 0u; i < n; ++i) {
                    ds41_image_ref_t im = refs_[first + i];
                    take(im, part[i]);
                    part[i] = im;
                    if (!im.patches_f32 && !im.features_bf16) st = DS41_ERR_IMAGE_DATA;
                }
            }
            if (st == DS41_OK) {
                try {
                    st = load(part.data(), n, row);
                } catch (const std::bad_alloc&) {
                    st = DS41_ERR_OOM_FLOOR;
                }
            }
            cb_.close(cb_.ctx, first, n, part.data(), st);
            if (st != DS41_OK) return st;
            for (const auto& im : part) row += im.span_len;
            first += n;
        }
        return DS41_OK;
    }

private:
    // The pixels and nothing else: grid and position are those of the submit.
    static void take(ds41_image_ref_t& im, const ds41_image_ref_t& from) noexcept {
        im.patches_f32 = from.patches_f32;
        im.features_bf16 = from.features_bf16;
        im.features_out = from.features_out;
        im.flags = from.flags;
        im.result = 0u;
    }

    ds41_image_source_t cb_;
    std::vector<ds41_image_ref_t> refs_; // all images of the prompt, without pixel data
};

} // namespace ds41::image_window
