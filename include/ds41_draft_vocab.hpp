#pragma once

// ============================================================================
// include/ds41_draft_vocab.hpp - smaller vocabulary for the DSpark drafter (DS41_DRAFT_VOCAB). One and two nodes.
//
// The drafter reads the 4-bit plane of the LM head once per draft and the INT8 Markov table once per draft token. 38 %
// of these rows are tokens of scripts that a text in Latin letters never uses. At start each rank copies the other rows
// of its shard side by side. While no request of a draft batch writes in another script, the drafter reads the copies:
// the same kernels, fewer rows. Which ids are kept follows from the tokenizer and Unicode (tools/make_draft_vocab.py).
//
// What changes. A draft never proposes a dropped token, and the drop leaves its small share of the probability to the
// others. Drafts only guess: with Shared-Gumbel verification every output token comes from the scan of the target over
// the whole vocabulary, so the text has the same bits. Exact Token and Block verification keep the full drafter.
//
// Back to all rows. Every rank remembers per request where it last fed a dropped token. For kWindow tokens behind it
// drafts use the whole vocabulary. The choice may differ between ranks: the exchanged packets have the same size, and
// all ranks merge the same gathered bytes.
//
// No CUDA types: tests/test_draft_vocab_host.cpp covers all of it. Kernels: src/runtime/16d_draft_vocab.cuh.
// ============================================================================

#include "ds41_draft_vocab_ids.hpp"
#include "ds41_nvme_offload_spec.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace ds41::draft_vocab {

inline constexpr int kIds    = static_cast<int>(sizeof(kKeptBits) / sizeof(kKeptBits[0])) * 32;
inline constexpr int kWindow = 256; // tokens behind a dropped one that are drafted from the whole vocabulary
inline constexpr int kTile   = 8;   // rows per tile of the 4-bit plane
static_assert(kIds == 129280);

// Unknown ids count as kept: they are not evidence of another script.
inline constexpr bool kept(int32_t id) noexcept {
    return id < 0 || id >= kIds || (kKeptBits[id >> 5] >> (id & 31) & 1u) != 0u;
}

// Pick: a comparison inside one server. The lowest two bits of the seed of a request choose: 0 and 1 take turns in blocks
// of 64 positions (1 swaps the blocks), 2 is the smaller vocabulary, 3 the whole one.
enum class Mode : uint8_t { Off, On, Pick };
inline constexpr int kBlockLog2 = 6;

inline constexpr Mode parse_mode(const char* v, int world_size) noexcept {
    if (!tp::uses_nvme_offload(world_size) || v == nullptr || v[0] == '\0' || v[1] != '\0') return Mode::Off;
    return v[0] == '1' ? Mode::On : v[0] == '2' ? Mode::Pick : Mode::Off;
}
inline Mode env_mode(int world_size) noexcept { return parse_mode(std::getenv("DS41_DRAFT_VOCAB"), world_size); }

inline constexpr bool in_turn(Mode mode, int32_t position, uint64_t seed) noexcept {
    const uint64_t block = (seed & 2u) != 0u ? 0u : static_cast<uint64_t>(position) >> kBlockLog2;
    return mode == Mode::On || (mode == Mode::Pick && ((block ^ seed) & 1u) == 0u);
}

// The kept rows of a shard, ascending, so that equal scores keep their order. Whole tiles: the last ones are filled up
// with the lowest dropped rows. Empty if the shard is not part of this vocabulary.
inline std::vector<int32_t> shard_rows(int first_id, int rows) {
    std::vector<int32_t> out;
    if (first_id < 0 || rows <= 0 || rows % kTile != 0 || first_id > kIds - rows) return out;
    out.reserve(static_cast<size_t>(rows));
    for (int v = 0; v < rows; ++v) if (kept(first_id + v)) out.push_back(v);
    for (int v = 0; v < rows && out.size() % kTile != 0; ++v) if (!kept(first_id + v)) out.push_back(v);
    std::sort(out.begin(), out.end());
    return out;
}

// The copies of one rank, in device memory.
struct Tables {
    uint8_t*       block = nullptr;     // owns all of the memory below
    const uint8_t* coarse = nullptr;    // [rows / 8 tiles] 4-bit plane of the LM head
    const int8_t*  mk_w = nullptr;      // [rows, D_mk] INT8 Markov table
    const float*   mk_sc = nullptr;     // [rows]
    const float*   row_scale = nullptr; // [rows] of the INT8 LM head
    const int32_t* row_ids = nullptr;   // [rows] row of the shard
    int            rows = 0;            // 0: not active

    static constexpr size_t bytes(int rows, int plane_row_bytes, int D_mk) noexcept {
        return static_cast<size_t>(rows) * (static_cast<size_t>(plane_row_bytes) + static_cast<size_t>(D_mk) + 3 * sizeof(int32_t));
    }
};

// Per slot: the position of the last dropped token among the rows it fed to the target.
class Follow {
public:
    void reset(int slots) { last_.assign(static_cast<size_t>(std::max(slots, 0)), Last{}); }

    // `epoch_of(slot)` counts the requests of a slot. No tokens (a forward pass over embeddings): nothing to learn.
    template <class EpochOf>
    void note(const int32_t* slots, const int32_t* tokens, const int32_t* positions, int rows, EpochOf&& epoch_of) noexcept {
        if (last_.empty() || slots == nullptr || tokens == nullptr || positions == nullptr) return;
        for (int m = 0; m < rows; ++m) {
            if (kept(tokens[m]) || slots[m] < 0 || static_cast<size_t>(slots[m]) >= last_.size()) continue;
            last_[static_cast<size_t>(slots[m])] = {epoch_of(slots[m]), positions[m], true};
        }
    }

    // `position`: of the last known token. Rejected drafts were fed too, so the remembered position can lie ahead of it.
    // Far away on either side it belongs to another part of the text.
    bool small_ok(int32_t slot, int32_t position, uint64_t epoch) const noexcept {
        if (slot < 0 || static_cast<size_t>(slot) >= last_.size()) return false;
        const Last& l = last_[static_cast<size_t>(slot)];
        const int64_t back = static_cast<int64_t>(position) - l.position;
        return !l.any || l.epoch != epoch || back <= -kWindow || back >= kWindow;
    }

private:
    struct Last { uint64_t epoch = 0; int32_t position = 0; bool any = false; };
    std::vector<Last> last_;
};

} // namespace ds41::draft_vocab
