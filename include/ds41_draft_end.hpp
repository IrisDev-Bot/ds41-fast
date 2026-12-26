#pragma once

// include/ds41_draft_end.hpp: never verify the row that would read a drafted end of the answer.
//
// Row j of a verify pass reads draft j - 1 and gives the token at the place of draft j. So the row in front of a drafted
// end token already says whether the answer ends there. The rows behind it count only if it does, and then nothing more is
// emitted. They read the end token and what the drafter made up after it, whose experts are often on the SSD: one row less
// was 412 -> 216 ms for the last pass of a short tool call on one Spark.
//
// The end token stays the last draft that the pass checks, so the acceptance statistics learn what they learnt before. With
// greedy and shared-Gumbel verification the token of a row depends on its context, the seed and the position alone, so the
// text and the committed state do not change. Exact `token` and `block` verification keep all rows: there the output
// depends on how many drafts are tested. `ignore_eos` keeps them too, because the answer goes on behind the end token.

#include "ds41_config.h"

#include <cstdint>

namespace ds41::draft_end {

// How many of `drafts` tokens come before the first end token. `token(j)` is draft j.
template <class Token>
constexpr int32_t before_end(int32_t drafts, Token&& token) {
    int32_t n = 0;
    while (n < drafts && token(n) != kEosTokenId) ++n;
    return n;
}

} // namespace ds41::draft_end
