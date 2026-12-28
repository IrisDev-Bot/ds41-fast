#pragma once
// One offloading rank: more chats than a decode step holds on the split path take turns (DS41_DECODE_TURNS).
//
// The split decode path has room for the missing experts of a limited number of rows (12 on one Spark). A larger step goes
// through the waves of the prefill path. It takes several times as long, and it keeps none of the experts that it reads.
// With turns such a step never runs: at most limit() chats decode in a step and the others wait in a queue.
//
//   * A chat that has had its turn goes to the back of the queue. A new chat stands behind those that wait already, but in
//     front of those that have just had a turn. So nobody waits for longer than ceil(chats ahead / limit) turns.
//   * A place that becomes free, because an answer ends or is cancelled, goes to the next chat at once.
//   * Up to the rows of the split path nothing changes: pick() then returns all chats and forgets the queue.
//
// Which chats share a step decides neither their tokens nor their seeds. Plain C++17: the engine and
// tests/test_decode_turns_host.cpp use the same code.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace ds41::decode_turns {

inline constexpr int kMaxChats  = 64;
inline constexpr int kMaxTurnMs = 10000;

inline int parse(const char* v, int most) noexcept {
    if (!v || v[0] == '\0') return 0;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    return end == v || *end != '\0' || n < 0 ? 0 : static_cast<int>(std::min<long>(n, most));
}

// DS41_DECODE_TURNS: chats per step while turns are on, 0 = off (default). Only one rank takes turns.
inline int chats(int world_size, const char* v) noexcept { return world_size == 1 ? parse(v, kMaxChats) : 0; }
// DS41_DECODE_TURN_MS: decode time of a turn, 0 = one step (default).
inline int turn_ms(const char* v) noexcept { return parse(v, kMaxTurnMs); }

class Turns {
public:
    Turns() = default;
    Turns(int chats, int turn_ms) noexcept : chats_(std::max(0, chats)), turn_ms_(std::max(0, turn_ms)) {}

    bool on() const noexcept { return chats_ > 0; }
    int  chats() const noexcept { return chats_; }
    int  turn_ms() const noexcept { return turn_ms_; }

    // Leaves in `ids` the chats of the next decode step, in the order in which they came. `split_rows`: rows of the split
    // path, 0 = no such limit. `prompts_wait`: a turn is half as long, so that two of them fit between two pieces of prefill.
    void pick(std::vector<uint64_t>& ids, uint32_t split_rows, bool prompts_wait) {
        if (!on() || split_rows == 0u || ids.size() <= split_rows) {
            queue_.clear();
            running_ = 0;
            return;
        }
        const size_t limit = std::min<size_t>(static_cast<size_t>(chats_), split_rows);
        const double most  = prompts_wait ? turn_ms_ * 0.5 : turn_ms_;
        const auto   in    = [](const std::vector<uint64_t>& v, uint64_t id) { return std::find(v.begin(), v.end(), id) != v.end(); };

        next_.clear();
        for (size_t i = 0; i < running_; ++i) { // their turn goes on
            if (in(ids, queue_[i].id) && !over(queue_[i], most)) next_.push_back(queue_[i]);
        }
        for (size_t i = running_; i < queue_.size(); ++i) { // these wait
            if (in(ids, queue_[i].id)) next_.push_back(queue_[i]);
        }
        for (uint64_t id : ids) { // new
            if (std::none_of(queue_.begin(), queue_.end(), [&](const Chat& c) { return c.id == id; })) next_.push_back({id});
        }
        for (size_t i = 0; i < running_; ++i) { // their turn is over
            if (in(ids, queue_[i].id) && over(queue_[i], most)) next_.push_back({queue_[i].id});
        }
        queue_.swap(next_);
        running_ = std::min(limit, queue_.size());
        ids.erase(std::remove_if(ids.begin(), ids.end(), [&](uint64_t id) {
            return std::none_of(queue_.begin(), queue_.begin() + static_cast<std::ptrdiff_t>(running_),
                                [&](const Chat& c) { return c.id == id; });
        }), ids.end());
    }

    // The step of the chats that pick() has left took this long.
    void note_step(double ms) noexcept {
        for (size_t i = 0; i < running_; ++i) {
            queue_[i].ms += std::max(0.0, ms);
            queue_[i].stepped = true;
        }
    }

private:
    struct Chat {
        uint64_t id      = 0u;
        double   ms      = 0.0;   // decode time of its turn so far
        bool     stepped = false; // every turn has at least one step
    };
    static bool over(const Chat& c, double most) noexcept { return c.stepped && c.ms >= most; }

    int               chats_   = 0;
    int               turn_ms_ = 0;
    size_t            running_ = 0; // the first ones of queue_
    std::vector<Chat> queue_, next_;
};

} // namespace ds41::decode_turns
