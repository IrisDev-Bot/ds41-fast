#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__unix__) || defined(__APPLE__)
#include <poll.h>
#endif

namespace ds41::phase_stats {

// One engine, one serialized step owner. Times include waits inside a command.
// Never retain request IDs, token values, tensor dimensions or individual samples.
enum Phase { Step, Draft, Forward, Prefill, Vision, Other, Idle };
using Clock = std::chrono::steady_clock;
using Micros = std::chrono::microseconds;

inline bool enabled(const char* flag) noexcept {
    return flag && std::strcmp(flag, "1") == 0;
}

struct Bin {
    uint64_t count = 0, total_us = 0, peak_us = 0;
    void add(uint64_t us) noexcept {
        ++count;
        total_us += us;
        peak_us = std::max(peak_us, us);
    }
};

struct Counters {
    bool active = enabled(std::getenv("DS41_PHASE_STATS"));
    Bin bins[Idle]{};
    Clock::time_point next{};

    // A snapshot is cumulative. Never print between layers or on a poll timeout.
    void finish(int rank, Phase phase, Clock::time_point start, Clock::time_point end,
                FILE* out = stderr) noexcept {
        if (!active || phase == Idle) return;
        bins[phase].add(std::chrono::duration_cast<Micros>(end - start).count());
        if (next == Clock::time_point{}) next = start + std::chrono::seconds(60);
        if (end < next) return;
        next = end + std::chrono::seconds(60);
        static constexpr const char* names[] = {"step", "draft", "forward", "prefill", "vision", "other"};
        static_assert(sizeof(names) / sizeof(*names) == Idle);
        for (int i = 0; i < Idle; ++i) {
            const auto& b = bins[i];
            if (b.count == 0) continue;
#if defined(__unix__) || defined(__APPLE__)
            // Best effort on a slow diagnostic pipe. Do not change the shared
            // descriptor flags. The next report includes any skipped counts.
            const int fd = ::fileno(out);
            if (fd >= 0) {
                pollfd sink{fd, POLLOUT, 0};
                if (::poll(&sink, 1, 0) != 1 || !(sink.revents & POLLOUT) ||
                    (sink.revents & (POLLERR | POLLHUP | POLLNVAL))) return;
            }
#endif
            (void)std::fprintf(out, "[ds41_phase] rank=%d phase=%s count=%llu total_us=%llu peak_us=%llu\n",
                               rank, names[i], static_cast<unsigned long long>(b.count),
                               static_cast<unsigned long long>(b.total_us),
                               static_cast<unsigned long long>(b.peak_us));
        }
    }
};

class Scope {
    Counters& counters_;
    int rank_;
    Phase phase_;
    Clock::time_point start_{};
public:
    Scope(Counters& counters, int rank, Phase phase) noexcept
        : counters_(counters), rank_(rank), phase_(counters.active ? phase : Idle) {
        if (phase_ != Idle) start_ = Clock::now();
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() noexcept {
        if (phase_ != Idle) counters_.finish(rank_, phase_, start_, Clock::now());
    }
};

} // namespace ds41::phase_stats
