#include "ds41_phase_stats.hpp"

#include <cassert>
#include <fcntl.h>
#include <unistd.h>

// A full pipe must not stall the thread that owns the engine step.
static void full_pipe() {
    using namespace ds41::phase_stats;
    int p[2];
    assert(pipe(p) == 0);
    const int flags = fcntl(p[1], F_GETFL);
    assert(flags >= 0 && fcntl(p[1], F_SETFL, flags | O_NONBLOCK) == 0);
    char fill[4096]{};
    while (write(p[1], fill, sizeof(fill)) > 0) {}
    while (write(p[1], fill, 1) > 0) {}
    assert(fcntl(p[1], F_SETFL, flags) == 0);
    FILE* out = fdopen(p[1], "w");
    assert(out && std::setvbuf(out, nullptr, _IONBF, 0) == 0);
    Counters stats;
    stats.active = true;
    const Clock::time_point start{};
    alarm(3);
    stats.finish(1, Forward, start, start + std::chrono::seconds(61), out);
    alarm(0);
    assert(stats.bins[Forward].count == 1);
    assert(fcntl(p[1], F_GETFL) == flags);
    close(p[0]);
    stats.finish(1, Forward, start, start + std::chrono::seconds(122), out);
    assert(stats.bins[Forward].count == 2);
    std::fclose(out);
}

int main() {
    full_pipe();
    using namespace ds41::phase_stats;
    assert(enabled("1") && !enabled(nullptr) && !enabled("0") && !enabled("10"));
    // Use an anonymous in-memory stream so the test never writes a log.
    char storage[512]{};
    FILE* dest = fmemopen(storage, sizeof(storage), "w+");
    assert(dest);
    Counters stats;
    stats.active = false;
    const Clock::time_point start{};
    const auto minute = std::chrono::seconds(60);
    stats.finish(2, Draft, start, start + minute, dest);
    assert(!stats.bins[Draft].count);
    stats.active = true;
    stats.finish(2, Idle, start, start + minute, dest);
    stats.finish(2, Draft, start, start + Micros(9), dest);
    stats.finish(2, Draft, start, start + Micros(5), dest);
    assert(std::ftell(dest) == 0);
    stats.finish(2, Forward, start + minute, start + minute + Micros(42), dest);
    const long bytes = std::ftell(dest);
    assert(bytes > 0);
    stats.finish(2, Prefill, start + minute, start + minute + Micros(50), dest);
    assert(std::ftell(dest) == bytes);
    std::rewind(dest);
    char buf[256]{};
    assert(std::fgets(buf, sizeof(buf), dest));
    assert(!std::strcmp(buf, "[ds41_phase] rank=2 phase=draft count=2 total_us=14 peak_us=9\n"));
    assert(std::fgets(buf, sizeof(buf), dest));
    assert(!std::strcmp(buf, "[ds41_phase] rank=2 phase=forward count=1 total_us=42 peak_us=42\n"));
    assert(!std::fgets(buf, sizeof(buf), dest));
    std::fclose(dest);
}
