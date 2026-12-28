#include "ds41_gpu_direct_ring.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <random>

using namespace ds41::comm;
using Op = GpuDirectRingOp;

static_assert(sizeof(GpuRingDevState) == 640 && offsetof(GpuRingDevState, next_credit) == 608);

static void checks() {
    GpuRingDevState ds{};
    ds.next_credit_on = 1;
    ds.initial_seq = UINT64_MAX - 6;
    ds.gpu_seq_counter = UINT64_MAX;
    ds.direct_mr_enabled = 1;
    ds.slot_op[2] = unsigned(Op::ALLREDUCE_F32_1HOP);
    auto hit = [&] { return ring_next_credit_matches(ds, 0, 0, 7); };
    assert(hit());
    ds.next_credit_on = 0;
    assert(!hit());
    ds.next_credit_on = 1;
    assert(!ring_next_credit_matches(ds, 0, 1, 7));
    assert(!ring_next_credit_matches(ds, 0, 0, 4));
    assert(!ring_next_credit_matches(ds, 0, 0, 7 + (3ull << 32)));
    assert(!ring_next_credit_matches(ds, 3, 0, 10));
    ds.fault_cached = 1;
    assert(!hit());
    ds.fault_cached = 0;
    ds.slot_flags[2] = kRingLocalPdlConsumer;
    assert(!hit());
    ds.slot_flags[2] = 0;
    for (unsigned dmr : {0u, UINT32_MAX}) {
        ds.direct_mr_enabled = dmr;
        assert(!hit());
    }
    ds.direct_mr_enabled = 1;
    ds.slot_op[2] = unsigned(Op::PREFILL_RS_F32_TO_BF16);
    assert(!hit());
}

enum Fault { Clean, Before, After };
enum Mode { Stock, Probe, SlotOnly, SkipFault };

struct Trace {
    std::vector<uint64_t> payload, credits;
    unsigned hits = 0, misses = 0;
    bool early = false;
};

static Trace run(uint64_t init, unsigned seed, Fault fault, Mode mode) {
    constexpr unsigned count = 513;
    GpuRingDevState ds{};
    ds.initial_seq = ds.gpu_seq_counter = init;
    ds.direct_mr_enabled = ds.next_credit_on = 1;
    GpuDirectRingControl ctrl{};
    for (auto& s : ctrl.slots) s.gpu_ready_seq = s.send_done_seq = init;
    std::array<uint64_t, 3> tx{};
    std::atomic<unsigned> probed{0};
    Trace trace;
    auto delay = [](std::minstd_rand& rng) {
        if (rng() % 3 == 0) std::this_thread::yield();
        for (unsigned n = rng() % 32; n; --n) ring_cpu_pause();
    };
    auto failed = [&] { return ring_host_load_acquire_u32(&ctrl.fault) != 0; };
    auto ready = [&](unsigned n) {
        return ring_host_load_acquire(&ctrl.slots[(n - 1) % 3].gpu_ready_seq) == init + n;
    };
    // Force some hits and some misses. Leave the other races to the scheduler.
    auto hold = [&](unsigned target) {
        return target == count ? fault == Clean : target % 4 == 0;
    };
    std::thread proxy([&] {
        std::minstd_rand rng(seed);
        for (unsigned n = 1; n <= count - (fault != Clean); ++n) {
            const unsigned i = (n - 1) % 3, target = n + 3;
            while (!ready(n)) std::this_thread::yield();
            delay(rng);
            trace.payload.push_back(tx[i]);
            if (target == count && fault == Before) {
                while (!ready(count - 1)) std::this_thread::yield();
                ring_host_latch_fault_release_u32(&ctrl.fault, kRingStatusTimeout);
                break;
            }
            if (target <= count && hold(target))
                while (probed.load() < target) std::this_thread::yield();
            trace.credits.push_back(init + n);
            ring_host_store_release(&ctrl.slots[i].send_done_seq, init + n);
            if (target == count && fault == After) {
                while (probed.load() < target) std::this_thread::yield();
                ring_host_latch_fault_release_u32(&ctrl.fault, kRingStatusTimeout);
                break;
            }
        }
    });
    std::minstd_rand rng(seed + 11);
    for (unsigned n = 1; n <= count; ++n) {
        const uint64_t seq = init + n;
        const unsigned i = ring_slot_index(seq, init);
        auto& slot = ctrl.slots[i];
        auto done = [&] { return ring_host_load_acquire(&slot.send_done_seq); };
        if (n == count && fault == Before) {
            while (!failed()) std::this_thread::yield();
        } else if ((n % 4 == 1 || (n == count && fault == After)) && n > 3 && !hold(n)) {
            while (done() != seq - 3) std::this_thread::yield();
        }
        if (mode != Stock && ring_probe_next_credit(ds) && done() == seq - 3 && !failed())
            ds.next_credit[i] = seq - init;
        bool hit = mode != Stock && ring_next_credit_matches(ds, seq, i, ds.next_credit[i]);
        if (n == count && mode == SlotOnly) hit = ds.next_credit[i] != 0;
        if (hit && done() != seq - 3) {
            trace.early = true;
            hit = false; // Record a bad grant without racing the proxy's payload read.
        }
        if (n > 3) ++(hit ? trace.hits : trace.misses);
        probed.store(n);
        delay(rng);
        if (n == count && fault == After)
            while (!failed()) std::this_thread::yield();
        if (!hit && n > 3)
            while (!ring_seq_reached(done(), seq - 3) && !failed()) std::this_thread::yield();
        if (!(hit && mode == SkipFault) && failed()) break;
        tx[i] = seq ^ (uint64_t(n) << 32);
        ds.slot_op[i] = unsigned(n % 3 ? Op::ALLREDUCE_F32_1HOP : Op::ALLGATHER_BF16_1HOP);
        ds.gpu_seq_counter = seq;
        ring_host_store_release(&slot.gpu_ready_seq, seq);
    }
    proxy.join();
    trace.early |= ds.gpu_seq_counter != init + count - (fault != Clean);
    return trace;
}

int main() {
    checks();
    for (unsigned seed = 1; seed <= 12; ++seed) {
        const uint64_t init = seed % 2 ? UINT64_MAX - 37 * seed : 0;
        for (Fault f : {Clean, Before, After}) {
            const auto ref = run(init, seed, f, Stock);
            const auto got = run(init, seed, f, Probe);
            assert(!ref.early && !got.early && got.hits && got.misses);
            assert(ref.payload == got.payload && ref.credits == got.credits);
        }
        assert(run(init, seed, Clean, SlotOnly).early);
        assert(run(init, seed, After, SkipFault).early);
    }
    std::puts("ring credit: 36 paired runs, 24 planted errors caught");
}
