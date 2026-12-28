// tests/test_first_token_host.cpp — DS41_FIRST_TOKEN_FIRST: what may run after the first token, and that it changes nothing

#include "ds41_first_token.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace ft = ds41::first_token;

namespace {

int g_checks = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

void test_env() {
    CHECK(ft::parse_env(nullptr) && ft::parse_env("") && ft::parse_env("1"));
    CHECK(!ft::parse_env("0") && !ft::parse_env("off"));
}

void test_maintenance_decision() {
    ft::MaintInput in{};
    in.due = true;
    in.carries_last_token = true;
    CHECK(ft::defer_maintenance(in));
    in.deferred_ms = ft::kMaxMaintDeferMs - 1;
    CHECK(ft::defer_maintenance(in));
    in.deferred_ms = ft::kMaxMaintDeferMs;
    CHECK(!ft::defer_maintenance(in));
    in.deferred_ms = 0;
    for (bool ft::MaintInput::* need : {&ft::MaintInput::enabled, &ft::MaintInput::due, &ft::MaintInput::carries_last_token}) {
        ft::MaintInput off = in;
        off.*need = false;
        CHECK(!ft::defer_maintenance(off));
    }
}

// Same bookkeeping as defer_step_maintenance_locked, with a tick that is due every `period` ms.
int64_t longest_tick_gap(int step_ms, int period, int finish_every, bool enabled) {
    int64_t last_tick = 0, since = -1, longest = 0;
    int step = 0;
    for (int64_t now = step_ms; now < 60000; now += step_ms, ++step) {
        ft::MaintInput in{};
        in.enabled = enabled;
        in.due = now - last_tick >= period;
        in.carries_last_token = step % finish_every == 0;
        in.deferred_ms = since >= 0 ? now - since : 0;
        if (ft::defer_maintenance(in)) {
            if (since < 0) since = now;
            continue;
        }
        since = -1;
        if (in.due) {
            longest = std::max(longest, now - last_tick);
            last_tick = now;
        }
    }
    return longest;
}

// Memory given back late is memory another process misses: on a server where every step ends some
// request the ticks still run, at most the deferral limit and one step later than before.
void test_busy_server_keeps_its_ticks() {
    for (int step_ms : {5, 20, 60, 400}) {
        for (int period : {250, 500}) {
            for (int finish_every : {1, 2, 7}) {
                const int64_t before = longest_tick_gap(step_ms, period, finish_every, false);
                const int64_t after = longest_tick_gap(step_ms, period, finish_every, true);
                CHECK(before > 0 && after >= before);
                CHECK(after <= before + ft::kMaxMaintDeferMs + step_ms);
            }
        }
    }
}

std::string slurp(const char* path) {
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

size_t count(const std::string& s, const std::string& what) {
    size_t n = 0u;
    for (size_t p = s.find(what); p != std::string::npos; p = s.find(what, p + what.size())) ++n;
    return n;
}

// The engine cannot be built on a host without CUDA, so its order is pinned here by source position.
void test_engine_order() {
    const std::string step = slurp("src/engine/12_step_tp4.cuh");
    const std::string api = slurp("src/engine/14_c_api.cuh");
    CHECK(!step.empty() && !api.empty());

    // One emitter for cold, batched and cached prompts; its token leaves before anything learns.
    CHECK(count(step, "emit_first_token_locked(") == 4u);
    const size_t emit = step.find("inline ds41_status_t emit_first_token_locked(");
    const size_t publish = step.find("publish_early_locked(engine, produced);", emit);
    const size_t mark = step.find("r.unlearned_first_token = tok;", emit);
    const size_t learn = step.find("inline void learn_first_tokens_locked(");
    CHECK(emit < publish && publish < mark && mark < learn && learn != std::string::npos);

    // Learning runs once per step, after the last prefill and before the decode pass reads drafts.
    CHECK(count(step, "learn_first_tokens_locked(") == 2u);
    const size_t call = step.find("    learn_first_tokens_locked(engine, req_ids);");
    const size_t last_emit = step.rfind("emit_first_token_locked(");
    const size_t decode = step.find("// 3. Batched Decode across all active decode slots");
    CHECK(last_emit < call && call < decode && decode != std::string::npos);

    // Both ticks after a step obey the same decision.
    CHECK(api.find("if (!defer_maint && engine->nvme_kv && !nvme_kv_tick_locked(engine))") != std::string::npos);
    CHECK(api.find("if (!defer_maint && engine->kv_vmm_enabled && !kv_vmm_shrink_tick_locked(engine") != std::string::npos);
}

} // namespace

int main() {
    test_env();
    test_maintenance_decision();
    test_busy_server_keeps_its_ticks();
    test_engine_order();
    std::printf("[PASS] test_first_token_host (%d checks)\n", g_checks);
    return 0;
}
