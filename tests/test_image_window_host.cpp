// tests/test_image_window_host.cpp: images that the engine asks for chunk by chunk (include/ds41_image_window.hpp and
// ds41_engine_submit_image_source). The limits, the windows at the chunk borders, and whole requests on the mock engine.
#include "ds41_config.h"
#include "ds41_fast.h"
#include "ds41_image_window.hpp"
#include "ds41_numeric_guard.hpp"
#include "ds41_vision_inject.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <string>
#include <vector>

#define REQUIRE(cond)                                                                \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

namespace iw = ds41::image_window;
using ds41::prefix_image::ImageMark;
using ds41::prefix_image::Marks;

// Grids of a full-size and of a small image: 1,022 and 58 tokens.
struct Shape { uint32_t vit_h, vit_w, llm_h, llm_w, tokens; };
static Shape shape(uint32_t llm_h, uint32_t llm_w) {
    return {llm_h * 3u, llm_w * 3u, llm_h, llm_w, llm_h * (llm_w + 1u) + 2u};
}
static const Shape kTooBig = shape(31u, 32u); // 1,025
static const Shape kLarge = shape(30u, 33u);
static const Shape kSmall = shape(7u, 7u);

static Marks random_marks(std::mt19937& rng, int n) {
    Marks m;
    int32_t at = static_cast<int32_t>(rng() % 50u);
    for (int i = 0; i < n; ++i) {
        ImageMark k;
        k.start = at;
        k.len = static_cast<int32_t>(1u + rng() % 40u);
        m.push_back(k);
        at = k.end() + static_cast<int32_t>(rng() % 3u == 0u ? 0u : rng() % 60u);
    }
    return m;
}

static void test_windows() {
    REQUIRE(iw::portion(1u) == 4u && iw::portion(2u) == 4u && iw::portion(3u) == 3u && iw::portion(4u) == 4u);
    const Marks m{{100, 50, 0, 0, {}}, {150, 50, 0, 0, {}}, {300, 10, 0, 0, {}}};
    const auto is = [&](int lo, int hi, size_t first, size_t last, size_t rows) {
        const auto w = iw::window(m, lo, hi);
        return w.first == first && w.last == last && w.rows == rows && w.empty() == (rows == 0u);
    };
    REQUIRE(is(0, 100, 0, 0, 0));    // ends in front of the first image
    REQUIRE(is(0, 101, 0, 1, 50));   // reads one row of it: all its rows
    REQUIRE(is(0, 150, 0, 1, 50));
    REQUIRE(is(0, 151, 0, 2, 100));
    REQUIRE(is(149, 160, 0, 2, 100)); // crosses the border between two images
    REQUIRE(is(150, 160, 1, 2, 50));
    REQUIRE(is(200, 300, 2, 2, 0));  // text between images
    REQUIRE(is(200, 400, 2, 3, 10));
    REQUIRE(is(310, 400, 3, 3, 0));  // behind the last image
    REQUIRE(iw::window({}, 0, 10).empty() && iw::largest_window_rows({}, 0, 10) == 0u);

    std::mt19937 rng(20261225u);
    for (int round = 0; round < 400; ++round) {
        const Marks r = random_marks(rng, 1 + static_cast<int>(rng() % 12u));
        const int32_t end = r.back().end() + 20, chunk = 1 + static_cast<int32_t>(rng() % 200u);
        const int32_t start = static_cast<int32_t>(rng() % static_cast<uint32_t>(end));
        size_t most = 0u;
        for (int32_t lo = start; lo < end; ++lo) most = std::max(most, iw::window(r, lo, lo + chunk).rows);
        REQUIRE(iw::largest_window_rows(r, start, chunk) == most);
    }
    // 100 full-size images: never more than one chunk and the two images at its borders.
    Marks full;
    for (int i = 0; i < 100; ++i) full.push_back({i * 1030, 1024, 0, 0, {}});
    REQUIRE(iw::largest_window_rows(full, 0, 16384) <= 16384u + 2u * 1023u);
    REQUIRE(iw::largest_window_rows(full, 0, 16384) * ds41::kHiddenSize * 2u <= ds41::vision::kVisionMaxOutstandingSlabBytes);
    std::printf("[PASS] test_windows\n");
}

struct Prompt {
    std::vector<int32_t> tokens;
    std::vector<ds41_image_ref_t> images;
    void text(size_t n, int32_t seed = 0) {
        for (size_t i = 0; i < n; ++i) tokens.push_back(300 + static_cast<int32_t>((tokens.size() * 7u + static_cast<size_t>(seed)) % 900u));
    }
    void image(const Shape& s, uint32_t id) {
        ds41_image_ref_t im{};
        im.n_vit_h = s.vit_h; im.n_vit_w = s.vit_w; im.n_llm_h = s.llm_h; im.n_llm_w = s.llm_w;
        im.span_start = static_cast<uint32_t>(tokens.size());
        im.span_len = s.tokens;
        std::memset(im.source_id, 0x5A, sizeof(im.source_id));
        std::memcpy(im.source_id, &id, sizeof(id));
        images.push_back(im);
        tokens.insert(tokens.end(), s.tokens, ds41::kImageTokenId);
    }
    std::vector<ds41::vision::ImageSpanMeta> spans() const {
        std::vector<ds41::vision::ImageSpanMeta> out;
        for (const auto& im : images) out.push_back({im.n_vit_h, im.n_vit_w, im.n_llm_h, im.n_llm_w, im.span_start, im.span_len});
        return out;
    }
};

static Prompt images_prompt(size_t n, const Shape& s) {
    Prompt p;
    p.text(20);
    for (size_t i = 0; i < n; ++i) { p.image(s, static_cast<uint32_t>(i + 1u)); p.text(9, static_cast<int32_t>(i)); }
    return p;
}

static void test_limits() {
    const auto ok = [](const Prompt& p, bool source, const char* text = "") {
        std::string err;
        const auto spans = p.spans();
        const bool valid = ds41::vision::validate_vl_image_spans(p.tokens.data(), p.tokens.size(), spans.data(), spans.size(), &err, source);
        REQUIRE(valid || (*text != '\0' && err.find(text) != std::string::npos));
        return valid;
    };
    REQUIRE(ok(images_prompt(32, kSmall), false) && ok(images_prompt(33, kSmall), true));
    REQUIRE(!ok(images_prompt(33, kSmall), false, "max 32"));
    REQUIRE(ok(images_prompt(1023, kSmall), true) && ok(images_prompt(1024, kSmall), true));
    REQUIRE(!ok(images_prompt(1025, kSmall), true, "max 1024"));
    // 16,384 tokens in one submit, just below and just above. With a source the prompt length is the only limit.
    Prompt at = images_prompt(16, kLarge); // 16 x 1,022 = 16,352
    REQUIRE(kLarge.tokens == 1022u && ok(at, false));
    at.image(kSmall, 99u);
    REQUIRE(!ok(at, false, "16384") && ok(at, true));
    REQUIRE(!ok(images_prompt(17, kLarge), false, "16384") && ok(images_prompt(200, kLarge), true));
    REQUIRE(!ok(images_prompt(1, kTooBig), true, "max_image_tokens")); // one image still has at most 1,024 tokens
    std::printf("[PASS] test_limits\n");
}

// The caller's side: checks the order of the calls and hands out features or patches.
struct Client {
    const Prompt* p = nullptr;
    int released = 0;
    size_t open_first = 0u, open_n = 0u; // what is open right now
    size_t most_open = 0u;
    std::vector<int> opened, results;
    std::vector<uint32_t> last_result;
    size_t fail_at = SIZE_MAX;           // open() of this image fails with
    ds41_status_t fail_with = DS41_ERR_IMAGE_DATA;
    ds41_status_t last_status = DS41_OK;
    std::vector<float> patches = std::vector<float>(1u);

    explicit Client(const Prompt& prompt) : p(&prompt), opened(prompt.images.size()), results(prompt.images.size()), last_result(prompt.images.size()) {}
    ds41_image_source_t source() {
        ds41_image_source_t s{};
        s.ctx = this;
        s.open = [](void* ctx, size_t first, size_t n, ds41_image_ref_t* images) {
            auto& c = *static_cast<Client*>(ctx);
            REQUIRE(c.released == 0 && c.open_n == 0u && n > 0u && n <= 4u && first + n <= c.p->images.size());
            c.open_first = first;
            c.open_n = n;
            c.most_open = std::max(c.most_open, n);
            for (size_t i = 0; i < n; ++i) {
                REQUIRE(images[i].span_start == c.p->images[first + i].span_start && images[i].patches_f32 == nullptr);
                ++c.opened[first + i];
                if (first + i == c.fail_at) return c.fail_with;
                images[i].patches_f32 = c.patches.data();
            }
            return static_cast<ds41_status_t>(DS41_OK);
        };
        s.close = [](void* ctx, size_t first, size_t n, const ds41_image_ref_t* images, ds41_status_t status) {
            auto& c = *static_cast<Client*>(ctx);
            REQUIRE(c.released == 0 && c.open_n == n && c.open_first == first);
            c.open_n = 0u;
            c.last_status = status;
            for (size_t i = 0; status == DS41_OK && i < n; ++i) { ++c.results[first + i]; c.last_result[first + i] = images[i].result; }
        };
        s.release = [](void* ctx) {
            auto& c = *static_cast<Client*>(ctx);
            REQUIRE(c.open_n == 0u);
            ++c.released;
        };
        return s;
    }
};

static ds41_status_t submit(ds41_engine_t* eng, uint64_t id, Prompt& p, Client& c, uint32_t* cached = nullptr, uint64_t salt = 0u) {
    ds41_req_params_t params{};
    params.request_id = id;
    params.max_tokens = 3;
    params.top_p = 1.0f;
    ds41_submit_opts_t opts{};
    opts.cache_salt_hash = salt;
    const auto s = c.source();
    return ds41_engine_submit_image_source(eng, &params, p.tokens.data(), p.tokens.size(), p.images.data(), p.images.size(),
                                           &opts, cached, &s);
}

// Steps until the request has ended. Returns its last token record.
static ds41_step_token_t run(ds41_engine_t* eng, uint64_t id) {
    ds41_step_token_t out[64];
    for (int step = 0; step < 4096; ++step) {
        size_t n = 0u;
        REQUIRE(ds41_engine_step(eng, out, 64u, &n) == DS41_OK);
        for (size_t i = 0; i < n; ++i) {
            if (out[i].request_id == id && out[i].is_finished) return out[i];
        }
    }
    REQUIRE(false);
    return {};
}

static ds41_engine_t* mock_engine() {
    ds41_init_cfg_t cfg{};
    cfg.abi_version = DS41_ABI_VERSION;
    cfg.world_size = 1u;
    cfg.max_model_len = 1048576u;
    cfg.kv_pool_tokens = 2097152u;
    cfg.max_slots = 8u;
    cfg.reuse_exact = 1u;
    cfg.enable_vision = 1u;
    ds41_engine_t* eng = nullptr;
    REQUIRE(ds41_engine_create(&cfg, &eng) == DS41_OK && eng != nullptr);
    return eng;
}

static void test_requests() {
    ds41_engine_t* eng = mock_engine();
    uint64_t id = 1u;
    // Many small and many large images. The mock engine reads chunks of 2,048 rows, so large images cross their borders.
    for (const auto& [n, s] : {std::pair<size_t, Shape>{1024u, kSmall}, {100u, kLarge}, {1u, kSmall}, {33u, kLarge}}) {
        Prompt p = images_prompt(n, s);
        Client c(p);
        REQUIRE(submit(eng, id, p, c) == DS41_OK && c.released == 0);
        for (const auto& im : p.images) REQUIRE(im.result == DS41_IMAGE_LATER);
        REQUIRE(std::count(c.opened.begin(), c.opened.end(), 0) == static_cast<long>(n)); // nothing opened by the submit
        const auto last = run(eng, id++);
        REQUIRE(last.finish_reason != 4u && c.released == 1 && c.most_open <= 4u);
        for (size_t i = 0; i < n; ++i) {
            REQUIRE(c.opened[i] == c.results[i] && c.opened[i] >= 1 && c.opened[i] <= 2 && c.last_result[i] == DS41_IMAGE_ENCODED);
        }
    }

    // The next turn: the images of the reused prefix are never opened, the new ones are.
    Prompt turn = images_prompt(40u, kLarge);
    { Client c(turn); REQUIRE(submit(eng, id, turn, c) == DS41_OK); run(eng, id++); REQUIRE(c.released == 1); }
    turn.image(kLarge, 1000u); turn.text(30); turn.image(kSmall, 1001u); turn.text(5);
    {
        Client c(turn);
        uint32_t cached = 0u;
        REQUIRE(submit(eng, id, turn, c, &cached) == DS41_OK && cached > 40u * kLarge.tokens);
        for (size_t i = 0; i < 42u; ++i) REQUIRE(turn.images[i].result == (i < 40u ? DS41_IMAGE_SKIPPED : DS41_IMAGE_LATER));
        run(eng, id++);
        for (size_t i = 0; i < 42u; ++i) REQUIRE((c.opened[i] > 0) == (i >= 40u));
        REQUIRE(c.released == 1);
    }
    // The same prompt again: no image is needed, so the source goes back at once.
    { Client c(turn); REQUIRE(submit(eng, id, turn, c) == DS41_OK && c.released == 1); run(eng, id++); }
    // Image 20 was taken out: everything behind it is read again.
    {
        Prompt less;
        less.text(20);
        for (uint32_t i = 0; i < 40u; ++i) {
            if (i != 20u) { less.image(kLarge, i + 1u); less.text(9, static_cast<int32_t>(i)); }
        }
        Client c(less);
        REQUIRE(submit(eng, id, less, c) == DS41_OK);
        run(eng, id++);
        for (size_t i = 0; i < 39u; ++i) REQUIRE((c.opened[i] > 0) == (i >= 20u));
    }

    // One image cannot be read, or there is no memory: this request ends with its cause, and another one goes on.
    for (const auto& [rc, cause] : {std::pair<ds41_status_t, ds41::numeric_guard::Fault>{DS41_ERR_IMAGE_DATA, ds41::numeric_guard::Fault::kImage},
                                    {DS41_ERR_OOM_FLOOR, ds41::numeric_guard::Fault::kImageMemory}}) {
        Prompt bad = images_prompt(30u, kLarge), good = images_prompt(12u, kSmall);
        bad.tokens[0] = good.tokens[0] = 5 + static_cast<int32_t>(cause); // no reuse
        Client cb(bad), cg(good);
        cb.fail_at = 17u;
        cb.fail_with = rc;
        const uint64_t bad_id = id++, good_id = id++;
        REQUIRE(submit(eng, bad_id, bad, cb) == DS41_OK);
        const auto end = run(eng, bad_id);
        REQUIRE(end.finish_reason == ds41::numeric_guard::kFinishReasonFault && end.reserved == static_cast<uint8_t>(cause));
        REQUIRE(!ds41::numeric_guard::is_numerical(cause));
        REQUIRE(cb.released == 1 && cb.last_status == rc && cb.opened[17] == 1);
        REQUIRE(std::count(cb.opened.begin() + 20, cb.opened.end(), 0) == 10); // and asks for nothing more
        REQUIRE(submit(eng, good_id, good, cg) == DS41_OK);
        REQUIRE(run(eng, good_id).finish_reason != ds41::numeric_guard::kFinishReasonFault && cg.released == 1);
    }

    // Cancelled half-way, and refused: released once.
    {
        Prompt p = images_prompt(60u, kLarge);
        p.tokens[0] = 11;
        Client c(p);
        REQUIRE(submit(eng, id, p, c) == DS41_OK);
        ds41_step_token_t out[8];
        size_t n = 0u;
        REQUIRE(ds41_engine_step(eng, out, 8u, &n) == DS41_OK && c.released == 0 && c.opened[0] == 1 && c.opened[59] == 0);
        REQUIRE(ds41_engine_cancel(eng, id) == DS41_OK);
        REQUIRE(run(eng, id++).finish_reason == 3u && c.released == 1 && c.opened[59] == 0);
        Prompt many = images_prompt(1025u, kSmall);
        Client refused(many);
        REQUIRE(submit(eng, id++, many, refused) == DS41_ERR_INVALID_ARG && refused.released == 1 && refused.opened[0] == 0);
        Prompt none;
        none.text(10);
        Client empty(none);
        REQUIRE(submit(eng, id++, none, empty) == DS41_ERR_INVALID_ARG && empty.released == 1);
    }
    ds41_engine_destroy(eng);
    std::printf("[PASS] test_requests\n");
}

// Four conversations with 32 full-size images each start at once, then each gets one image per turn.
static void test_four_conversations() {
    ds41_engine_t* eng = mock_engine();
    std::vector<Prompt> talks;
    for (uint32_t t = 0; t < 4u; ++t) {
        Prompt p;
        p.tokens.push_back(40 + static_cast<int32_t>(t));
        for (uint32_t i = 0; i < 32u; ++i) { p.text(40, static_cast<int32_t>(t)); p.image(kLarge, 10000u * (t + 1u) + i); }
        p.text(12);
        talks.push_back(p);
    }
    // Their image rows fit under the limit for all requests together. With all rows at once two conversations would not.
    iw::RowBytes by_chunk, at_once;
    for (const auto& p : talks) {
        Marks m;
        for (const auto& im : p.images) m.push_back({static_cast<int32_t>(im.span_start), static_cast<int32_t>(im.span_len), 0, 0, {}});
        by_chunk.add(iw::largest_window_rows(m, 0, 16384) * ds41::kHiddenSize * 2u, true);
        at_once.add(uint64_t{16384u} * ds41::kHiddenSize * 2u, false);
    }
    REQUIRE(by_chunk.total() <= 184u << 20 && at_once.total() == 640u << 20);
    REQUIRE(by_chunk.total() + (64u << 20) <= ds41::vision::kVisionMaxOutstandingSlabBytes);

    uint64_t id = 1u;
    for (uint32_t turn = 0; turn < 5u; ++turn) {
        std::vector<Client> clients;
        clients.reserve(4u);
        const uint64_t first = id;
        for (uint32_t t = 0; t < 4u; ++t) {
            if (turn > 0u) { talks[t].image(kLarge, 10000u * (t + 1u) + 31u + turn); talks[t].text(12); }
            clients.emplace_back(talks[t]);
            // Nobody is refused. The mock engine keeps one prompt per salt.
            REQUIRE(submit(eng, id++, talks[t], clients.back(), nullptr, t + 1u) == DS41_OK);
        }
        size_t ended = 0u;
        for (int step = 0; ended < 4u; ++step) {
            REQUIRE(step < 4096);
            ds41_step_token_t out[64];
            size_t n = 0u;
            REQUIRE(ds41_engine_step(eng, out, 64u, &n) == DS41_OK);
            for (size_t i = 0; i < n; ++i) {
                REQUIRE(out[i].request_id >= first && out[i].finish_reason != ds41::numeric_guard::kFinishReasonFault);
                ended += out[i].is_finished != 0u;
            }
        }
        for (const auto& c : clients) {
            REQUIRE(c.released == 1);
            REQUIRE(static_cast<uint32_t>(std::count_if(c.opened.begin(), c.opened.end(), [](int k) { return k > 0; })) ==
                    (turn == 0u ? 32u : 1u));
        }
    }
    ds41_engine_destroy(eng);
    std::printf("[PASS] test_four_conversations\n");
}

// The reader itself: a portion without pixels, and too little memory in the middle of a load.
static void test_source() {
    Prompt p = images_prompt(10u, kSmall);
    Client c(p);
    const auto cb = c.source();
    {
        iw::Source src(cb);
        src.describe(p.images.data(), p.images.size());
        std::vector<size_t> rows;
        const iw::Window all{2u, 10u, 0u};
        REQUIRE(src.read(all, 3u, [&](ds41_image_ref_t* im, size_t n, size_t row) {
            REQUIRE(im[0].n_vit_h == kSmall.vit_h && im[0].patches_f32 == c.patches.data() && n <= 3u);
            rows.push_back(row);
            return static_cast<ds41_status_t>(DS41_OK);
        }) == DS41_OK);
        REQUIRE((rows == std::vector<size_t>{0u, 3u * kSmall.tokens, 6u * kSmall.tokens}));
        REQUIRE(src.read(all, 1u, [](ds41_image_ref_t*, size_t, size_t) -> ds41_status_t { throw std::bad_alloc(); }) == DS41_ERR_OOM_FLOOR);
        REQUIRE(c.last_status == DS41_ERR_OOM_FLOOR && c.open_n == 0u && c.released == 0);
        auto empty = cb;
        empty.open = [](void* ctx, size_t first, size_t n, ds41_image_ref_t*) {
            auto& cl = *static_cast<Client*>(ctx);
            cl.open_first = first;
            cl.open_n = n;
            return static_cast<ds41_status_t>(DS41_OK);
        };
        empty.release = [](void*) {};
        iw::Source no_pixels(empty);
        no_pixels.describe(p.images.data(), p.images.size());
        REQUIRE(no_pixels.read(all, 1u, [](ds41_image_ref_t*, size_t, size_t) { return static_cast<ds41_status_t>(DS41_OK); }) == DS41_ERR_IMAGE_DATA);
    }
    REQUIRE(c.released == 1);
    std::printf("[PASS] test_source\n");
}

int main() {
    test_windows();
    test_limits();
    test_source();
    test_requests();
    test_four_conversations();
    std::printf("ALL PASS: test_image_window_host\n");
    return 0;
}
