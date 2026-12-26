// Host checks of include/ds41_draft_vocab.hpp: the switch, the kept ids, the rows of each shard and the rule that goes
// back to the whole vocabulary. The kernels run in tests/test_draft_vocab_gpu.cu.
#include "ds41_draft_vocab.hpp"
#include "ds41_lmhead_g16_rt.hpp"

#include <cstdio>

namespace dv  = ds41::draft_vocab;
namespace g16 = ds41::lmhead_g16;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); std::exit(1); } } while (0)

namespace {

void test_switch() {
    for (int w = 1; w <= 4; ++w) {
        for (const char* v : {static_cast<const char*>(nullptr), "", "0", "3", "11", "on", " 1"}) CHECK(dv::parse_mode(v, w) == dv::Mode::Off);
        CHECK(dv::parse_mode("1", w) == (w <= 2 ? dv::Mode::On : dv::Mode::Off));
        CHECK(dv::parse_mode("2", w) == (w <= 2 ? dv::Mode::Alternate : dv::Mode::Off));
    }
    for (int p : {0, 63, 64, 127, 128, 1 << 20}) {
        CHECK(!dv::in_turn(dv::Mode::Off, p) && dv::in_turn(dv::Mode::On, p));
        CHECK(dv::in_turn(dv::Mode::Alternate, p) == (p / 64 % 2 == 0));
    }
}

void test_ids() {
    int n = 0;
    for (int i = 0; i < dv::kIds; ++i) n += dv::kept(i);
    CHECK(n == dv::kKeptIds && n > dv::kIds / 2 && n < dv::kIds * 2 / 3);
    CHECK(dv::kept(0) && dv::kept(1) && dv::kept(2)); // begin, end, padding
    for (int i = 3; i < 97; ++i) CHECK(dv::kept(i));  // printable ASCII comes first in byte-level BPE
    for (int i = 128000; i < dv::kIds; ++i) CHECK(dv::kept(i)); // special tokens
    CHECK(!dv::kept(303) && !dv::kept(320) && dv::kept(428)); // East Asian comma and full stop, and a quotation mark
    CHECK(dv::kept(-1) && dv::kept(dv::kIds) && dv::kept(1 << 30));
}

void test_rows() {
    static_assert(dv::kTile == g16::kTileRows && dv::kIds == g16::kVocabRows1);
    int total = 0;
    for (int world : {1, 2, 4}) {
        const int rows = dv::kIds / world;
        for (int r = 0; r < world; ++r) {
            const auto s = dv::shard_rows(r * rows, rows);
            CHECK(!s.empty() && s.size() % dv::kTile == 0 && static_cast<int>(s.size()) < rows);
            std::vector<uint8_t> in(static_cast<size_t>(rows));
            for (size_t i = 0; i < s.size(); ++i) {
                CHECK(s[i] >= 0 && s[i] < rows && (i == 0 || s[i] > s[i - 1]));
                in[static_cast<size_t>(s[i])] = 1;
            }
            int fill = 0;
            for (int v = 0; v < rows; ++v) {
                if (dv::kept(r * rows + v)) CHECK(in[static_cast<size_t>(v)]);
                else fill += in[static_cast<size_t>(v)];
            }
            CHECK(fill < dv::kTile);
            if (world == 2) total += static_cast<int>(s.size()) - fill;
        }
    }
    CHECK(total == dv::kKeptIds);
    CHECK(dv::shard_rows(0, 0).empty() && dv::shard_rows(0, 12).empty() && dv::shard_rows(-8, 8).empty());
    CHECK(dv::shard_rows(8, dv::kIds).empty() && dv::shard_rows(1 << 30, 8).empty());
    CHECK(dv::shard_rows(300 / 8 * 8, 8).size() == 8); // filled up from the dropped rows
}

void test_follow() {
    const int32_t latin = 100, other = 303;
    dv::Follow f;
    CHECK(!f.small_ok(0, 5)); // before reset: whole vocabulary
    f.reset(2);
    CHECK(f.small_ok(0, 0) && f.small_ok(1, 1 << 20) && !f.small_ok(2, 0) && !f.small_ok(-1, 0));
    const int32_t slots[] = {0, 1, 1}, tokens[] = {latin, other, latin}, pos[] = {999, 1000, 1001};
    f.note(slots, tokens, pos, 3);
    CHECK(f.small_ok(0, 1000) && !f.small_ok(1, 1000) && !f.small_ok(1, 999 + dv::kWindow) && f.small_ok(1, 1000 + dv::kWindow));
    CHECK(!f.small_ok(1, 996));                   // rows ahead of the anchor were rejected drafts
    CHECK(f.small_ok(1, 1000 - dv::kWindow));     // a new request in the slot
    const int32_t bad[] = {5}, one[] = {other}, p[] = {7};
    f.note(bad, one, p, 1); // a slot out of range is ignored
    CHECK(f.small_ok(0, 7));
    f.reset(2);
    CHECK(f.small_ok(1, 1000));
}

} // namespace

int main() {
    test_switch();
    test_ids();
    test_rows();
    test_follow();
    std::printf("draft vocabulary: %d of %d ids, all host checks passed\n", dv::kKeptIds, dv::kIds);
}
