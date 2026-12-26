// tests/test_page_kinds_host.cpp — which memory page goes where (DS41_PAGE_KINDS, ds41_page_kinds.hpp)
#include "ds41_page_kinds.hpp"

#include <cstdio>
#include <random>

namespace {
int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

using namespace ds41::page_kinds;
constexpr size_t P = kPageBytes;

void test_switch() {
    CHECK(!enabled(nullptr));
    CHECK(!enabled(""));
    CHECK(!enabled("0"));
    CHECK(enabled("1"));
}

void test_layers_of() {
    CHECK(layers_of(0u, {}).empty());
    CHECK((layers_of(P + 1u, {}) == std::vector<int>{kCold, kCold}));
    // Page 0: 5 bytes of layer 3. Page 1: more of layer 7 than of layer 3. Page 2: all of 7. Page 3: nobody. The last page is no whole one.
    CHECK((layers_of(4u * P + 9u, {{4u * P + 1u, 3u, 39}, {P / 2u, P - 5u, 3}, {P + P / 2u - 5u, 3u * P / 2u + 5u, 7}, {3u * P, P, kCold}}) ==
           std::vector<int>{3, 7, 7, kCold, 39}));
    // Several parts of one layer in one page count together.
    CHECK((layers_of(P, {{0u, 400u, 1}, {400u, 300u, 2}, {700u, 300u, 2}}) == std::vector<int>{2}));
    CHECK((layers_of(P, {{P - 8u, 100u, 5}}) == std::vector<int>{5})); // a span longer than the slab
}

// Each page once, places filled, and the kinds as pure as the piles allow.
void test_place() {
    std::mt19937 rng(7);
    for (int round = 0; round < 300; ++round) {
        const int layers = 1 + static_cast<int>(rng() % 44u); // up to the draft model's
        std::vector<int> layer;
        for (int l = 0; l < layers; ++l) layer.insert(layer.end(), 1u + rng() % 60u, l);
        const size_t cold = rng() % 200u;
        layer.insert(layer.end(), cold, kCold);
        std::shuffle(layer.begin(), layer.end(), rng);
        std::vector<uint8_t> kind(layer.size());
        const unsigned ones = rng() % 101u, unknown = round % 3 == 0 ? rng() % 10u : 0u;
        for (auto& k : kind) k = rng() % 100u < unknown ? 0u : rng() % 100u < ones ? 1u : 2u;
        const auto at = place(kind, layer);
        CHECK(at.size() == layer.size());
        std::vector<int> used(kind.size(), 0);
        for (const uint32_t p : at) ++used[p];
        CHECK(std::all_of(used.begin(), used.end(), [](int u) { return u == 1; }));
        // Among the 40 layers at most one runs out of its kind, if every page has a kind.
        if (unknown == 0u) {
            std::vector<int>    main = layer;
            for (int& l : main) if (l >= kLayers) l = kCold;
            CHECK(mixed_layers(kind, main, at) <= 1);
        }
    }
    // Half and half: every layer has one kind, the first half the first.
    std::vector<int>     layer;
    std::vector<uint8_t> kind;
    for (int l = 0; l < kLayers; ++l) for (int p = 0; p < 5; ++p) layer.push_back(l), kind.push_back(static_cast<uint8_t>(1 + (p + l) % 2));
    const auto at = place(kind, layer);
    CHECK(mixed_layers(kind, layer, at) == 0);
    for (size_t p = 0; p < layer.size(); ++p) CHECK(kind[at[p]] == (layer[p] < kLayers / 2 ? 1 : 2));
    // Unknown pages go where nobody reads.
    std::fill(kind.begin(), kind.end(), uint8_t{1});
    kind[3] = 0u;
    layer[100] = kCold;
    CHECK(place(kind, layer)[100] == 3u);
}

void test_mixed() {
    CHECK(mixed_layers({1u, 2u, 1u, 2u}, {0, 0, 1, kCold}, {0u, 1u, 2u, 3u}) == 1);
    CHECK(mixed_layers({1u, 2u, 1u, 0u}, {0, 1, 0, 0}, {0u, 1u, 2u, 3u}) == 0);
}
} // namespace

int main() {
    test_switch();
    test_layers_of();
    test_place();
    test_mixed();
    if (g_fail == 0) std::printf("PASS test_page_kinds_host\n");
    return g_fail == 0 ? 0 : 1;
}
