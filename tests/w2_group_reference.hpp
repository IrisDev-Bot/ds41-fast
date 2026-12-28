#pragma once
// DS41_PREFILL_W2_GROUP on the host: the map as a plain sort, and what any map must fulfil whoever built it.
#include "ds41_prefill_w2_group.hpp"

#include <algorithm>
#include <numeric>
#include <string>
#include <vector>

namespace w2_group_reference {
namespace wg = ds41::w2_group;

struct HostCsr {
    std::vector<int32_t> offs, eids, rows; // offs has one more entry than eids
    std::vector<float>   rw;
    std::vector<uint8_t> slot;
};
struct HostMap {
    std::vector<int32_t> new_of, old_of, own, bounds, row13, row2;
    std::vector<float>   rw;
    std::vector<uint8_t> slot;
};

inline HostMap make_map(const wg::Layout& l, const HostCsr& c, int self) {
    HostMap m;
    const int active = static_cast<int>(c.eids.size());
    std::vector<int32_t> key(static_cast<size_t>(l.places()), wg::kNoKey);
    for (int i = 0; i < active; ++i) {
        for (int j = c.offs[size_t(i)]; j < c.offs[size_t(i) + 1]; ++j) {
            int32_t& k = key[size_t(c.rows[size_t(j)])];
            k = std::min(k, wg::expert_key(c.offs[size_t(i) + 1] - c.offs[size_t(i)], c.eids[size_t(i)]));
        }
    }
    m.new_of.assign(key.size(), -1);
    m.old_of.assign(key.size(), -1);
    m.own.assign(size_t(l.own), 0);
    for (int r = 0; r < l.world; ++r) {
        std::vector<int> at(static_cast<size_t>(l.live(r)));
        std::iota(at.begin(), at.end(), 0);
        std::stable_sort(at.begin(), at.end(), [&](int a, int b) { return key[size_t(l.old_row(r, a))] < key[size_t(l.old_row(r, b))]; });
        for (int i = 0; i < l.own; ++i) {
            const int from = i < l.live(r) ? at[size_t(i)] : i;
            if (r == self) m.own[size_t(i)] = from;
            if (i >= l.live(r)) continue;
            m.new_of[size_t(l.old_row(r, from))] = l.new_row(r, i);
            m.old_of[size_t(l.new_row(r, i))] = l.old_row(r, from);
        }
    }
    m.bounds.assign(size_t(l.n_to + 1) * ds41::kNumRoutedExperts, c.offs.back());
    for (int i = 0; i < active; ++i) {
        for (int g = 0; g < l.n_to; ++g) {
            m.bounds[size_t(g * ds41::kNumRoutedExperts + i)] = static_cast<int32_t>(m.row2.size());
            for (int j = c.offs[size_t(i)]; j < c.offs[size_t(i) + 1]; ++j) {
                const int row = c.rows[size_t(j)], now = m.new_of[size_t(row)];
                if (l.group(now) != g) continue;
                m.row13.push_back(row);
                m.row2.push_back(now);
                m.rw.push_back(c.rw[size_t(j)]);
                m.slot.push_back(c.slot[size_t(j)]);
            }
        }
        m.bounds[size_t(l.n_to * ds41::kNumRoutedExperts + i)] = static_cast<int32_t>(m.row2.size());
    }
    return m;
}

// The first thing that is wrong with a map, or an empty string. It does not know the sort key.
inline std::string check_map(const wg::Layout& l, const HostCsr& c, const HostMap& m, int self) {
    const int active = static_cast<int>(c.eids.size());
    std::vector<int> seen(static_cast<size_t>(l.places()), 0);
    for (int r = 0; r < l.world; ++r) {
        for (int i = 0; i < l.own; ++i) {
            const int now = l.new_row(r, i), old = m.old_of[size_t(now)];
            if (i >= l.live(r)) {
                if (old != -1) return "padding has a row";
                if (r == self && m.own[size_t(i)] != i) return "padding moved in the store";
                continue;
            }
            if (old < 0 || old >= l.places()) return "no row at a place";
            int home = 0; // the place of the old row in this rank
            while (home < l.live(r) && l.old_row(r, home) != old) ++home;
            if (home == l.live(r)) return "a row left its rank";
            if (seen[size_t(old)]++) return "a row is there twice";
            if (m.new_of[size_t(old)] != now) return "new_of and old_of differ";
            if (r == self && m.own[size_t(i)] != home) return "the store puts a row elsewhere";
        }
    }
    const auto bound = [&](int g, int i) { return m.bounds[size_t(g * ds41::kNumRoutedExperts + i)]; };
    for (int i = 0; i < active; ++i) {
        if (bound(0, i) != c.offs[size_t(i)] || bound(l.n_to, i) != c.offs[size_t(i) + 1]) return "an expert has other pairs";
        for (int g = 0; g < l.n_to; ++g) {
            if (bound(g + 1, i) < bound(g, i)) return "bounds fall";
            int j = c.offs[size_t(i)]; // the pairs of the group in their old order
            for (int k = bound(g, i); k < bound(g + 1, i); ++k, ++j) {
                if (l.group(m.row2[size_t(k)]) != g) return "a pair is in the wrong group";
                while (j < c.offs[size_t(i) + 1] && l.group(m.new_of[size_t(c.rows[size_t(j)])]) != g) ++j;
                if (j == c.offs[size_t(i) + 1] || c.rows[size_t(j)] != m.row13[size_t(k)]) return "a pair has another row";
                if (m.row2[size_t(k)] != m.new_of[size_t(m.row13[size_t(k)])]) return "a pair goes to another place";
                if (c.rw[size_t(j)] != m.rw[size_t(k)]) return "a pair has another weight";
                if (c.slot[size_t(j)] != m.slot[size_t(k)]) return "a pair has another slot";
            }
        }
    }
    return {};
}

} // namespace w2_group_reference
