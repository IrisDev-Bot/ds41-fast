// Host part of the sorting, by core: pairs of the first pages and the split into two kinds. Not tested yet.
// Everyone of n (even) with everyone else once, in rounds in which each takes part once: pair i of round r.
inline std::pair<int, int> round_robin(int n, int r, int i) noexcept {
    const auto seat = [&](int s) { return s == 0 ? 0 : 1 + (s - 1 + r) % (n - 1); };
    return {seat(i), seat(n - 1 - i)};
}

// time[a * n + b] = time[b * n + a]: reading pages a and b together. Splits the pages in two kinds so that pairs of one
// kind are faster. False if the pages do not look like two kinds.
inline bool split(const std::vector<float>& time, int n, std::vector<uint8_t>& kind) {
    const auto t = [&](int a, int b) { return static_cast<double>(time[static_cast<size_t>(a * n + b)]); };
    std::vector<double> mean(static_cast<size_t>(n), 0.0), s(static_cast<size_t>(n)), next(static_cast<size_t>(n));
    double all = 0.0;
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) if (a != b) mean[static_cast<size_t>(a)] += t(a, b) / (n - 1);
        all += mean[static_cast<size_t>(a)] / n;
    }
    const auto alike = [&](int a, int b) { return a == b ? 0.0 : mean[static_cast<size_t>(a)] + mean[static_cast<size_t>(b)] - all - t(a, b); };
    for (int a = 0; a < n; ++a) s[static_cast<size_t>(a)] = a == 0 ? all : alike(0, a);
    for (int k = 0; k < 50; ++k) { // the direction that explains most of the differences
        double len = 0.0;
        for (int a = 0; a < n; ++a) {
            double x = 0.0;
            for (int b = 0; b < n; ++b) x += alike(a, b) * s[static_cast<size_t>(b)];
            next[static_cast<size_t>(a)] = x;
            len += x * x;
        }
        if (!(len > 0.0)) return false;
        for (int a = 0; a < n; ++a) s[static_cast<size_t>(a)] = next[static_cast<size_t>(a)] / std::sqrt(len);
    }
    kind.assign(static_cast<size_t>(n), 0u);
    for (int a = 0; a < n; ++a) kind[static_cast<size_t>(a)] = s[static_cast<size_t>(a)] < 0.0 ? 1u : 0u;
    double sum[2] = {0.0, 0.0}, count[2] = {0.0, 0.0};
    for (int a = 0; a < n; ++a) for (int b = 0; b < a; ++b) {
        const int differ = kind[static_cast<size_t>(a)] != kind[static_cast<size_t>(b)];
        sum[differ] += t(a, b);
        count[differ] += 1.0;
    }
    int wrong = 0;
    if (count[0] == 0.0 || count[1] == 0.0) return false;
    const double same = sum[0] / count[0], other = sum[1] / count[1], middle = 0.5 * (same + other);
    for (int a = 0; a < n; ++a) for (int b = 0; b < a; ++b) wrong += (t(a, b) > middle) != (kind[static_cast<size_t>(a)] != kind[static_cast<size_t>(b)]);
    const auto ones = std::count(kind.begin(), kind.end(), uint8_t{1});
    return ones >= n / 8 && ones <= n - n / 8 && other > 1.02 * same && wrong * 5 < n * (n - 1) / 2;
}

