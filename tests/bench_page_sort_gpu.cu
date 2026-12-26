// tests/bench_page_sort_gpu.cu: is sort_pages (include/ds41_page_sort.cuh) right, and how long does it take? One GB10.
//
// Takes --gib GiB in pages of 2 MiB and sorts them. Then the judges:
//   sets    random sets of 128 pages inside a kind, read by the kernel of bench_memory_units_gpu.cu (agent `scales`):
//           about 258 GB/s is pure, 252 is 3 % wrong, 234 is a plain mix. Set of all "unknown" pages the same way.
//   again   a second sorting with other references: share of equal answers
//   slow    --slow N: every page N times beside kind 1 and N times beside kind 2, in another order each time
// --shapes 1: how far apart are equal and different pairs with other ways to read? (warps, rows of a page, order of the rows)
//
//   bench_page_sort_gpu [--gib N] [--slow N] [--shapes 1] [--limit ms] [--repeat N] [--csv file] [--raw file]
//
//   slow has references of its own, found from 24 x 64 pairs read eight times.
// Exit code: 0 all judges agree, 1 they do not, 2 error.

#include "ds41_page_sort.cuh"

#include <cuda.h>

#include <cstdlib>
#include <cstring>
#include <random>
#include <string>

namespace ps = ds41::page_sort;

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)
#define CU(x) do { const CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { std::fprintf(stderr, "CUDA driver error %d at line %d\n", static_cast<int>(e_), __LINE__); std::exit(2); } } while (0)

constexpr int kSet = 128;

// Reads `units` (a power of two) pages, 4 KiB rows in mixed order over all of them.
__global__ void read_units(const uint8_t* base, const uint32_t* at, uint32_t units, uint32_t* sink) {
    const uint32_t rows = units * 512u;
    uint32_t x = 0u;
    for (uint32_t i = blockIdx.x; i < rows; i += 4u * gridDim.x) {
        uint4 v[4];
        #pragma unroll
        for (uint32_t u = 0; u < 4u; ++u) {
            const uint32_t j = i + u * gridDim.x, r = (j * 0x9E3Bu) & (rows - 1u);
            v[u] = j < rows ? __ldg(reinterpret_cast<const uint4*>(base + static_cast<size_t>(at[r >> 9]) * ps::kPageBytes + static_cast<size_t>(r & 511u) * 4096) + threadIdx.x) : uint4{0u, 0u, 0u, 0u};
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    if (x == 0x9E3779B9u) atomicExch(&sink[threadIdx.x & 63], x);
}

// The times of every test of a sorting, for --raw: pages, us.
struct Recorder {
    ps::GpuReader reader; std::FILE* f;
    bool operator()(const uint32_t* pages, int tests, int per, float* us) {
        const bool ok = reader(pages, tests, per, us);
        for (int t = 0; ok && t < tests; ++t) std::fprintf(f, "%d,%u,%u,%.4f\n", per, pages[t * per], pages[t * per + 1], us[t]);
        return ok;
    }
};

static double since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }
static double quant(std::vector<double> v, double q) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5)]; }

int main(int argc, char** argv) {
    long gib = 100; int slow = 0, shapes = 0, repeat = 2, seed = 1; double limit = 5000.0; std::string csv, raw;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--gib")) gib = std::atol(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--slow")) slow = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--shapes")) shapes = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--repeat")) repeat = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--seed")) seed = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--limit")) limit = std::atof(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--raw")) raw = argv[i + 1];
        else if (!std::strcmp(argv[i], "--csv")) csv = argv[i + 1];
        else { std::fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
    }
    if (gib < 2 || repeat < 1 || slow < 0 || limit <= 0.0) { std::fprintf(stderr, "--gib from 2, --repeat from 1, --slow from 0, --limit above 0\n"); return 2; }
    const auto available_gib = []() { long kib = 0; char line[128]; if (std::FILE* f = std::fopen("/proc/meminfo", "r")) { while (std::fgets(line, sizeof line, f)) if (std::sscanf(line, "MemAvailable: %ld", &kib) == 1) break; std::fclose(f); } return kib >> 20; };
    if (available_gib() < gib + 10) { std::fprintf(stderr, "%ld GiB of memory available, %ld and 10 to spare needed\n", available_gib(), gib); return 2; }
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    const size_t n = static_cast<size_t>(gib) * 512, total = n * ps::kPageBytes;
    CUmemAllocationProp ap{};
    ap.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    ap.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    CUdeviceptr va = 0;
    CU(cuMemAddressReserve(&va, total, 1ULL << 30, 0, 0));
    auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < n; ++i) { if (i % 512 == 0 && available_gib() < 8) { std::fprintf(stderr, "memory runs out\n"); return 2; } CUmemGenericAllocationHandle h; CU(cuMemCreate(&h, ps::kPageBytes, &ap, 0)); CU(cuMemMap(va + i * ps::kPageBytes, ps::kPageBytes, 0, h, 0)); CU(cuMemRelease(h)); }
    CUmemAccessDesc acc{}; acc.location = ap.location; acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CU(cuMemSetAccess(va, total, &acc, 1));
    std::printf("%zu pages of 2 MiB taken in %.2f s, %d SMs\n", n, since(t0), prop.multiProcessorCount);
    const uint8_t* const base = reinterpret_cast<const uint8_t*>(va);
    std::mt19937 rng(static_cast<unsigned>(seed));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    uint32_t *at, *sink; CK(cudaMalloc(&at, n * 4)); CK(cudaMalloc(&sink, 256));

    auto sets = [&](std::vector<uint32_t> v, int most) { // GB/s of random sets of kSet pages
        std::shuffle(v.begin(), v.end(), rng);
        const int count = std::min(most, static_cast<int>(v.size()) / kSet);
        std::vector<double> gbps;
        if (count == 0) return gbps;
        CK(cudaMemcpy(at, v.data(), static_cast<size_t>(count) * kSet * 4, cudaMemcpyHostToDevice));
        std::vector<cudaEvent_t> ev(static_cast<size_t>(count) + 1);
        for (auto& e : ev) CK(cudaEventCreate(&e));
        read_units<<<2 * prop.multiProcessorCount, 256, 0, st>>>(base, at + (count - 1) * kSet, kSet, sink);
        CK(cudaEventRecord(ev[0], st));
        for (int l = 0; l < count; ++l) { read_units<<<2 * prop.multiProcessorCount, 256, 0, st>>>(base, at + l * kSet, kSet, sink); CK(cudaEventRecord(ev[static_cast<size_t>(l) + 1], st)); }
        CK(cudaStreamSynchronize(st));
        for (size_t l = 0; l < static_cast<size_t>(count); ++l) { float ms; CK(cudaEventElapsedTime(&ms, ev[l], ev[l + 1])); gbps.push_back(kSet * ps::kPageBytes / (ms * 1e6)); }
        for (auto& e : ev) CK(cudaEventDestroy(e));
        return gbps;
    };
    double mixed = 1e9;
    auto judge = [&](const std::vector<uint8_t>& k) {
        std::vector<uint32_t> of[3], all;
        for (size_t i = 0; i < n; ++i) { of[k[i]].push_back(static_cast<uint32_t>(i)); all.push_back(static_cast<uint32_t>(i)); }
        const auto a = sets(of[1], 100), b = sets(of[2], 100), u = sets(of[0], 100), m = sets(all, 100);
        std::printf("    random sets of 128 pages, GB/s, median (5 %% to 95 %%): kind 1 %.1f (%.1f to %.1f), kind 2 %.1f (%.1f to %.1f), unknown %.1f, all pages %.1f\n",
                    quant(a, .5), quant(a, .05), quant(a, .95), quant(b, .5), quant(b, .05), quant(b, .95), quant(u, .5), quant(m, .5));
        std::fflush(stdout);
        mixed = quant(m, .5);
        return std::min(quant(a, .5), quant(b, .5));
    };

    // Kinds of 24 + 64 random pages out of all their pairs, read eight times: the references of the slow judge and of --shapes.
    // Not taken from the sorting.
    struct Signs { std::vector<uint32_t> page, list; std::vector<int> side, row, col; };
    auto find_signs = [&](ps::GpuReader& reader) {
        Signs q;
        while (q.page.size() < 88) { const uint32_t p = static_cast<uint32_t>(rng() % n); if (std::find(q.page.begin(), q.page.end(), p) == q.page.end()) q.page.push_back(p); }
        for (int k = 0; k < 1536; ++k) {
            const int a = k % 24, b = (k + k / 24) % 64;
            q.row.push_back(a); q.col.push_back(b);
            q.list.push_back(q.page[static_cast<size_t>(a)]); q.list.push_back(q.page[static_cast<size_t>(24 + b)]);
        }
        std::vector<std::vector<float>> us(8, std::vector<float>(1536));
        for (auto& v : us) if (!reader(q.list.data(), 1536, 2, v.data())) { std::printf("error %s\n", cudaGetErrorString(reader.error())); std::exit(2); }
        double m[24][64], x[24], y[64];
        for (size_t i = 0; i < 1536; ++i) { std::vector<double> v; for (auto& u : us) v.push_back(u[i]); m[q.row[i]][q.col[i]] = quant(v, .5); }
        for (int turn = 0; turn < 2; ++turn) {
            for (auto& l : m) { double s = 0; for (double v : l) s += v / 64; for (double& v : l) v -= s; }
            for (int b = 0; b < 64; ++b) { double s = 0; for (auto& l : m) s += l[b] / 24; for (auto& l : m) l[b] -= s; }
        }
        for (int b = 0; b < 64; ++b) y[b] = m[0][b];
        for (int turn = 0; turn < 50; ++turn) {
            double s = 0; for (int a = 0; a < 24; ++a) { x[a] = 0; for (int b = 0; b < 64; ++b) x[a] += m[a][b] * y[b]; s += x[a] * x[a]; } for (double& v : x) v /= std::sqrt(s);
            s = 0; for (int b = 0; b < 64; ++b) { y[b] = 0; for (int a = 0; a < 24; ++a) y[b] += m[a][b] * x[a]; s += y[b] * y[b]; } for (double& v : y) v /= std::sqrt(s);
        }
        for (double v : x) q.side.push_back(v > 0);
        for (double v : y) q.side.push_back(v <= 0);
        return q;
    };

    if (shapes) { // the same 24 x 64 pairs with every shape: distance of the two humps against their width
        ps::GpuReader reader(base, n);
        const Signs q = find_signs(reader);
        std::vector<float> t(1536);
        std::printf("one line a shape: equal and different pairs in us, sd of one test, distance in sd, per sqrt(us) of reading\n");
        for (uint32_t warps : {4u, 3u, 5u, 6u, 8u, 2u}) for (uint32_t rows : {1024u, 512u}) for (uint32_t mul : {0x9Bu, 1u, 341u, 511u}) {
            if (warps != 4u && (rows != 1024u || mul != 0x9Bu)) continue;
            reader.shape.warps = warps; reader.shape.rows = rows; reader.shape.mul = mul;
            if (!reader(q.list.data(), 1536, 2, t.data())) { std::printf("error %s\n", cudaGetErrorString(reader.error())); return 2; }
            std::vector<double> of[2], off;
            const auto different = [&q](size_t i) { return q.side[static_cast<size_t>(q.row[i])] != q.side[static_cast<size_t>(24 + q.col[i])]; };
            for (size_t i = 0; i < t.size(); ++i) of[different(i)].push_back(t[i]);
            const double s[2] = {quant(of[0], .5), quant(of[1], .5)};
            for (size_t i = 0; i < t.size(); ++i) off.push_back(std::fabs(t[i] - s[different(i)]));
            const double sd = quant(off, .683);
            std::printf("  warps %2u, rows %4u, order %3u: %6.2f %6.2f us (%4.1f %%), sd %.2f, apart %.2f, per sqrt(us) %.2f\n", warps, rows, mul, s[0], s[1], 100 * (s[1] / s[0] - 1), sd, (s[1] - s[0]) / sd, (s[1] - s[0]) / sd / std::sqrt(0.5 * (s[0] + s[1])));
            std::fflush(stdout);
        }
    }

    std::vector<uint8_t> first(n), kinds(n);
    if (std::FILE* f = raw.empty() ? nullptr : std::fopen(raw.c_str(), "w")) {
        const auto start = std::chrono::steady_clock::now();
        auto elapsed = [start]() { return 1e3 * since(start); };
        Recorder rec{{base, n}, f}; ps::Report r;
        ps::PageSorter<Recorder, decltype(elapsed)> sorter(rec, elapsed, n, limit);
        const bool fine = sorter.run(kinds.data(), r);
        char line[512]; ps::print_line(line, sizeof line, r, fine);
        std::printf("raw times written | %s\n", line);
        std::fclose(f);
    }
    double pure = 1e9, agree = 1.0; bool ok = true;
    ps::Known known;
    for (int turn = 0; turn < repeat; ++turn) {
        ps::Report r;
        std::fflush(stdout);
        ok = ps::sort_pages(base, n, limit, kinds.data(), &r, turn ? &known : nullptr);
        char line[512]; ps::print_line(line, sizeof line, r, ok);
        std::printf("%s | %d tests, %d of them again\n", line, r.tests, r.again);
        if (!ok) break;
        pure = std::min(pure, judge(kinds));
        if (turn == 0) {
            first = kinds; // 64 pages of each kind for the next turn
            const size_t from = rng() % n;
            for (size_t i = 0; i < n; ++i) { const size_t p = (from + i * 7919) % n; if (kinds[p] && known.page[kinds[p] - 1].size() < 64) known.page[kinds[p] - 1].push_back(base + p * ps::kPageBytes); }
        } else {
            size_t same = 0, both = 0; for (size_t i = 0; i < n; ++i) if (first[i] && kinds[i]) { ++both; same += first[i] == kinds[i]; }
            agree = std::min(agree, static_cast<double>(same) / static_cast<double>(std::max<size_t>(1, both)));
            std::printf("    against the first sorting: %.2f %% equal of %zu pages known in both\n", 100.0 * static_cast<double>(same) / static_cast<double>(std::max<size_t>(1, both)), both);
        }
    }
    if (slow && ok) {
        t0 = std::chrono::steady_clock::now();
        ps::GpuReader reader(base, n);
        const Signs q0 = find_signs(reader);
        std::vector<uint32_t> ref[2];
        for (size_t i = 0; i < q0.page.size(); ++i) ref[q0.side[i]].push_back(q0.page[i]);
        std::printf("slow judge: %zu and %zu references of its own\n", ref[0].size(), ref[1].size());
        if (ref[0].size() < 16 || ref[1].size() < 16) { std::printf("NOT JUDGED\n"); return 1; }
        std::vector<double> diff(n, 0.0), half[2] = {std::vector<double>(n, 0.0), std::vector<double>(n, 0.0)};
        std::vector<uint32_t> order(n); for (size_t i = 0; i < n; ++i) order[i] = static_cast<uint32_t>(i);
        std::vector<float> us(n);
        for (int turn = 0; turn < 2 * slow; ++turn) {
            std::shuffle(order.begin(), order.end(), rng);
            const auto& q = ref[turn & 1]; std::vector<uint32_t> list; list.reserve(2 * n);
            for (size_t i = 0; i < n; ++i) { size_t k = (i * 7 + static_cast<size_t>(turn) * 5) % q.size(); if (q[k] == order[i]) k = (k + 3) % q.size(); list.push_back(order[i]); list.push_back(q[k]); }
            if (!reader(list.data(), static_cast<int>(n), 2, us.data())) { std::printf("error %s\n", cudaGetErrorString(reader.error())); return 2; }
            for (size_t i = 0; i < n; ++i) { // against the mean of the 512 tests around it
                static double sum; if (i == 0) { sum = 0; for (size_t j = 0; j < 512; ++j) sum += us[j]; } else if (i >= 257 && i + 255 < n) sum += us[i + 255] - us[i - 257];
                half[(turn >> 1) & 1][order[i]] += (turn & 1 ? 1.0 : -1.0) * std::clamp(us[i] - sum / 512, -4.0, 4.0) / slow;
            }
        }
        for (size_t i = 0; i < n; ++i) diff[i] = half[0][i] + half[1][i]; // above 0: faster with kind 1
        const double lo = quant(diff, .001), hi = quant(diff, .999); int bin[40] = {0};
        for (double d : diff) bin[std::clamp(static_cast<int>((d - lo) / (hi - lo) * 40), 0, 39)]++;
        std::printf("slow: %d times beside each kind, %.1f s, us beside kind 2 minus us beside kind 1, %.2f to %.2f:", slow, since(t0), lo, hi); for (int b : bin) std::printf(" %d", b);
        int best = 10; for (int b = 10; b < 30; ++b) if (bin[b] < bin[best]) best = b;
        const double cut = lo + (best + 0.5) / 40 * (hi - lo);
        std::vector<uint8_t> truth(n); size_t split = 0;
        for (size_t i = 0; i < n; ++i) { truth[i] = diff[i] > cut ? 1 : 2; split += (half[0][i] > cut / 2) != (half[1][i] > cut / 2); }
        std::printf("\n    its two halves differ in %.2f %% of the pages\n", 100.0 * static_cast<double>(split) / static_cast<double>(n));
        const double own = judge(truth);
        size_t right = 0, k = 0; for (size_t i = 0; i < n; ++i) if (first[i]) { ++k; right += first[i] == truth[i]; }
        if (2 * right < k) { right = k - right; for (auto& t : truth) t = static_cast<uint8_t>(3 - t); } // the numbers of the judge are its own
        if (own < 1.05 * mixed || split > n / 20) { std::printf("the slow judge is not sure itself\n"); ok = false; }
        agree = std::min(agree, static_cast<double>(right) / static_cast<double>(std::max<size_t>(1, k)));
        std::printf("    the first sorting is right for %.2f %% of the %zu pages it knows, %zu unknown\n", 100.0 * static_cast<double>(right) / static_cast<double>(std::max<size_t>(1, k)), k, n - k);
        if (std::FILE* f = csv.empty() ? nullptr : std::fopen(csv.c_str(), "w")) { for (size_t i = 0; i < n; ++i) std::fprintf(f, "%zu,%d,%d,%.3f,%.3f\n", i, first[i], truth[i], half[0][i], half[1][i]); std::fclose(f); }
    }
    const bool pass = ok && pure > 1.05 * mixed && agree > 0.98;
    std::printf("%s: sets of one kind %.1f GB/s at least, all pages %.1f, equal answers %.2f %% at least\n", pass ? "PASS" : "FAIL", ok ? pure : 0.0, mixed, 100.0 * agree);
    CK(cudaStreamDestroy(st)); CK(cudaFree(at)); CK(cudaFree(sink));
    CU(cuMemUnmap(va, total)); CU(cuMemAddressFree(va, total));
    return pass ? 0 : 1;
}
