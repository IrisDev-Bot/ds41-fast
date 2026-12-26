// Counts for every layer how many escape words per row tile the packed (Z2B) form of the dense matrices needs, which
// decides the kernels that can read it: whole matrices (one Spark) and the halves of both ranks (two Sparks).
//
//   count_packed_words_host <rank file> [<rank file> ...]
//
// One file: a pack with whole matrices. Several files: the ranks of a split pack in order; the parts of the columns of
// shared W2 are put side by side. Reads past the page cache, so a running server keeps its memory.
#include "ds41_z2b_mxfp8.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
using namespace ds41;
using Bytes = std::vector<uint8_t>;

[[noreturn]] void die(const std::string& why) { std::fprintf(stderr, "%s\n", why.c_str()); std::exit(1); }

struct Pack {
    struct Tensor { uint32_t dtype, ndim; uint64_t shape[4], offset, bytes; };
    int fd = -1;
    std::map<std::string, Tensor> tensors;

    explicit Pack(const char* path) {
        fd = ::open(path, O_RDONLY | O_DIRECT);
        if (fd < 0) die(std::string("cannot open ") + path);
        const Bytes head = read(0, 56);
        if (std::memcmp(head.data(), "DS41PACK", 8) != 0) die("not a pack");
        uint64_t n, table;
        std::memcpy(&n, head.data() + 24, 8); std::memcpy(&table, head.data() + 32, 8);
        const Bytes t = read(table, n * 232);
        for (uint64_t i = 0; i < n; ++i) {
            const uint8_t* e = t.data() + i * 232;
            Tensor x{};
            std::memcpy(&x.dtype, e + 128, 4); std::memcpy(&x.ndim, e + 136, 4);
            std::memcpy(x.shape, e + 144, 32); std::memcpy(&x.offset, e + 176, 8); std::memcpy(&x.bytes, e + 184, 8);
            tensors[std::string(reinterpret_cast<const char*>(e), strnlen(reinterpret_cast<const char*>(e), 128))] = x;
        }
    }
    Bytes read(uint64_t at, size_t bytes) const {
        constexpr size_t A = 4096, Step = 8u << 20;
        const uint64_t from = at / A * A;
        const size_t skip = at - from;
        void* buf = nullptr;
        if (posix_memalign(&buf, A, Step) != 0) die("no memory");
        Bytes out(bytes);
        for (size_t done = 0; done < skip + bytes;) {
            const ssize_t got = ::pread(fd, buf, Step, from + done);
            if (got <= 0) die("short read");
            const size_t a = std::max(done, skip), b = std::min(done + size_t(got), skip + bytes);
            if (b > a) std::memcpy(out.data() + a - skip, static_cast<uint8_t*>(buf) + a - done, b - a);
            done += size_t(got);
        }
        std::free(buf);
        return out;
    }
    Bytes weight(const std::string& name, uint64_t rows, uint64_t cols) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) die("missing " + name);
        const Tensor& t = it->second;
        if (t.dtype != 2 || t.ndim != 2 || t.shape[0] != rows || t.shape[1] != cols || t.bytes != rows * cols) die("another shape or type: " + name);
        return read(t.offset, t.bytes);
    }
};

struct Count { uint32_t words; double bits; bool packed; };
Count count(const Bytes& w, uint32_t n, uint32_t k) {
    const Bytes scale(size_t{n / 32} * (k / 32), 127); // the words depend on the weights only
    z2b::Z2bEncodeOptions o;
    o.threads = 4; o.allow_delta4_scales = false; // as the server packs them
    z2b::Z2bBlob b;
    if (!z2b::encode_mxfp8(w.data(), scale.data(), n, k, z2b::ScaleMode::Block32x32Raw8, o, b)) die("cannot be packed");
    return {b.hdr.max_rowtile_words, b.stats.bits_per_weight, b.compressed};
}
Bytes cut(const Bytes& w, uint32_t cols, uint32_t r0, uint32_t n, uint32_t c0, uint32_t k) {
    Bytes out(size_t{n} * k);
    for (uint32_t r = 0; r < n; ++r) std::memcpy(out.data() + size_t{r} * k, w.data() + size_t{r0 + r} * cols + c0, k);
    return out;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) die("count_packed_words_host <rank file> [<rank file> ...]");
    std::vector<Pack> packs;
    for (int i = 1; i < argc; ++i) packs.emplace_back(argv[i]);
    struct Kind { const char* name; const char* tensor; uint32_t rows, cols; bool by_rows; };
    const Kind kinds[] = {{"wq_b", "attn.wq_b.weight", 32768, 1280, true}, {"wo_a", "attn.wo_a.weight", 8192, 4096, true},
                          {"wo_b", "attn.wo_b.weight", 5120, 8192, false}, {"shared_w2", "ffn.shared_experts.w2.weight", 5120, 2304, false}};
    std::map<std::string, std::vector<uint32_t>> all;
    std::printf("layer matrix whole half0 half1 bits_whole\n");
    for (int layer = 0; layer < 40; ++layer) {
        for (const Kind& k : kinds) {
            const std::string name = "layers." + std::to_string(layer) + "." + k.tensor;
            Bytes w;
            if (std::strcmp(k.name, "shared_w2") == 0 && packs.size() > 1) {
                const uint32_t part = k.cols / uint32_t(packs.size());
                w.resize(size_t{k.rows} * k.cols);
                for (size_t p = 0; p < packs.size(); ++p) {
                    const Bytes q = packs[p].weight(name, k.rows, part);
                    for (uint32_t r = 0; r < k.rows; ++r) std::memcpy(w.data() + size_t{r} * k.cols + p * part, q.data() + size_t{r} * part, part);
                }
            } else {
                w = packs[0].weight(name, k.rows, k.cols);
            }
            const Count whole = count(w, k.rows, k.cols);
            Count half[2];
            for (uint32_t h = 0; h < 2; ++h)
                half[h] = k.by_rows ? count(cut(w, k.cols, h * k.rows / 2, k.rows / 2, 0, k.cols), k.rows / 2, k.cols)
                                    : count(cut(w, k.cols, 0, k.rows, h * k.cols / 2, k.cols / 2), k.rows, k.cols / 2);
            std::printf("%d %s %u %u %u %.3f%s\n", layer, k.name, whole.words, half[0].words, half[1].words, whole.bits,
                        whole.packed && half[0].packed && half[1].packed ? "" : " NOT PACKED");
            all[std::string(k.name) + " whole"].push_back(whole.words);
            for (const Count& h : half) all[std::string(k.name) + " half"].push_back(h.words);
        }
        std::fflush(stdout);
    }
    for (auto& [name, v] : all) {
        std::sort(v.begin(), v.end());
        std::printf("summary %-16s n %zu min %u median %u p90 %u max %u\n", name.c_str(), v.size(), v.front(), v[v.size() / 2], v[v.size() * 9 / 10], v.back());
    }
}
