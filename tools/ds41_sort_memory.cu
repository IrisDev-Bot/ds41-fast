// tools/ds41_sort_memory.cu: puts the free memory of a Spark in order before a server starts (include/ds41_sort_memory.cuh)
//
//   ds41_sort_memory [--leave GiB] [--order ab|ba|turns]
//
// Takes the free memory but --leave GiB (6, at least 4), finds the two kinds of its pages, gives them back kind after kind and ends.
// Under 10 s, then it ends itself. No root rights, no files, nothing is written, nothing stays behind if it is interrupted.
// It stops at once if another process uses the GPU. Linux gives its file cache away for this, as it does for a server.
//
// Exit code: 0 done, or nothing to do. 1 not done, everything is as before. 2 wrong argument.

#include "ds41_sort_memory.cuh"

#include <cstdlib>
#include <cstring>
#include <string>

#include <unistd.h>

// Processes that use the GPU, as nvidia-smi knows them. false: cannot tell.
static bool gpu_processes(std::string* who) {
    std::FILE* p = popen("nvidia-smi --query-compute-apps=pid,name --format=csv,noheader 2>/dev/null", "r");
    if (!p) return false;
    char line[256];
    while (std::fgets(line, sizeof line, p)) if (std::strspn(line, " \t\n") != std::strlen(line)) *who += line;
    return pclose(p) == 0;
}

int main(int argc, char** argv) {
    using namespace ds41;
    double leave = 6.0;
    sort_memory::Order order = sort_memory::Order::kOneThenTwo;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i], v = i + 1 < argc ? argv[i + 1] : "";
        char* end = nullptr;
        if (a == "--leave" && !v.empty() && (leave = std::strtod(v.c_str(), &end), *end == 0)) ++i;
        else if (a == "--order" && (v == "ab" || v == "ba" || v == "turns")) { order = v == "ab" ? sort_memory::Order::kOneThenTwo : v == "ba" ? sort_memory::Order::kTwoThenOne : sort_memory::Order::kTurns; ++i; }
        else { std::fprintf(stderr, "ds41_sort_memory [--leave GiB, at least 4] [--order ab|ba|turns]\n"); return 2; }
    }
    if (!(leave >= 4.0 && leave < 1024.0)) { std::fprintf(stderr, "--leave: at least 4 GiB\n"); return 2; }
    std::string who;
    if (!gpu_processes(&who)) { std::fprintf(stderr, "nvidia-smi does not answer, cannot tell whether the GPU is free. Nothing done.\n"); return 1; }
    if (!who.empty()) { std::fprintf(stderr, "The GPU is in use, nothing done:\n%s", who.c_str()); return 1; }
    alarm(10); // the signal ends the process, and the driver takes all memory back
    if (cudaSetDevice(0) != cudaSuccess) { std::fprintf(stderr, "no CUDA device\n"); return 1; }
    sort_memory::Result r;
    const bool ok = sort_memory::sort_free_memory(static_cast<size_t>(leave * 1073741824.0), 3500.0, order, &r);
    return ok || r.sort.one_kind ? 0 : 1;
}
