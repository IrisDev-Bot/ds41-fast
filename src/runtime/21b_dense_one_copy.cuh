// src/runtime/21b_dense_one_copy.cuh — the large dense matrices in memory once, packed (ds41_dense_one_copy.hpp)
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/21b_dense_one_copy.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

struct Ds41Tp4Runtime::DenseOneCopy {
    ds41::dense_one::HostStore* store = nullptr;
    ds41::dense_one::Unpacker   gpu;
    std::vector<ds41::dense_one::Id> raw_ids; // matrices that no packed kernel reads
    std::vector<void*>          raw;          // and their memory
    uint64_t in_decode  = 0u;
    uint64_t lists_mib  = 0u; // cpu_list_mib() before the packing
    uint64_t freed_mib  = 0u; // host memory of the raw matrices

    ~DenseOneCopy() {
        if (store) show_all(false);
        for (const auto& id : raw_ids) store->gone(id.layer, id.kind);
        for (void* p : raw) (void)cudaFree(p);
    }
    void show(int layer, int group, bool on) noexcept {
        for (int k = 0; k < ds41::dense_one::kKinds; ++k) {
            if (ds41::dense_one::group_of(k) == group && gpu.matrix(layer, k).n != 0) store->point(layer, k, on ? gpu.place(k) : nullptr);
        }
    }
    // For the warm-up at the start, which reads addresses of all layers at once and whatever bytes are there.
    void show_all(bool on) noexcept {
        for (int L = 0; L < kNumLayers; ++L) {
            for (int g = 0; g < ds41::dense_one::kGroups; ++g) show(L, g, on);
        }
    }
};

// The address that a pass will read the matrix at, for a choice that is made before.
uintptr_t Ds41Tp4Runtime::dense_address(const Fp8WeightView& w, int kind) const noexcept {
    return w.packed_only ? reinterpret_cast<uintptr_t>(dense_one_->gpu.place(kind)) : ds41::dense_one::bits(w.weight);
}

// The raw weights of one sublayer, from need() until the end of the scope. The scope ends when the kernels are launched.
struct Ds41Tp4Runtime::DenseRaw {
    DenseRaw(Ds41Tp4Runtime& rt, int layer, int group, int rows) noexcept : rt_(rt), layer_(layer), group_(group), rows_(rows) {}
    ~DenseRaw() {
        if (!stream_) return;
        rt_.dense_one_->show(layer_, group_, false);
        rt_.dense_one_->gpu.launched(group_, stream_);
    }
    DenseRaw(const DenseRaw&)            = delete;
    DenseRaw& operator=(const DenseRaw&) = delete;

    // Right in front of every launch that reads raw weights. Prefill does that in each layer. A decode step only does if a
    // packed kernel does not take its rows, which is right, but slow.
    cudaError_t need(cudaStream_t stream) {
        if (!rt_.dense_one_ || stream_) return cudaSuccess; // all raw, or the pointers are set already
        // The middle of a long prompt is not marked as prefill, but it has more rows than any decode step.
        if (!rt_.forward_is_prefill_ && rows_ <= kDecodeGraphMaxM && rt_.dense_one_->in_decode++ == 0u) {
            std::fprintf(stderr, "[ds41_dense] a decode step of %d rows unpacks %s of layer %d\n", rows_,
                         group_ == ds41::dense_one::kAttn ? "the attention" : "the shared expert", layer_);
        }
        const cudaError_t st = rt_.dense_one_->gpu.need(layer_, group_, stream);
        if (st != cudaSuccess) return st;
        rt_.dense_one_->show(layer_, group_, true);
        stream_ = stream;
        return cudaSuccess;
    }

private:
    Ds41Tp4Runtime& rt_;
    const int       layer_, group_, rows_;
    cudaStream_t    stream_ = nullptr;
};

void Ds41Tp4Runtime::dense_graph_ran() noexcept {
    if (dense_one_) dense_one_->gpu.graph_ran(stream_);
}

// At the end of every start with the switch on, whatever path it took: each matrix is packed and its blobs are in memory, or
// it is raw for good. Anything else would compute with freed memory later.
bool Ds41Tp4Runtime::dense_complete(std::string* err_out) const {
    if (!dense_one_) return true;
    for (int L = 0; L < kNumLayers; ++L) {
        const LayerWeights& lw = weights_->layer(L);
        if (!lw.bound) continue;
        const Fp8WeightView* const views[ds41::dense_one::kKinds] = {&lw.wq_b, &lw.wo_a, &lw.wo_b, &lw.shared_w2};
        for (int k = 0; k < ds41::dense_one::kKinds; ++k) {
            const Fp8WeightView& w = *views[k];
            const auto&          p = dense_one_->gpu.matrix(L, k);
            bool ok = w.packed_only ? z2b_bridge_ && p.bytes() == static_cast<uint64_t>(w.rows) * static_cast<uint64_t>(w.cols)
                                    : p.n == 0 && ds41::dense_one::is_set(w.weight);
            for (int i = 0; i < p.n; ++i) ok = ok && z2b_bridge_->holds(L, ds41::dense_one::kMatrixKind[k], i == 1, p.block[static_cast<size_t>(i)].view);
            if (ok) continue;
            if (err_out) *err_out = "DS41_DENSE_ONE_COPY: " + std::string(ds41::dense_one::kind_name(k)) + " of layer " + std::to_string(L) + " is not in memory";
            return false;
        }
    }
    return true;
}

// What the packing has given back and MemAvailable does not show yet: the growth of the kernel's lists, at most what was
// freed. Each node adds its own number before the nodes agree on the smallest count of slots.
uint64_t Ds41Tp4Runtime::dense_free_mib() const noexcept {
    if (!dense_one_ || dense_one_->lists_mib == 0u) return 0u;
    const uint64_t now = ds41::dense_one::cpu_list_mib();
    const uint64_t mib = std::min(now > dense_one_->lists_mib ? now - dense_one_->lists_mib : 0u, dense_one_->freed_mib);
    std::fprintf(stderr, "[ds41_dense] rank=%d %llu MiB more are free than MemAvailable says\n", weights_->rank(), static_cast<unsigned long long>(mib));
    return mib;
}

// Packs the matrices that the loader left in host memory, checks every byte and frees the raw ones. Runs before the
// expert slots are counted, so they get the difference.
bool Ds41Tp4Runtime::init_dense_one_copy(std::string* err_out) {
    namespace one = ds41::dense_one;
    if (!weights_->dense_store()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    auto fail = [&](const char* why) {
        if (err_out && err_out->empty()) *err_out = std::string("DS41_DENSE_ONE_COPY: ") + why;
        return false;
    };
    dense_one_ = std::make_unique<DenseOneCopy>();
    DenseOneCopy& d = *dense_one_;
    d.raw.reserve(kNumLayers * one::kKinds); // no allocation is lost and no pointer stays if host memory runs out
    d.raw_ids.reserve(kNumLayers * one::kKinds);
    d.store  = weights_->dense_store();
    if (d.store->started) return fail("the raw weights are gone, load the pack again");
    d.store->started = true;
    const one::Layout layout = one::layout_of(*d.store);
    if (layout.bytes == 0u) { // no matrix of the expected shape in the pack, and so none that the loader left out
        dense_one_.reset();
        return true;
    }
    if (!check_cuda(d.gpu.init(layout), "dense buffer", err_out)) return false;

    d.lists_mib = one::cpu_list_mib();
    one::Packer packer(*d.store, d.gpu);
    if (!check_cuda(packer.init(), "dense check", err_out)) return false;

    auto zcfg = ds41::z2b::Z2bRuntimeConfig::from_env(min_free_ram_mib_);
    zcfg.dspark_enabled = zcfg.dspark_enabled && ds41::tp2_budget::env_z2b_mxfp8_for_world(weights_->world_size());
    zcfg.enabled = zcfg.all_dense = true;
    zcfg.selective = false;
    auto zb = std::make_unique<ds41::z2b::RuntimeBridge>();
    if (ds41::page_kinds::mode(std::getenv("DS41_PAGE_KINDS")) != 0) { // more than needed, the raw matrices are larger
        std::array<size_t, ds41::page_kinds::kLayers> most{};
        for (int L = 0; L < kNumLayers; ++L) {
            for (int k = 0; k < one::kKinds; ++k) if (const auto* m = d.store->find(L, k)) most[static_cast<size_t>(L)] += m->bytes();
        }
        if (!ds41::page_kinds::stock(most, min_free_ram_mib_, weights_->rank())) return fail("memory could not be given back");
    }
    const bool some  = zb->init_from_runtime_weights(*weights_, cfg_, kHiddenSize, kIndexHeads * kIndexHeadDim, kQLoraRank,
                                                     [](int L) noexcept { return is_index_source_layer(L); }, stream_, zcfg, &packer);
    size_t sorted_pages = 0u;
    if (!ds41::page_kinds::give_back_rest(&sorted_pages) || d.gpu.blobs.lost()) return fail("memory could not be given back");
    if (sorted_pages != 0u) {
        std::fprintf(stderr, "[ds41_memory] rank=%d packed weights: %zu of %zu MiB lie in sorted pages\n", weights_->rank(),
                     sorted_pages * ds41::page_kinds::kPageBytes >> 20, d.gpu.blobs.bytes() >> 20);
    }
    const auto stats = zb->stats();
    // Without an error nothing was worth packing, or there is too little memory for it. Then all matrices stay raw.
    if (some ? packer.matrices == 0u : stats.disabled_by_error || packer.matrices != 0u) {
        return fail("the matrices could not be packed, start with DS41_DENSE_ONE_COPY=0");
    }
    if (some) z2b_bridge_ = zb.release();

    uint64_t left = 0u;
    if (!check_cuda(one::place_rest(*d.store, d.gpu, d.raw, d.raw_ids, left), "dense raw", err_out)) return false;
    d.freed_mib = (packer.raw_bytes + left) >> 20;
#ifdef __GLIBC__
    (void)::malloc_trim(0u); // the encoder's memory
#endif
    constexpr double kMiB = 1048576.0;
    std::fprintf(stderr, "[ds41_dense] rank=%d one copy: %u matrices of %.1f MiB packed into %.1f MiB, every byte checked, %.1f MiB stay raw, "
                 "buffer %.1f MiB, %.2f s (%.2f s packing)\n", weights_->rank(), packer.matrices, static_cast<double>(packer.raw_bytes) / kMiB,
                 static_cast<double>(stats.z2b_bytes_total) / kMiB, static_cast<double>(left) / kMiB, static_cast<double>(d.gpu.bytes()) / kMiB,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), stats.encode_ms / 1000.0);
    return true;
}
