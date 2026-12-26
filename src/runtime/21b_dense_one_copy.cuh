// src/runtime/21b_dense_one_copy.cuh — the large dense matrices in memory once, packed (ds41_dense_one_copy.hpp)
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/21b_dense_one_copy.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

struct Ds41Tp4Runtime::DenseOneCopy {
    ds41::dense_one::HostStore* store = nullptr;
    ds41::dense_one::Unpacker   gpu;
    std::vector<ds41::dense_one::Id> raw_ids; // matrices that no packed kernel reads
    std::vector<void*>          raw;          // and their memory
    uint64_t in_decode = 0u;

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
    DenseRaw(Ds41Tp4Runtime& rt, int layer, int group) noexcept : rt_(rt), layer_(layer), group_(group) {}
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
        if (!rt_.forward_is_prefill_ && rt_.dense_one_->in_decode++ == 0u) {
            std::fprintf(stderr, "[ds41_dense] a decode step unpacks %s of layer %d\n",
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
    const int       layer_, group_;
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
            for (int i = 0; i < p.n; ++i) ok = ok && z2b_bridge_->holds(p.block[static_cast<size_t>(i)].view);
            if (ok) continue;
            if (err_out) *err_out = "DS41_DENSE_ONE_COPY: " + std::string(ds41::dense_one::kind_name(k)) + " of layer " + std::to_string(L) + " is not in memory";
            return false;
        }
    }
    return true;
}

// Packs the matrices that the loader left in host memory, checks every byte and frees the raw ones. Runs before the
// expert slots are counted, so they get the difference.
bool Ds41Tp4Runtime::init_dense_one_copy(std::string* err_out) {
    namespace one = ds41::dense_one;
    using ds41::z2b::Z2bMatrixKind;
    if (!weights_->dense_store()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    auto fail = [&](const char* why) {
        if (err_out && err_out->empty()) *err_out = std::string("DS41_DENSE_ONE_COPY: ") + why;
        return false;
    };
    dense_one_ = std::make_unique<DenseOneCopy>();
    DenseOneCopy& d = *dense_one_;
    d.store  = weights_->dense_store();
    if (d.store->started) return fail("the raw weights are gone, load the pack again");
    d.store->started = true;
    const one::Layout layout = one::layout_of(*d.store);
    if (layout.bytes == 0u) return fail("the pack has no matrices of the expected shape");
    if (!check_cuda(d.gpu.init(layout), "dense buffer", err_out)) return false;

    struct Packer final : ds41::z2b::HostWeights {
        DenseOneCopy& d;
        uint32_t*     count  = nullptr; // differing words, on the GPU
        uint64_t      raw_bytes = 0u;
        uint32_t      matrices  = 0u;
        explicit Packer(DenseOneCopy& c) : d(c) {}
        static int kind_of(Z2bMatrixKind k) noexcept {
            return k == Z2bMatrixKind::WqB ? one::kWqB : k == Z2bMatrixKind::WoA ? one::kWoA :
                   k == Z2bMatrixKind::WoB ? one::kWoB : k == Z2bMatrixKind::SharedW2 ? one::kSharedW2 : -1;
        }
        Raw raw(int layer, Z2bMatrixKind kind) const noexcept override {
            const auto* m = d.store->find(layer, kind_of(kind));
            return m ? Raw{m->raw, static_cast<uint32_t>(m->block.rows), static_cast<uint32_t>(m->block.cols)} : Raw{};
        }
        bool packed(int layer, Z2bMatrixKind kind, uint64_t at, const ds41::z2b::Z2bView& view, const uint8_t* d_raw, cudaStream_t stream) noexcept override {
            const int   k = kind_of(kind);
            const auto* m = d.store->find(layer, k);
            if (!m) return false;
            auto&          p     = d.gpu.packed[static_cast<size_t>(layer)][static_cast<size_t>(k)];
            const uint32_t row   = static_cast<uint32_t>(m->block.cols);
            uint8_t* const out   = d.gpu.place(k) + at;
            uint32_t       bad   = 1u;
            if (p.n == 2 || at + static_cast<uint64_t>(view.N - 1u) * row + view.K > m->bytes() ||
                one::launch_unpack(view, out, row, stream) != cudaSuccess ||
                cudaMemsetAsync(count, 0, sizeof(uint32_t), stream) != cudaSuccess) return false;
            one::count_differences_kernel<<<1024, 256, 0, stream>>>(reinterpret_cast<const uint4*>(out), row / 16u,
                reinterpret_cast<const uint4*>(d_raw), view.K / 16u, view.N, count);
            if (cudaGetLastError() != cudaSuccess || cudaMemcpyAsync(&bad, count, sizeof(bad), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess || bad != 0u) return false;
            p.block[static_cast<size_t>(p.n++)] = {view, at};
            p.row_bytes = row;
            if (p.bytes() < m->bytes()) return true; // the other half comes next
            d.store->free_raw(layer, k);
            raw_bytes += p.bytes();
            ++matrices;
            return true;
        }
    } packer(d);
    if (!check_cuda(cudaMalloc(&packer.count, sizeof(uint32_t)), "dense check", err_out)) return false;
    d.raw.push_back(packer.count);

    auto zcfg = ds41::z2b::Z2bRuntimeConfig::from_env(min_free_ram_mib_);
    zcfg.dspark_enabled = zcfg.dspark_enabled && ds41::tp2_budget::env_z2b_mxfp8_for_world(weights_->world_size());
    zcfg.enabled = zcfg.all_dense = true;
    zcfg.selective = false;
    auto zb = std::make_unique<ds41::z2b::RuntimeBridge>();
    if (!zb->init_from_runtime_weights(*weights_, cfg_, kHiddenSize, kIndexHeads * kIndexHeadDim, kQLoraRank,
                                       [](int L) noexcept { return is_index_source_layer(L); }, stream_, zcfg, &packer) ||
        packer.matrices == 0u) {
        return fail("the matrices could not be packed, start without it");
    }
    z2b_bridge_ = zb.release();
    const auto& stats = z2b_bridge_->stats();

    // What stays raw gets its own memory and keeps its address.
    uint64_t left = 0u;
    for (int L = 0; L < kNumLayers; ++L) {
        for (int k = 0; k < one::kKinds; ++k) {
            const auto* m = d.store->find(L, k);
            if (!m || !m->raw) continue;
            d.gpu.packed[static_cast<size_t>(L)][static_cast<size_t>(k)] = {}; // the bridge took the first half back
            if (!check_cuda(one::place_raw(*d.store, L, k, d.raw), "dense raw", err_out)) return false;
            d.raw_ids.push_back({L, k});
            left += m->bytes();
        }
    }
    constexpr double kMiB = 1048576.0;
    std::fprintf(stderr, "[ds41_dense] rank=%d one copy: %u matrices of %.1f MiB packed into %.1f MiB, every byte checked, %.1f MiB stay raw, "
                 "buffer %.1f MiB, %.2f s (%.2f s packing)\n", weights_->rank(), packer.matrices, static_cast<double>(packer.raw_bytes) / kMiB,
                 static_cast<double>(stats.z2b_bytes_total) / kMiB, static_cast<double>(left) / kMiB, static_cast<double>(d.gpu.bytes()) / kMiB,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), stats.encode_ms / 1000.0);
    return true;
}
