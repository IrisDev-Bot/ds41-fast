// src/runtime/21b_dense_one_copy.cuh — the large dense matrices in memory once, packed (ds41_dense_one_copy.hpp)
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/21b_dense_one_copy.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

struct Ds41Tp4Runtime::DenseOneCopy {
    ds41::dense_one::HostStore* store = nullptr;
    ds41::dense_one::Layout     layout{};
    uint8_t*                    buffer = nullptr;
    std::array<std::array<ds41::z2b::Z2bView, ds41::dense_one::kKinds>, kNumLayers> packed{}; // N == 0: raw on the GPU
    std::vector<void*>          raw; // matrices that no packed kernel reads
    struct Part {
        ds41::dense_one::BufferOwner owner;
        cudaEvent_t                  unpacked = nullptr;
        cudaEvent_t                  read     = nullptr;
    };
    std::array<Part, ds41::dense_one::kGroups> parts{};
    uint64_t unpacks = 0u, in_decode = 0u;

    ~DenseOneCopy() {
        if (store) show_all(false);
        for (void* p : raw) (void)cudaFree(p);
        for (Part& p : parts) {
            if (p.unpacked) (void)cudaEventDestroy(p.unpacked);
            if (p.read) (void)cudaEventDestroy(p.read);
        }
        if (buffer) (void)cudaFree(buffer);
    }
    uint8_t* place(int kind) const noexcept { return buffer + layout.at[static_cast<size_t>(kind)]; }
    const ds41::z2b::Z2bView& view(int layer, int kind) const noexcept {
        return packed[static_cast<size_t>(layer)][static_cast<size_t>(kind)];
    }
    void show(int layer, int group, bool on) noexcept {
        for (int k = 0; k < ds41::dense_one::kKinds; ++k) {
            if (ds41::dense_one::group_of(k) == group && view(layer, k).N != 0u) store->point(layer, k, on ? place(k) : nullptr);
        }
    }
    // For the warm-up at the start, which reads addresses of all layers at once and whatever bytes are there.
    void show_all(bool on) noexcept {
        for (int L = 0; L < kNumLayers; ++L) {
            for (int g = 0; g < ds41::dense_one::kGroups; ++g) show(L, g, on);
        }
    }
};

// Unpacks one part of `layer` on `stream`, unless it is there. The caller launches its kernels on the same stream.
cudaError_t Ds41Tp4Runtime::dense_unpack(int layer, int group, cudaStream_t stream) {
    DenseOneCopy& d = *dense_one_;
    auto&         p = d.parts[static_cast<size_t>(group)];
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaError_t st = cudaStreamIsCapturing(stream, &cap);
    if (st != cudaSuccess) return st;
    const bool recording = cap != cudaStreamCaptureStatusNone;
    const auto s = p.owner.begin(layer, stream, recording);
    if (s.wait_readers) st = cudaStreamWaitEvent(stream, p.read, 0);
    if (st == cudaSuccess && s.wait_unpack) st = cudaStreamWaitEvent(stream, p.unpacked, 0);
    if (st == cudaSuccess && s.unpack) {
        for (int k = 0; k < ds41::dense_one::kKinds && st == cudaSuccess; ++k) {
            const auto& w = d.view(layer, k);
            if (ds41::dense_one::group_of(k) == group && w.N != 0u) st = ds41::dense_one::launch_unpack(w, d.place(k), w.K, stream);
        }
        ++d.unpacks;
        if (st == cudaSuccess && !recording) st = cudaEventRecord(p.unpacked, stream);
    }
    if (st != cudaSuccess) p.owner.forget(stream);
    return st;
}

// The raw weights of one sublayer, from need() until the end of the scope. The scope ends when the kernels are launched.
struct Ds41Tp4Runtime::DenseRaw {
    DenseRaw(Ds41Tp4Runtime& rt, int layer, int group) noexcept : rt_(rt), layer_(layer), group_(group) {}
    ~DenseRaw() {
        if (!stream_) return;
        DenseOneCopy& d = *rt_.dense_one_;
        auto&         p = d.parts[static_cast<size_t>(group_)];
        d.show(layer_, group_, false);
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool recording = cudaStreamIsCapturing(stream_, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone;
        if (!recording && cudaEventRecord(p.read, stream_) != cudaSuccess) (void)cudaStreamSynchronize(stream_);
        p.owner.end(stream_, recording);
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
        const cudaError_t st = rt_.dense_unpack(layer_, group_, stream);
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

// A graph that unpacks has been started: what the buffer holds afterwards is not what the owner remembers.
void Ds41Tp4Runtime::dense_graph_ran() noexcept {
    if (!dense_one_) return;
    for (auto& p : dense_one_->parts) {
        if (p.owner.recorded()) p.owner.forget(stream_);
    }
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
    d.layout = one::layout_of(*d.store);
    if (d.layout.bytes == 0u) return fail("the pack has no matrices of the expected shape");
    if (!check_cuda(cudaMalloc(&d.buffer, d.layout.bytes), "dense buffer", err_out)) return false;
    for (auto& p : d.parts) {
        if (!check_cuda(cudaEventCreateWithFlags(&p.unpacked, cudaEventDisableTiming), "dense event", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&p.read, cudaEventDisableTiming), "dense event", err_out)) return false;
    }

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
        const uint8_t* raw(int layer, Z2bMatrixKind kind) const noexcept override {
            const auto* m = d.store->find(layer, kind_of(kind));
            return m ? m->raw : nullptr;
        }
        bool packed(int layer, Z2bMatrixKind kind, const ds41::z2b::Z2bView& view, const uint8_t* d_raw, cudaStream_t stream) noexcept override {
            const int      k     = kind_of(kind);
            const auto*    m     = d.store->find(layer, k);
            const uint64_t bytes = static_cast<uint64_t>(view.N) * view.K;
            uint32_t       bad   = 1u;
            if (!m || m->bytes() != bytes || m->block.cols != view.K ||
                one::launch_unpack(view, d.place(k), view.K, stream) != cudaSuccess ||
                cudaMemsetAsync(count, 0, sizeof(uint32_t), stream) != cudaSuccess) return false;
            one::count_differences_kernel<<<1024, 256, 0, stream>>>(reinterpret_cast<const uint4*>(d_raw),
                reinterpret_cast<const uint4*>(d.place(k)), bytes / sizeof(uint4), count);
            if (cudaGetLastError() != cudaSuccess || cudaMemcpyAsync(&bad, count, sizeof(bad), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess || bad != 0u) return false;
            d.packed[static_cast<size_t>(layer)][static_cast<size_t>(k)] = view;
            d.store->free_raw(layer, k);
            raw_bytes += bytes;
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
            void* p = nullptr;
            if (!check_cuda(cudaMalloc(&p, m->bytes()), "dense raw", err_out)) return false;
            d.raw.push_back(p);
            if (!check_cuda(cudaMemcpy(p, m->raw, m->bytes(), cudaMemcpyHostToDevice), "dense raw", err_out)) return false;
            left += m->bytes();
            d.store->stays_raw(L, k, static_cast<const uint8_t*>(p));
        }
    }
    constexpr double kMiB = 1048576.0;
    std::fprintf(stderr, "[ds41_dense] rank=%d one copy: %u matrices of %.1f MiB packed into %.1f MiB, every byte checked, %.1f MiB stay raw, "
                 "buffer %.1f MiB, %.2f s (%.2f s packing)\n", weights_->rank(), packer.matrices, static_cast<double>(packer.raw_bytes) / kMiB,
                 static_cast<double>(stats.z2b_bytes_total) / kMiB, static_cast<double>(left) / kMiB, static_cast<double>(d.layout.bytes) / kMiB,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), stats.encode_ms / 1000.0);
    return true;
}
