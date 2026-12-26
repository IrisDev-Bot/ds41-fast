// src/engine/10d_image_rows.cuh: image rows on rank 0. The memory they need, the features from the cache or the encoder,
// and with ds41_engine_submit_image_source() the rows of one prefill chunk at a time (include/ds41_image_window.hpp).
#ifndef DS41_ENGINE_TU
#error "src/engine/10d_image_rows.cuh must only be included from src/ds41_engine.cu"
#endif

// Do `need` bytes of image rows fit beside those of the running requests?
inline bool image_rows_below_cap_locked(const ds41_engine_t* engine, uint64_t request_id, uint64_t need, bool source) noexcept {
    ds41::image_window::RowBytes rows;
    rows.add(need, source);
    for (const auto& [_, q] : engine->reqs) {
        rows.add(q.image_source ? q.image_need.row_bytes : q.vis_embeds.nbytes, q.image_source != nullptr);
    }
    if (rows.total() <= ds41::vision::kVisionMaxOutstandingSlabBytes) return true;
    std::fprintf(stderr, "[ds41_engine] submit_vl rejected req=%llu: %llu bytes of image rows with those of other requests, "
                 "the limit is %llu\n", static_cast<unsigned long long>(request_id), static_cast<unsigned long long>(rows.total()),
                 static_cast<unsigned long long>(ds41::vision::kVisionMaxOutstandingSlabBytes));
    return false;
}

// Free RAM above the floor for image rows and for the encoder, if a picture needs it.
inline uint64_t image_need_mib(const ds41_engine_t* engine, const ImageNeed& n) noexcept {
    if (n.row_bytes == 0u) return 0u;
    // Budget GPU slab + 2x host staging + TCP sync buffer + 64 MiB headroom
    const uint64_t rows_mib = (n.row_bytes * 4u + 1048575u) / 1048576u + 64u;
    return rows_mib + (n.encode.valid() ? vision_encoder_need_mib(engine, n.encode) : 0u); // 0 unless loaded on demand
}

inline bool image_ram_free_locked(ds41_engine_t* engine, uint64_t request_id, uint64_t need_mib) noexcept {
    size_t avail_mib = 0u;
    if (!read_proc_memavailable_mib(avail_mib)) return true;
    const uint64_t floor_mib = ds41::resolve_min_free_ram_mib(engine->cfg.min_free_ram_mib);
    if (avail_mib >= floor_mib + need_mib) return true;
    engine->vision_refused_need_mib = floor_mib + need_mib;
    std::fprintf(stderr,
        "[ds41_engine] no memory for the images of req=%llu: MemAvailable=%zu MiB < floor(%llu)+need(%llu) MiB\n",
        static_cast<unsigned long long>(request_id), avail_mib, static_cast<unsigned long long>(floor_mib),
        static_cast<unsigned long long>(need_mib));
    return false;
}

// RAM that prompts with a source still need. Context that grows leaves it free, or they would stop half-way.
inline uint64_t image_reserve_mib_locked(const ds41_engine_t* engine) noexcept {
    uint64_t mib = image_need_mib(engine, engine->image_submit_need);
    for (const auto& [_, q] : engine->reqs) {
        if (q.image_source) mib = std::max(mib, image_need_mib(engine, q.image_need));
    }
    return mib;
}

// Writes the rows of images[i] with needed(i) one behind the other to `slab`, from row `first_row` on: from the cached
// features or through the encoder, on all ranks with DS41_VISION_TP or DS41_VISION_DP. Nothing runs any more when it
// returns. `on_sync_lost` is called if a GPU wait failed: then the engine is stopped and the buffers stay allocated.
template <typename Needed, typename OnSyncLost>
ds41_status_t load_image_rows_locked(
    ds41_engine_t* engine,
    uint64_t request_id,
    ds41_image_ref_t* images,
    size_t num_images,
    Needed&& needed,
    DeviceVisionSlab& slab,
    size_t first_row,
    OnSyncLost&& on_sync_lost
) {
    cudaStream_t vs = engine->tp4_runtime.stream();
    const bool async_vis_admit = ds41::vision_roce::effective_local_vision_staging(
        ds41::vision_roce::env_vision_local_staging(static_cast<int>(engine->cfg.world_size)),
        engine->cluster.is_active(),
        engine->cluster.vision_roce_bcast_active(),
        engine->cluster.sparknet_ring4());
    const size_t row_elems = static_cast<size_t>(ds41::kHiddenSize);
    // Stage ALL host buffers participating in asynchronous GPU DMA (H2D cached features,
    // H2D FP32 patches, and D2H output/verify features) in engine-owned allocations
    // pre-allocated BEFORE queuing any GPU work. Caller-owned buffers (e.g. Rust
    // FeatureBuf mmap regions) are NEVER passed to cudaMemcpyAsync and are copied ONLY
    // after cudaStreamSynchronize(vs) succeeds, so lost GPU fences quarantine native
    // buffers without risking UAF on caller munmap/drop!
    struct VisD2hJob {
        size_t image_idx = 0u;
        uint32_t span_len = 0u;
        size_t nbytes = 0u;
        bool verify = false;
        const uint16_t* expected = nullptr;
        uint16_t* caller_out = nullptr;
        std::unique_ptr<uint16_t[]> d2h_stage;
    };
    struct VisH2dStage {
        std::unique_ptr<uint16_t[]> cached_bf16;
        std::unique_ptr<float[]> patches_f32;
    };
    // DS41_VISION_DP: rank k % world encodes image k of `dp_images`. Rank 0 encodes its own
    // images in the loop below and collects the others after it.
    auto log_vis_verify = [&](size_t i, bool same) {
        std::fprintf(stderr, "[ds41_engine] vision_feature_verify req=%llu image=%zu rows=%u %s\n",
                     static_cast<unsigned long long>(request_id), i, images[i].span_len,
                     same ? "match" : "MISMATCH");
    };
    std::vector<size_t> dp_images;
    if (engine->vision_dp_enabled && engine->cluster.is_active()) {
        for (size_t i = 0u; i < num_images; ++i) {
            const auto& im = images[i];
            const bool verify = im.patches_f32 && (im.flags & DS41_IMAGE_FLAG_VERIFY);
            if (needed(i) && (!im.features_bf16 || verify)) dp_images.push_back(i);
        }
    }
    const ds41::vision_dp::Plan dp_plan{engine->cfg.world_size, static_cast<uint32_t>(dp_images.size())};
    std::vector<uint8_t> dp_remote(num_images, 0u);
    std::vector<__nv_bfloat16*> dp_dst(num_images, nullptr);
    for (uint32_t k = 0u; k < dp_plan.count; ++k) dp_remote[dp_images[k]] = dp_plan.owner(k) != 0u;
    std::vector<VisH2dStage> h2d_stages(num_images);
    std::vector<VisD2hJob> d2h_jobs;
    std::vector<size_t> d2h_slot_for_image(num_images, static_cast<size_t>(-1));
    d2h_jobs.reserve(num_images);
    for (size_t i = 0u; i < num_images; ++i) {
        if (!needed(i) || dp_remote[i]) continue;
        const auto& im = images[i];
        const size_t nbytes = static_cast<size_t>(im.span_len) * row_elems * sizeof(uint16_t);
        const bool verify = im.features_bf16 && im.patches_f32 && (im.flags & DS41_IMAGE_FLAG_VERIFY);
        if (im.features_bf16 && !verify) {
            if (async_vis_admit) {
                auto buf = std::make_unique<uint16_t[]>(nbytes / sizeof(uint16_t));
                std::memcpy(buf.get(), im.features_bf16, nbytes);
                h2d_stages[i].cached_bf16 = std::move(buf);
            }
            continue;
        }
        // VisionEncoder1214::encode_span_from_host_patches uses cudaMemcpyAsync on vs
        // in both sync and async modes, so always stage caller patches in native memory!
        const ds41::vision::VisionGrid1214 grid{im.n_vit_h, im.n_vit_w};
        if (im.patches_f32 && grid.valid()) {
            const size_t patch_elems =
                static_cast<size_t>(grid.num_patches()) * ds41::vision::VisionConfig1214::kPatchDim;
            auto pbuf = std::make_unique<float[]>(patch_elems);
            std::memcpy(pbuf.get(), im.patches_f32, patch_elems * sizeof(float));
            h2d_stages[i].patches_f32 = std::move(pbuf);
        }
        if (im.features_out || verify) {
            VisD2hJob dj{};
            dj.image_idx = i;
            dj.span_len = im.span_len;
            dj.nbytes = nbytes;
            dj.verify = verify;
            dj.expected = im.features_bf16;
            dj.caller_out = im.features_out;
            if (async_vis_admit || !im.features_out) {
                dj.d2h_stage = std::make_unique<uint16_t[]>(nbytes / sizeof(uint16_t));
            }
            d2h_slot_for_image[i] = d2h_jobs.size();
            d2h_jobs.push_back(std::move(dj));
        }
    }
    VisionOffloadPinGuard vis_offload_pin;
    auto quarantine_vis_sync_loss = [&]() noexcept {
        on_sync_lost(); // the caller keeps the slot quarantined: its GPU fence was lost
        vis_offload_pin.disarm_for_quarantine();
        engine->fatal_faulted = true;
        engine->terminal_fault = true;
        engine->tp4_runtime.mark_teardown_quarantined();
        latch_kv_vmm_fatal_locked(engine, "vision admission stream synchronization failed");
        // Retain unresolved device slab and ALL native H2D/D2H DMA staging buffers in
        // process quarantine rather than freeing memory while GPU DMA may still run.
        slab.leak_for_quarantine();
        for (auto& stg : h2d_stages) {
            if (stg.cached_bf16) (void)stg.cached_bf16.release();
            if (stg.patches_f32) (void)stg.patches_f32.release();
        }
        for (auto& dj : d2h_jobs) {
            if (dj.d2h_stage) (void)dj.d2h_stage.release();
        }
    };
    struct VisStreamSyncGuard {
        cudaStream_t s = nullptr;
        bool armed = false;
        decltype(quarantine_vis_sync_loss)* on_sync_loss = nullptr;
        ~VisStreamSyncGuard() noexcept {
            if (armed && s != nullptr && cudaStreamSynchronize(s) != cudaSuccess) {
                if (on_sync_loss) (*on_sync_loss)();
            }
        }
    } vs_guard{vs, false, &quarantine_vis_sync_loss};
    // Set while workers still owe features. Leaving then must close the control sockets before any
    // rollback command goes out, also when an exception unwinds.
    struct VisDpPending {
        ClusterMesh* mesh = nullptr;
        void abort() noexcept {
            if (mesh) mesh->abort_after_vision_fault();
            mesh = nullptr;
        }
        ~VisDpPending() noexcept { abort(); }
    } dp_pending;
    auto sync_vis_before_fail = [&](ds41_status_t st) noexcept -> ds41_status_t {
        dp_pending.abort();
        if (vs_guard.armed) {
            vs_guard.armed = false;
            if (cudaStreamSynchronize(vs) != cudaSuccess) {
                quarantine_vis_sync_loss();
                return DS41_ERR_INTERNAL;
            }
        }
        return st;
    };
    const auto dp_t0 = std::chrono::steady_clock::now();
    std::vector<ds41::vision_dp::WireVisionEncodeHeader> dp_batch;
    if (dp_plan.active()) {
        for (const size_t i : dp_images) {
            dp_batch.push_back(ds41::vision_dp::make_header(
                images[i].n_vit_h, images[i].n_vit_w, engine->alloc_vision_chunk_seq()));
        }
        dp_pending.mesh = &engine->cluster;
        if (!engine->cluster.scatter_vision_dp(dp_batch, [&](uint32_t k) -> const void* {
                auto& host = engine->rank0_vis_patch_bf16_host;
                const float* src = images[dp_images[k]].patches_f32;
                host.resize(dp_batch[k].patch_bytes / sizeof(uint16_t));
                for (size_t pi = 0u; pi < host.size(); ++pi) host[pi] = ds41::vision::cpu_ref::f32_to_bf16_rn(src[pi]);
                return host.data();
            })) {
            std::fprintf(stderr, "[ds41_engine] submit_vl data-parallel patch scatter failed\n");
            return sync_vis_before_fail(DS41_ERR_INTERNAL);
        }
    }
    size_t row_off = first_row;
    for (size_t i = 0u; i < num_images; ++i) {
        if (!needed(i)) continue;
        auto& im = images[i];
        auto* dst = static_cast<__nv_bfloat16*>(slab.ptr) + row_off * row_elems;
        const size_t nbytes = static_cast<size_t>(im.span_len) * row_elems * sizeof(uint16_t);
        row_off += im.span_len;
        if (dp_remote[i]) {
            dp_dst[i] = dst;
            continue;
        }
        const bool verify = im.features_bf16 && im.patches_f32 && (im.flags & DS41_IMAGE_FLAG_VERIFY);
        if (im.features_bf16 && !verify) {
            if (async_vis_admit) vs_guard.armed = true;
            const void* src_bf16 = async_vis_admit
                ? static_cast<const void*>(h2d_stages[i].cached_bf16.get())
                : static_cast<const void*>(im.features_bf16);
            const cudaError_t cerr = async_vis_admit
                ? cudaMemcpyAsync(dst, src_bf16, nbytes, cudaMemcpyHostToDevice, vs)
                : cudaMemcpy(dst, src_bf16, nbytes, cudaMemcpyHostToDevice);
            if (cerr != cudaSuccess) {
                return sync_vis_before_fail(DS41_ERR_INTERNAL);
            }
            im.result = DS41_IMAGE_CACHED;
            continue;
        }
        ds41::vision::VisionGrid1214 grid{im.n_vit_h, im.n_vit_w};
        std::string enc_err;
        vs_guard.armed = true;
        const float* staged_patches = h2d_stages[i].patches_f32
            ? h2d_stages[i].patches_f32.get() : im.patches_f32;
        if (engine->vision_tp_enabled) {
            // The bound weights are this rank's TP4 slice, so there is no single-rank fallback.
            if (!engine->cluster.is_active()) {
                std::fprintf(stderr,
                    "[ds41_engine] submit_vl TP4 encode image[%zu] failed: cluster is not connected\n", i);
                return sync_vis_before_fail(DS41_ERR_INTERNAL);
            }
            const size_t patch_elems =
                static_cast<size_t>(grid.num_patches()) * ds41::vision::VisionConfig1214::kPatchDim;
            const uint32_t patch_bytes = static_cast<uint32_t>(patch_elems * sizeof(uint16_t));
            engine->rank0_vis_patch_bf16_host.resize(patch_elems);
            for (size_t pi = 0u; pi < patch_elems; ++pi) {
                engine->rank0_vis_patch_bf16_host[pi] =
                    ds41::vision::cpu_ref::f32_to_bf16_rn(staged_patches[pi]);
            }
            __nv_bfloat16* d_patches = engine->vision_encoder.ensure_bf16_patch_stage(grid, &enc_err);
            if (!d_patches) {
                std::fprintf(stderr, "[ds41_engine] submit_vl TP4 patch stage image[%zu] failed: %s\n",
                             i, enc_err.c_str());
                const ds41_status_t vst = engine->vision_encoder.last_alloc_oom()
                    ? DS41_ERR_OOM_FLOOR : DS41_ERR_INTERNAL;
                return sync_vis_before_fail(vst);
            }
            const ds41::vision_roce::VisionBcastPlan vplan =
                ds41::vision_roce::plan_vision_roce_bcast_bytes_state(
                    patch_bytes,
                    engine->cluster.vision_roce_chunk_cap_bytes(),
                    engine->cluster.vision_roce_transport_state());
            if (vplan.is_fatal()) {
                std::fprintf(stderr, "[ds41_engine] submit_vl TP4 vision transport faulted\n");
                engine->cluster.abort_after_vision_fault();
                return sync_vis_before_fail(DS41_ERR_INTERNAL);
            }
            if (cudaMemcpyAsync(d_patches, engine->rank0_vis_patch_bf16_host.data(),
                                patch_bytes, cudaMemcpyHostToDevice, vs) != cudaSuccess) {
                return sync_vis_before_fail(DS41_ERR_INTERNAL);
            }
            const uint32_t enc_seq = engine->alloc_vision_chunk_seq();
            bool tx_ok = false;
            if (vplan.use_roce()) {
                tx_ok = engine->cluster.broadcast_vision_encode_roce_meta(
                            grid.n_vit_h, grid.n_vit_w, enc_seq, patch_bytes, vplan) &&
                        engine->cluster.ring_bcast_root0_bytes(
                            d_patches, nullptr, vplan.total_bytes, vplan.chunk_cap_bytes,
                            vs, enc_seq, nullptr);
            } else {
                tx_ok = engine->cluster.broadcast_vision_encode(
                    grid.n_vit_h, grid.n_vit_w, enc_seq,
                    engine->rank0_vis_patch_bf16_host.data(), patch_bytes);
            }
            if (!tx_ok) {
                std::fprintf(stderr, "[ds41_engine] submit_vl TP4 broadcast_vision_encode image[%zu] failed\n", i);
                engine->cluster.abort_after_vision_fault();
                return sync_vis_before_fail(DS41_ERR_INTERNAL);
            }
            const ds41::vision::VisionAllReduceF32Fn ar_cb =
                [engine](float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq) -> bool {
                    return engine->cluster.vision_allreduce_f32(d_buf, num_elems, stream, seq);
                };
            const uint32_t seq_base = enc_seq * 128u;
            if (!engine->vision_encoder.encode_and_assemble_span_tp(
                    d_patches, grid, dst, ar_cb, seq_base, vs,
                    ds41::vision::VisionConfig1214{}, &enc_err)) {
                std::fprintf(stderr, "[ds41_engine] submit_vl TP4 encode image[%zu] failed: %s\n",
                             i, enc_err.c_str());
                engine->cluster.abort_after_vision_fault();
                return sync_vis_before_fail(DS41_ERR_INTERNAL);
            }
            if (cudaStreamSynchronize(vs) != cudaSuccess) {
                vs_guard.armed = false;
                engine->cluster.abort_after_vision_fault();
                quarantine_vis_sync_loss();
                return DS41_ERR_INTERNAL;
            }
            vs_guard.armed = false;
            // Ring collectives run on the stream: a GPU wait that times out sets the ring fault
            // and lets the stream finish, so a clean sync alone does not prove the features.
            if (!engine->cluster.probe_ring_pending_nonpoisoning()) {
                std::fprintf(stderr,
                    "[ds41_engine] submit_vl TP4 encode image[%zu] failed: ring fault during encode\n", i);
                engine->cluster.abort_after_vision_fault();
                return sync_vis_before_fail(DS41_ERR_INTERNAL);
            }
            // Both checks above are local. A worker can still fail after its last AllReduce send.
            if (!engine->cluster.wait_vision_encode_acks(
                    grid.n_vit_h, grid.n_vit_w, enc_seq, &enc_err)) {
                std::fprintf(stderr,
                    "[ds41_engine] submit_vl TP4 encode image[%zu] failed: %s\n", i, enc_err.c_str());
                engine->cluster.abort_after_vision_fault();
                return sync_vis_before_fail(DS41_ERR_INTERNAL);
            }
            engine->cluster.note_collective_sync();
        } else {
            ds41_status_t vst = DS41_OK;
            if (!acquire_vision_offload_locked(
                    engine, vis_offload_pin, vision_grid_extra_need_mib(grid), &vst, &enc_err)) {
                std::fprintf(stderr, "[ds41_engine] submit_vl lazy vision reload image[%zu] failed: %s\n",
                             i, enc_err.c_str());
                return sync_vis_before_fail(vst);
            }
            if (!engine->vision_encoder.encode_span_from_host_patches(
                    staged_patches, grid, dst, vs, ds41::vision::VisionConfig1214{}, &enc_err)) {
                std::fprintf(stderr, "[ds41_engine] submit_vl encode image[%zu] failed: %s\n", i, enc_err.c_str());
                const ds41_status_t est = engine->vision_encoder.last_alloc_oom()
                    ? DS41_ERR_OOM_FLOOR : DS41_ERR_INTERNAL;
                return sync_vis_before_fail(est);
            }
        }
        im.result = DS41_IMAGE_ENCODED;
        if (im.features_out || verify) {
            const size_t didx = d2h_slot_for_image[i];
            if (async_vis_admit) {
                vs_guard.armed = true;
                if (cudaMemcpyAsync(d2h_jobs[didx].d2h_stage.get(), dst, nbytes, cudaMemcpyDeviceToHost, vs) != cudaSuccess) {
                    return sync_vis_before_fail(DS41_ERR_INTERNAL);
                }
            } else {
                uint16_t* host = im.features_out ? im.features_out : d2h_jobs[didx].d2h_stage.get();
                if (cudaStreamSynchronize(vs) != cudaSuccess) {
                    vs_guard.armed = false;
                    quarantine_vis_sync_loss();
                    return DS41_ERR_INTERNAL;
                }
                vs_guard.armed = false;
                if (cudaMemcpy(host, dst, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    return sync_vis_before_fail(DS41_ERR_INTERNAL);
                }
                if (verify) log_vis_verify(i, std::memcmp(host, im.features_bf16, nbytes) == 0);
            }
        }
    }
    if (dp_plan.active()) {
        // The workers started before rank 0 did, so what is left to wait for is mostly transfer time.
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(ds41::vision_roce::kVisionLegacyStagedForwardDeadlineMs);
        std::vector<uint16_t> span;
        for (uint32_t k = 0u; k < dp_plan.count; ++k) {
            if (dp_plan.owner(k) == 0u) continue;
            const size_t i = dp_images[k];
            auto& im = images[i];
            const size_t nbytes = static_cast<size_t>(im.span_len) * row_elems * sizeof(uint16_t);
            span.resize(nbytes / sizeof(uint16_t));
            std::string rx_err;
            if (!engine->cluster.recv_vision_dp_report(dp_batch[k], dp_plan.owner(k), span.data(), deadline, &rx_err)) {
                std::fprintf(stderr, "[ds41_engine] submit_vl data-parallel image[%zu] failed: %s\n", i, rx_err.c_str());
                return sync_vis_before_fail(DS41_ERR_INTERNAL);
            }
            if (cudaMemcpy(dp_dst[i], span.data(), nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                return sync_vis_before_fail(DS41_ERR_INTERNAL);
            }
            im.result = DS41_IMAGE_ENCODED;
            if (im.features_out) std::memcpy(im.features_out, span.data(), nbytes);
            if (im.features_bf16) log_vis_verify(i, std::memcmp(span.data(), im.features_bf16, nbytes) == 0);
        }
        dp_pending.mesh = nullptr;
        if (dp_plan.all_workers_report()) engine->cluster.note_collective_sync();
        std::fprintf(stderr, "[ds41_engine] data-parallel vision req=%llu: %u images on %u ranks in %.1f ms\n",
                     static_cast<unsigned long long>(request_id), dp_plan.count,
                     std::min(dp_plan.count, dp_plan.world),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dp_t0).count());
    }
    if (cudaStreamSynchronize(vs) != cudaSuccess) {
        vs_guard.armed = false;
        quarantine_vis_sync_loss();
        return DS41_ERR_INTERNAL;
    }
    vs_guard.armed = false;
    vis_offload_pin.release();
    if (async_vis_admit) {
        for (const auto& dj : d2h_jobs) {
            const uint16_t* actual = dj.d2h_stage.get();
            if (dj.caller_out) {
                std::memcpy(dj.caller_out, actual, dj.nbytes);
            }
            if (dj.verify) log_vis_verify(dj.image_idx, std::memcmp(actual, dj.expected, dj.nbytes) == 0);
        }
    }
    return DS41_OK;
}

inline bool waits_for_image_memory(const ActiveReq& r) noexcept {
    return r.images_retry_at != std::chrono::steady_clock::time_point{} && std::chrono::steady_clock::now() < r.images_retry_at;
}

// ds41_engine_submit_image_source(): loads the rows of the images in the chunk [lo, hi) that runs next. If that fails for
// this request alone, the request is marked as faulted and the others go on. If only memory is short beside other requests,
// it waits for them first (waits_for_image_memory), at most a minute.
inline ds41_status_t load_chunk_images_locked(ds41_engine_t* engine, uint64_t id, ActiveReq& r, int32_t lo, int32_t hi) {
    namespace iw = ds41::image_window;
    constexpr size_t kRowBytes = static_cast<size_t>(ds41::kHiddenSize) * sizeof(uint16_t);
    const iw::Window w = iw::window(r.images, lo, hi);
    if (w.empty() || r.vis_positions.empty()) return DS41_OK;
    const size_t first_row = static_cast<size_t>(
        std::lower_bound(r.vis_positions.begin(), r.vis_positions.end(), static_cast<uint32_t>(r.images[w.first].start)) -
        r.vis_positions.begin());
    if (r.vis_embeds.ptr && r.vis_first_row == first_row && r.vis_embeds.nbytes == w.rows * kRowBytes) return DS41_OK;
    const auto t0 = std::chrono::steady_clock::now();
    bool sync_lost = false;
    size_t encoded = 0u;
    const auto load = [&](ds41_image_ref_t* images, size_t n, size_t row) {
        const bool encodes = std::any_of(images, images + n, [](const ds41_image_ref_t& im) {
            return im.patches_f32 != nullptr && (im.features_bf16 == nullptr || (im.flags & DS41_IMAGE_FLAG_VERIFY) != 0u);
        });
        // DS41_VISION_ASYNC: a half-encoded image of another request is in the workspace of the encoder.
        while (encodes && engine->vision_encoder.open_job() != 0u) {
            if (!run_vision_quantum_locked(engine)) return DS41_ERR_INTERNAL;
        }
        const ds41_status_t st = load_image_rows_locked(engine, id, images, n, [](size_t) { return true; }, r.vis_embeds, row,
                                                        [&]() noexcept { sync_lost = true; });
        encoded += static_cast<size_t>(std::count_if(images, images + n, [](const ds41_image_ref_t& im) {
            return im.result == DS41_IMAGE_ENCODED;
        }));
        return st;
    };
    const auto load_all = [&]() -> ds41_status_t {
        r.vis_embeds.reset();
        encoded = 0u;
        // A quarter less than image_need_mib() has kept free, so that small changes elsewhere do not stop the request. The
        // encoder checks its own memory when it is loaded.
        if (!image_ram_free_locked(engine, id, (w.rows * kRowBytes * 3u + 1048575u) / 1048576u + 64u)) return DS41_ERR_OOM_FLOOR;
        bool oom = false;
        if (!r.vis_embeds.alloc(w.rows * kRowBytes, &oom)) return oom ? DS41_ERR_OOM_FLOOR : DS41_ERR_INTERNAL;
        r.vis_first_row = first_row;
        return r.image_source->read(w, engine->cfg.world_size, load);
    };
    const auto stopped = [&] {
        return sync_lost || engine_has_terminal_fault(engine) || (engine->cluster.is_active() && !engine->cluster.is_healthy());
    };
    ds41_status_t st = load_all();
    if (st == DS41_ERR_OOM_FLOOR && !stopped()) {
        const uint64_t floor_mib = ds41::resolve_min_free_ram_mib(engine->cfg.min_free_ram_mib);
        const auto room = make_room_for_vision_locked(engine, floor_mib + image_need_mib(engine, r.image_need));
        if (room == ds41::kv_vmm::MakeRoom::kFatal) return DS41_ERR_INTERNAL;
        if (room == ds41::kv_vmm::MakeRoom::kEnough) st = load_all();
    }
    engine->vision_refused_need_mib = 0u; // for a submit that can make room
    if (st != DS41_OK && stopped()) return DS41_ERR_INTERNAL;
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - t0).count();
    const bool waited = r.images_wait_since != std::chrono::steady_clock::time_point{};
    if (st == DS41_ERR_OOM_FLOOR && engine->reqs.size() > 1u && (!waited || now - r.images_wait_since < std::chrono::minutes(1))) {
        r.vis_embeds.reset();
        if (!waited) {
            r.images_wait_since = now;
            std::fprintf(stderr, "[ds41_engine] req=%llu waits for memory for its images at %d..%d\n",
                         static_cast<unsigned long long>(id), lo, hi);
        }
        r.images_retry_at = now + std::chrono::milliseconds(250);
        return DS41_OK;
    }
    r.images_wait_since = r.images_retry_at = {};
    if (st != DS41_OK) {
        r.vis_embeds.reset();
        r.fault = st == DS41_ERR_OOM_FLOOR ? ds41::numeric_guard::Fault::kImageMemory : ds41::numeric_guard::Fault::kImage;
        std::fprintf(stderr, "[ds41_engine] images of req=%llu at %d..%d failed after %.1f ms (rc=%d): the request ends\n",
                     static_cast<unsigned long long>(id), lo, hi, ms, static_cast<int>(st));
        return DS41_OK;
    }
    std::fprintf(stderr, "[ds41_engine] images of req=%llu at %d..%d: %zu images, %zu rows, %zu encoded in %.1f ms\n",
                 static_cast<unsigned long long>(id), lo, hi, w.last - w.first, w.rows, encoded, ms);
    return DS41_OK;
}
