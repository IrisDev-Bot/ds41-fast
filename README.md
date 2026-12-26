# ds41-fast ⚡

**Run [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on one to four NVIDIA DGX Sparks: original weights, lossless, with or without a switch.**

There is no framework underneath. A custom C++/CUDA engine runs the model, the Sparks talk to each other over 200G RoCE, and a small Rust server speaks the OpenAI and Anthropic APIs. One or two Sparks keep the most used experts in RAM and read the others from the SSD.

Version **v0.19.0** · [Changelog](CHANGELOG.md) · [Quick start](#-quick-start) · [Docs](#-docs)

## 🧭 Pick your topology

| Topology | You need | Status | SparkIndex 2.3 | Decode, average§ | Decode, prose§ | Prefill, 128K |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **[TP=4 Switched](docs/tp4.md)** | 4 Sparks, 200G RoCE switch | ✅ Default | **95.3**\* | 103.1&nbsp;tok/s | 89.7&nbsp;tok/s | 18,143&nbsp;tok/s |
| **[TP=4 Switchless Ring](docs/switchless-ring.md)** | 4 Sparks, 4 cables | ✅ Qualified (opt-in build) | **95.5**\* | 107.5&nbsp;tok/s | 93.9&nbsp;tok/s | 17,782&nbsp;tok/s |
| **[TP=3 Switchless Ring](docs/tp3.md)** | 3 Sparks, 3 cables | ✅ Qualified | **85.2** | TBD-301&nbsp;tok/s | TBD-302&nbsp;tok/s | TBD-315&nbsp;tok/s |
| **[TP=2](docs/tp2.md)** | 2 Sparks, 1 cable | ✅ Qualified | **74.6**‡ | TBD-201&nbsp;tok/s | TBD-202&nbsp;tok/s | TBD-215&nbsp;tok/s |
| **[TP=1](docs/tp1.md)** | 1 Spark | ✅ Qualified | **62.3**‡ | TBD-101&nbsp;tok/s | TBD-102&nbsp;tok/s | TBD-115&nbsp;tok/s |

\*SparkIndex 2.3 rescales against the fastest entry on the board: `v0.18.0` TP=4 Switchless Ring scores **95.5 (#1 Unchanged / #2 Overall)** uncapped on current anchors (where `v0.15.0` TP=4 Switched scores `93.4`; `95.3` was its score at release). The other columns: GPU clock capped at 2,200&nbsp;MHz.

‡v0.19.0, calculated with the script of the board on 2026-12-25. The scale moves with new entries.

§Geometric mean of 30 prompts: code, prose, structured, agentic, long context and multilingual. The speeds are the ones from [Performance](#-performance).

TP is the number of Sparks that share the model. Build and APIs are the same everywhere, but a pack of the weights only works for the number of Sparks it was made for.

## ✨ What you get

- **Lossless:** original weights, no lossy quantization, and the same output alone or under load
- **Fast:** 108&nbsp;tok/s on average for one stream and up to 553&nbsp;tok/s across 64 streams on four Sparks, with or without a switch. One stream gets TBD-309&nbsp;tok/s on three, TBD-209&nbsp;tok/s on two and TBD-109&nbsp;tok/s on one
- **Prefix caching:** on four Sparks, a short new turn on a 64K conversation gets its first token in 628&nbsp;ms instead of 4,229&nbsp;ms, and cached prompts replay in 4–14&nbsp;ms
- **Long context:** up to 1M tokens per request, up to 128K tokens per answer, 64 request slots (one and two Sparks: 16)
- **Vision:** PNG and JPEG input, up to 128 images (26,214 image tokens) per request, about 20 new ones of 1024×1024 at a time, with 3.55× faster tensor-core image attention and nothing extra to download
- **Three APIs:** OpenAI `/v1/chat/completions` and [`/v1/responses`](docs/running.md#responses-api), Anthropic `/v1/messages` (works with Claude Code), with live streaming of thinking, text and tool calls

Everything above is on by default. Optional: [turn vision off](docs/vision.md#enable-or-disable-vision), [steer with a GLP vector or serve stock + Weightless side by side](docs/glp.md#serving-stock-and-weightless-glp-simultaneously---glp-dual-model), or [change any setting](docs/tuning.md).

## 📊 Performance

Default settings, vision on, CUDA 13.5.79 build, GPU clock capped at 2,200&nbsp;MHz except where noted. Speeds are in tok/s.

| Test | TP=4 Switched (v0.15.0) | TP=4 Switchless Ring (v0.17.0) | TP=3 Switchless Ring (v0.20.0) | TP=2 (v0.20.0) | TP=1 (v0.20.0) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| One stream, average§ | 103.1† | **107.5** | TBD-301 | TBD-201 | TBD-101 |
| One stream, prose | 89.7† | **93.9** | TBD-302 | TBD-202 | TBD-102 |
| One stream, code | 113.1† | **121.1** | TBD-303 | TBD-203 | TBD-103 |
| One stream, structured | 118.1† | **123.1** | TBD-304 | TBD-204 | TBD-104 |
| 8 streams, total | 213.7 | **215.3** | TBD-311 | TBD-211 | TBD-111 |
| 32 streams, total | **409.2** | 403.9 | 324.9 (v0.19.0) | – | – |
| 64 streams, total | 547.5 | **553.2** | 450.6 (v0.19.0) | – | – |
| Cold prefill, 32K | 16,961 | **17,086** | TBD-313 | TBD-213 | TBD-113 |
| Cold prefill, 128K | **18,143** | 17,782 | TBD-315 | TBD-215 | TBD-115 |
| Cold prefill, 256K | 17,728 | **17,730** | TBD-316 | TBD-216 | TBD-116 |

One stream is [`speedbench`](https://github.com/knapcio/speedbench) quick. The other rows are [`sparkDash`](https://github.com/MiaAI-Lab/sparkDash), and prefill is the length of the prompt divided by the time to the first token ([how](docs/benchmarks.md#how-sparkdash-measures)). †v0.14.0.

Each topology also has a full run of [SparkModelBench](https://github.com/enntity/sparkmodelbench) with other prompts, and all found 24 of 24 needles. Its speeds are on the pages of the topologies.

**More for TP=4 Switchless Ring (v0.18.0):** SparkModelBench `#1 Unchanged` / `#2 Overall`, quality `11/12`, fidelity `20.0/20.0`, `24/24` needles in `47.32 s`, staggered C4 `13.41 s`, C8 `311.9 tok/s` and structured decode `194.8 tok/s` (`#1 Overall`), all uncapped. RealMark `1,779.0 · 98.1% (A)` is from v0.17.0.

**More for TP=3 (v0.16.0, like its SparkIndex):** SparkModelBench quality 11/12 and fidelity 20.0/20.0, RealMark quick 1,641.3 · 98.5% (A).

**TP=2 and TP=1:** SparkIndex and SparkModelBench are from v0.19.0. The launcher starts both with 16 streams at once (`DS41_MAX_SLOTS`, up to 64).

All results: [TP=4 Switched](docs/tp4.md#results) · [TP=4 Ring](docs/switchless-ring.md#benchmarks) · [TP=3](docs/tp3.md#benchmarks) · [TP=2](docs/tp2.md#results) · [TP=1](docs/tp1.md#results) · [benchmarks and methods](docs/benchmarks.md) · [what "lossless" covers](docs/quality.md)

## 🚀 Quick start

Run everything from **rank 0**, the first Spark. It needs SSH without a password to every Spark, including itself, and about 1.1&nbsp;TB of free disk space. One Spark needs no SSH.

1. **Pick a topology** in the table above and cable the Sparks as its page shows.
2. **[Build](docs/running.md#1-build-on-gb10)** the engine and the server. For the numbers above, use the [CUDA 13.5.79 build](docs/running.md#optional-side-by-side-cuda-13579-build-ptx-9192).
3. **[Download and pack](docs/running.md#2-pin-the-checkpoint-and-pack-all-ranks)** the model for your number of Sparks.
4. **[Copy](docs/running.md#3-distribute-and-verify-each-rank)** each Spark its share. For steps 3 and 4 with one or two Sparks, see [TP=1](docs/tp1.md#pack-the-model) or [TP=2](docs/tp2.md#pack-the-model).
5. **Configure and launch:**

```bash
cp -n scripts/cluster.conf.example cluster.conf    # or cluster1, cluster2, cluster3.conf.example
"${EDITOR:-vi}" cluster.conf                       # hosts, addresses, RDMA devices
scripts/cluster_start.sh --config cluster.conf --dry-run
scripts/cluster_start.sh --config cluster.conf

curl -fsS http://127.0.0.1:8199/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Say hello."}],"max_tokens":64}'
```

The number of hosts in the file selects the topology. To stop, run `scripts/cluster_stop.sh --config cluster.conf`.

The server listens on `127.0.0.1:8199` on rank 0 only and has no authentication. Cached prefixes are shared between requests, so [turn caching off](docs/running.md#multi-turn-prefix-caching) if your users must be kept apart.

**Upgrading?** [Keep your packs](docs/running.md#upgrading-from-an-earlier-version). The old script names (`cluster_4x_start.sh` and so on) still work.

## 📚 Docs

| Your topology | Every topology | Background |
| :--- | :--- | :--- |
| [TP=4 Switched](docs/tp4.md) | [Operations](docs/running.md) | [Architecture](docs/architecture.md) |
| [TP=4 Switchless Ring](docs/switchless-ring.md) | [Tuning](docs/tuning.md) | [Design notes](docs/design-notes.md) |
| [TP=3 Switchless Ring](docs/tp3.md) · [TP=2](docs/tp2.md) · [TP=1](docs/tp1.md) | [Vision](docs/vision.md) · [GLP steering](docs/glp.md) | [Benchmarks](docs/benchmarks.md) · [Quality](docs/quality.md) · [Tools](tools/README.md) |

## 🙏 Credits and license

ds41-fast builds on the work of others: DeepSeek AI (model), NVIDIA (DGX Spark), Andy Shu (`dsgb10`), Patrick Moorhead (`pico-dgx-ds4`), MiaAI-Lab and contributors (recipes, `sparkDash`, two-Spark work), Carsen Klock (RAD), Christopher Owen (`dgx-spark-networking`, switchless ring, `spark-ds41f`, formal-verification audit, display memory and SSD offload ideas), Jason McCartney (`SparkModelBench`), Alex Ellis (`RigMark`), `@nickharris808` (`certhead`), Matt Suiche (GLP and Weightless), `@pedrib` (dual-model GLP request) and Kindling AI (RealMark). [Credits](CREDITS.md) has the full list with links.

The code uses the [MIT License](LICENSE). Model weights are a separate download under their upstream terms.
