# ds41-fast ⚡

**Run [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on one to four NVIDIA DGX Sparks: original weights, lossless, with or without a switch.**

There is no framework underneath. A custom C++/CUDA engine runs the model, the Sparks talk to each other over 200G RoCE, and a small Rust server speaks the OpenAI and Anthropic APIs. One or two Sparks keep the most used experts in RAM and read the others from the SSD.

Version **v0.20.4** · [Changelog](CHANGELOG.md) · [Quick start](#-quick-start) · [Docs](#-docs)

## 🧭 Pick your topology

| Topology | You need | SparkIndex 2.3\* | One stream, average | One stream, prose | Prefill, 128K |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **[TP=4 Switched](docs/tp4.md)** (default) | 4 Sparks, 200G RoCE switch | **95.3** | 103.1&nbsp;tok/s | 89.7&nbsp;tok/s | 18,143&nbsp;tok/s |
| **[TP=4 Switchless Ring](docs/switchless-ring.md)** | 4 Sparks, 4 cables, own build | **95.5** | 111.5&nbsp;tok/s | 96.6&nbsp;tok/s | 18,441&nbsp;tok/s |
| **[TP=3 Switchless Ring](docs/tp3.md)** | 3 Sparks, 3 cables | **85.2** | [open](#open-three-sparks) | [open](#open-three-sparks) | [open](#open-three-sparks) |
| **[TP=2](docs/tp2.md)** | 2 Sparks, 1 cable | **74.6** | 56.8&nbsp;tok/s | 50.2&nbsp;tok/s | 9,896&nbsp;tok/s |
| **[TP=1](docs/tp1.md)** | 1 Spark | **62.3** | 22.2&nbsp;tok/s | 21.9&nbsp;tok/s | [open](#open-one-spark-prompt-reading) |

TP is the number of Sparks that share the model. A pack of the weights only works for the number of Sparks it was made for.

The speeds of TP=4 Switched are those of v0.15.0 (one stream: v0.14.0), all others are [new](#-performance).

\*Score of [SparkModelBench](https://github.com/enntity/sparkmodelbench). It moves when faster entries join the board. [Versions and dates](docs/benchmarks.md#sparkindex)

## ✨ What you get

- **Lossless:** original weights, and the same output alone or under load ([what that covers](docs/quality.md))
- **Fast:** 111.5&nbsp;tok/s for one chat and 230.0&nbsp;tok/s for eight chats together on four Sparks
- **Long context:** up to 1M tokens per request and 128K tokens per answer
- **Prefix caching:** a short new turn on a 64K chat gets its first token after 0.6 instead of 4.2&nbsp;s (four Sparks)
- **Vision:** PNG, JPEG and WebP, up to 1,024 images in a conversation, nothing extra to download
- **Three APIs:** OpenAI Chat Completions and [Responses](docs/running.md#responses-api), Anthropic Messages (works with Claude Code), with streaming and tool calls

All of this is on by default. You can also [turn vision off](docs/vision.md#enable-or-disable-vision), [steer the model with a GLP vector](docs/glp.md) or [change any setting](docs/tuning.md).

## 📊 Performance

**v0.20.4 → [this version](#open-version-number)**, in tok/s, more is better. Default settings, vision on, CUDA 13.5.79 build, GPU clock capped at 2,200&nbsp;MHz. Three and four Sparks run in a cable ring. Some numbers come from an earlier build of this version ([which](docs/benchmarks.md#against-v0204)).

[`speedbench`](https://github.com/knapcio/speedbench): one chat, and reading a new text

| | Four Sparks | Three Sparks | Two Sparks | One Spark |
| :--- | ---: | ---: | ---: | ---: |
| **Average** | 111.3 → **111.5** | [open](#open-three-sparks) | 56.7 → **56.8** | 21.7 → **22.2** |
| Prose | 96.4 → **96.6** | [open](#open-three-sparks) | 50.1 → **50.2** | 21.6 → **21.9** |
| Code | 123.3 → **123.8** | [open](#open-three-sparks) | 61.1 → **61.2** | 22.5 → **23.1** |
| Structured | 125.9 → **126.1** | [open](#open-three-sparks) | 63.0 → **63.1** | 23.9 → **24.4** |
| Reading 32K tokens | 15,614 → **15,554** | [open](#open-three-sparks) | 6,895 → **7,169** | [open](#open-one-spark-prompt-reading) |
| Reading 128K tokens | 16,132 → **16,256** | [open](#open-three-sparks) | 7,533 → **7,861** | [open](#open-one-spark-prompt-reading) |

Measured the way [`sparkDash`](https://github.com/MiaAI-Lab/sparkDash) does it: several chats that write essays, all together, and reading a new text

| | Four Sparks | Three Sparks | Two Sparks | One Spark |
| :--- | ---: | ---: | ---: | ---: |
| 4 chats | 173.7 → **174.0** | [open](#open-three-sparks) | 90.8 → **90.8** | 29.4 → **30.0** |
| 8 chats | 229.7 → **230.0** | [open](#open-three-sparks) | 120.0 → **120.2** | 32.4 → **33.1** |
| Reading 32K tokens | 17,116 → **17,149** | [open](#open-three-sparks) | 8,621 → **9,238** | [open](#open-one-spark-prompt-reading) |
| Reading 128K tokens | 18,485 → **18,441** | [open](#open-three-sparks) | 9,184 → **9,896** | [open](#open-one-spark-prompt-reading) |

Reading is the length of the text divided by the time to the first token. The texts of the two programs differ, so compare only within a table. In reading, differences of up to 1% say nothing. [More results and how they were measured](docs/benchmarks.md#against-v0204).

More: [benchmarks and methods](docs/benchmarks.md), and all results of each topology on its page.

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
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Say hello."}],"reasoning_effort":"none","max_tokens":64}'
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

ds41-fast builds on the work of many others, among them DeepSeek AI, NVIDIA, Andy Shu, Patrick Moorhead, MiaAI-Lab, Christopher Owen, Jason McCartney and Matt Suiche. [Credits](CREDITS.md) names everyone, with links.

The code uses the [MIT License](LICENSE). Model weights are a separate download under their upstream terms.
