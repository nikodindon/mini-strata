# Mini-Strata

> **Qwen4 development branch:** [Qwen4 35B-A3B / SM75 bring-up roadmap](docs/MINI_STRATA_QWEN4_SM75.md). This branch targets eager RAM/VRAM-resident IQ2_M inference on the GTX 1650 SUPER. Qwen4 is not yet runnable or qualified; the following README describes the inherited Ornith RC profile.

**Local 35B inference on a 4 GB GTX 1650 Super.**

V6.0 release candidate · SM75 / DP4A · Linux · RAM/VRAM hybrid Turbo3 KV

[English](README.md) · [Français](README.fr.md) · [Validation V5](docs/MINI_STRATA_V5_HYBRID_VALIDATION.md) · [OpenCode comparison](docs/MINI_STRATA_OPENCODE.md)

Mini-Strata is an experimental fork of [Strata](https://github.com/Niko1221/Strata), focused on making large mixture-of-experts models practical on inexpensive GPUs. V6 packages the V5 engine experiments into a local build, a reproducible hardware profile, and a single-model OpenAI-compatible server with the existing Strata terminal dashboard.

> **Status:** the Q36 engine and hybrid KV were validated on the reference GPU, including a 262,144-token context. The new installation, HTTP integration and OpenCode workflow are release-candidate features awaiting end-to-end testing on that machine. No claim of production readiness or tested Qwen4 support is made.

## First supported profile

| | Reference configuration |
|---|---|
| GPU | GeForce GTX 1650 Super, 4 GiB, compute capability 7.5 |
| CPU / RAM | Ryzen 5 1600 AF / 32 GiB |
| Model | `Ornith-1.5-35B-IQ3_XXS.gguf` (Q36 engine) |
| Context | 65,536 default; 262,144 tested maximum in native mode |
| KV | Turbo3, progressive RAM/VRAM paging, async transfers |
| Experts | Up to 17 permanent slots per layer + 9 reclaimed for decode; adaptive startup with 96 MiB safety margin |
| API / UI | Single session; OpenAI-compatible HTTP and Strata terminal monitor |

**Bring your own exact GGUF.** The model weights are not included in this repository; no conversion, automatic model download or redistribution is performed. Other quants, architectures and GPU configurations are not qualified by this profile.

### Measured native inference

From the [V5 validation report](docs/MINI_STRATA_V5_HYBRID_VALIDATION.md), on the reference hardware and model:

| Prompt tokens | Prefill tok/s | Decode tok/s | Retrieval |
|---:|---:|---:|---:|
| 8,141 | 119.4 | 25.1 | 3/3 |
| 65,476 | 69.4 | 14.4 | 3/3 |
| 130,948 | 46.3 | 8.3 | 3/3 |
| 262,016 | 28.0 | 7.3 | 3/3 |

At 256 Ki tokens, KV payload is 140 MiB on the GPU and up to 980 MiB in host RAM. This does not include expert weights, scratch or staging. The adaptive 64K test reached 67.1 / 14.2 tok/s with 14+9 slots and exact retrieval. A separate 64K three-hop recall passed, with bit-identical logits across the first 32 steps in the compared KV configurations. Those are specific tests, not general model-quality or HTTP-performance guarantees.

## Installation

Linux x86-64, Python 3.10+, CMake 3.24+, Ninja, C++ toolchain, NVIDIA driver and CUDA toolkit with SM75 support. The reference system has 32 GiB RAM. Free VRAM from other applications before starting; pinned host memory and model loading require substantial RAM.

On Debian/Ubuntu/Mint, if needed (install the CUDA toolkit and driver separately):

```bash
sudo apt install git build-essential cmake ninja-build python3 python3-venv
nvcc --version
nvidia-smi
```

Clone the development/qualification branch:

```bash
git clone -b experimental/hybrid-kv https://github.com/nikodindon/mini-strata.git
cd mini-strata
./mini-strata doctor
./mini-strata install -j 6
```

Already cloned? Run `git switch experimental/hybrid-kv` and `git pull --ff-only` first, with a clean working tree.

The installer builds **only** `strata-q36` into `build-sm75-dp4a` with CUDA architecture 75, DP4A and native CPU experts/MMQ, and installs the pinned Python dependencies into `.mini-strata/venv`. It does not install system packages or use upstream binary installers. A clean CUDA build may take a while.

## Run

```bash
export MINI_STRATA_MODEL=/absolute/path/Ornith-1.5-35B-IQ3_XXS.gguf
./mini-strata launch
```

`launch` loads the model once, waits for the server to be ready and opens the full-screen terminal monitor. Model loading on the reference PC previously took several minutes; log paths are printed at launch. The monitor is the upstream open-source Strata TUI, reused with the local Mini-Strata engine (not a mock). It displays available hardware, request and generation telemetry; Q36-specific expert/KV counters may be absent until instrumented. Quitting the monitor launched this way stops its owned server.

![Strata terminal monitor — upstream reference, not a Mini-Strata runtime capture](docs/media/terminal-monitor.png)

*Upstream monitor preview. Actual metrics will reflect the local run; this is not a screenshot of V6 on the GTX 1650 Super.*

For an independent, long-lived foreground server and a detachable monitor:

```bash
# terminal 1
./mini-strata serve
# terminal 2 (after startup)
./mini-strata monitor
```

Open the API at `http://127.0.0.1:8080/v1` or the server's web page at `http://127.0.0.1:8080/`. The server binds to loopback by default. LAN binding requires a nonempty `STRATA_API_KEY`; do not expose the HTTP server directly to the Internet.

```bash
./mini-strata serve --context 131072
./mini-strata serve --context 262144
./mini-strata serve --expert-slots 13 --margin 128
./mini-strata bench --context 65536 --pp 512 --tg 128
```

Context and model paths are explicit. The profile defaults to one request at a time, chunk 512, eight hybrid rows, 128 resident KV pages (or fewer when the context is smaller), MTP and CUDA graphs disabled. `--fixed-slots` disables the adaptive reduction, for controlled reproduction only. Start with the adaptive defaults. A second GPU-heavy program can still cause an OOM after allocation; increase margin or lower the requested slots if needed. Stop any running server before benchmarking.

## OpenCode

Once the server is ready:

```bash
curl -fsS http://127.0.0.1:8080/v1/models
./mini-strata smoke
export MINI_STRATA_API_KEY=local
./mini-strata opencode --context 65536
```

The last command prints a provider config; merge it into your OpenCode configuration, or save it in the test project's `opencode.json`. It never modifies your settings. Use `--legacy` for installations that expect the older `provider` / `npm` schema. If API authentication is enabled, use the same key in the client environment. Match the context to the running server.

```bash
opencode -m mini-strata/ornith-1.5-35b-iq3_xxs
```

The [qualification and comparison guide](docs/MINI_STRATA_OPENCODE.md) defines repeatable tests for HTTP streaming, multi-turn state, tool calls, coding quality and speed against llama-server. OpenCode support is a qualification target, not yet a passed V6 test.

## Roadmap

- [x] SM75/DP4A native Q36 and hybrid expert arena.
- [x] Progressive RAM/VRAM Turbo3 KV; 256 Ki context native validation.
- [x] Adaptive expert slots; numerical parity and long-context recall tests.
- [x] V6 launcher, isolated install, terminal monitor integration and API qualification script.
- [ ] Run clean build, API smoke, monitor and restart tests on the GTX 1650 Super.
- [ ] OpenCode real coding A/B against llama-server, including tool calls and context reuse.
- [ ] Record measured serving telemetry, publish qualified V6.0 and promote the branch when approved.
- [ ] Investigate Qwen4 35B on SM75; separate model/kernel/quality qualification.
- [ ] Revisit GTX 1050 / SM61 after the SM75 release.

## Credits and license

Mini-Strata is based on [Niko1221/Strata](https://github.com/Niko1221/Strata). The original engine, Python server, terminal monitor and third-party components keep their existing notices and licenses. See [LICENSE](LICENSE), [upstream README](README.upstream.md) and [upstream credits](docs/HOW_IT_WORKS.md#credits). Model weights have their own licensing terms. The upstream project and its release builds are separate from this experimental fork.
