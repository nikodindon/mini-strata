# Mini-Strata · Qwen4 35B on GTX 1650 SUPER 4 GB

[Français](README.fr.md) · [Roadmap V7–V10](https://github.com/nikodindon/mini-strata/blob/main/docs/ROADMAP.md) · [Engineering log](docs/MINI_STRATA_QWEN4_SM75.md)

**Qwen4-35B-A3B IQ2_M on a GTX 1650 SUPER 4 GB** is the sole active target. The reference system runs Linux with SM75, a Ryzen 5 1600 AF and 32 GiB of RAM.

**Goal — 1,048,576 tokens.** We will test retrieval, code tasks and continued generation at 128K, 256K and 512K before attempting 1M. The CUDA probe supports both 128 fixed positions and short greedy generation with token selection. Long-context QSA, hybrid Turbo3 KV and a Qwen4 server are future work.

## Current experiment · V7.18

[Keep the GDN column in registers](docs/QWEN4_GDNREG.md) with `gdnreg` and GPU top-1.

[Select the next token on GPU](docs/QWEN4_TOP1.md) with `top1`, a fixed cache and paired misses.

[Compare groups of two and three expert misses](docs/QWEN4_WAVE3.md) at a fixed cache size with `wave3`.

[Compare two expert cache budgets during greedy generation](docs/QWEN4_CACHE_SWEEP.md) with `sweep`. Both variants use [one PCIe copy per expert miss](docs/QWEN4_SINGLECOPY.md).

[Historical Ornith instructions](https://github.com/nikodindon/mini-strata/blob/733c9f778ec3fdac282e1b6aeb5d2e08b273ee4b/README.md) describe the previous model and server.

## Credits and license

Mini-Strata is based on [Niko1221/Strata](https://github.com/Niko1221/Strata). The original engine, Python server, terminal monitor and third-party components keep their existing notices and licenses. See [LICENSE](LICENSE), [upstream README](README.upstream.md) and [upstream credits](docs/HOW_IT_WORKS.md#credits). Model weights have their own licensing terms. The upstream project and its release builds are separate from this experimental fork.
