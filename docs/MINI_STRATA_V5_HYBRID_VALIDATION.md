# Mini-Strata V5 — Hybrid KV Validation

## Reference hardware

- NVIDIA GeForce GTX 1650 Super, 4 GiB VRAM
- AMD Ryzen 5 1600 AF
- 32 GiB system RAM
- CUDA SM75 with DP4A
- Ornith-1.5-35B-IQ3_XXS GGUF

## Architecture

- Turbo3 KV cache
- Progressive RAM/VRAM paging
- 256-token pages
- 128 GPU-resident pages (32,768 tokens)
- 140 MiB resident GPU KV payload
- Pinned layer-major host slabs
- Asynchronous double-buffered KV streaming
- Unified Expert Arena
- Decode-time reclaim of 9 expert slots per layer
- FP32 windowed attention accumulation

## Maximum context

262,144 tokens configured and tested with synthetic benchmarks.

At maximum context:

- GPU KV: 140 MiB
- Host KV: 980 MiB
- Total KV: 1,120 MiB

## Retrieval benchmark

| Prompt tokens | Prefill tok/s | Decode tok/s | Recall |
|---:|---:|---:|---:|
| 8141 | 119.4 | 25.1 | 3/3 |
| 65476 | 69.4 | 14.4 | 3/3 |
| 130948 | 46.3 | 8.3 | 3/3 |
| 262016 | 28.0 | 7.3 | 3/3 |

Total recall: 12/12.
All four decoded answers matched exactly.

## Multi-hop and numerical parity

At 65,409 prompt tokens:

- Three-hop retrieval succeeded in hybrid mode.
- GPU-only and hybrid KV configurations produced
  identical logits over the first 32 generation steps.
- 7,946,240 logits compared.
- First-step maximum absolute difference: 0.
- The model retrieved the correct seal but used a
  longer answer than the requested format.

## Optimization findings

- Decode streaming window: 16 pages.
- Prefill streaming window: 32 pages.
- Direct zero-copy attention was slower.
- Contiguous DMA copies provided only minor gains.
- 17 permanent expert slots remained the preferred
  reference configuration on the tested hardware.

## Adaptive allocation

The optional adaptive mode selects expert slots
according to available VRAM during initialization.

- Configurable VRAM safety margin.
- Memory measurement after pinned host allocation.
- Early reservation of GPU staging buffers.
- Final slot count adjustment after staging.

Validated cases:

- Requested 20 slots, selected 16: benchmark PASS.
- Requested 17 slots, selected 14:
  65,476-token recall PASS.
- Automatic 64K prefill: 67.1 tok/s.
- Automatic 64K decode: 14.2 tok/s.

## Limitations

Validation is hardware- and workload-specific.

Synthetic recall does not establish general model quality.
Bit-exact KV parity was measured with identical expert
configurations on a specific test.

Adaptive allocation cannot prevent every possible OOM
caused by concurrent GPU workloads after initialization.

## Next milestones

- SM61 / Pascal validation
- Server-mode validation
- Reproducible hardware profiles
- Mini-Strata V6 stabilization
