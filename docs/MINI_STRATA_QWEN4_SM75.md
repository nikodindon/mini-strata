# Qwen4 35B-A3B on SM75 — development track

**Status: bring-up; 32-token fixed-ID and 128-token real-text CPU reference diagnostics are bit-exact for logits and residuals. Native CUDA inference and serving are not qualified.** This branch starts from Ornith V6 RC (295cb41dc12659780cad93565e504d1988d3d893). The existing `experimental/hybrid-kv` branch is preserved. No Q36 guard is bypassed and no assumption is made that a Qwen4 name implies the existing `qwen4exp` (Flash-Next) layout.

## Target
- GTX 1650 SUPER, 4 GiB VRAM, SM75, Ryzen 1600 AF, 32 GiB system memory, Linux.
- User-supplied `Qwen4-35B-A3B-IQ2_M.gguf` (~24 GiB as reported by ls -lh); no weights redistributed.
- Cold start from HDD, then eager RAM/VRAM-resident inference (no demand reads of model weights from disk during inference). No SSD prerequisite. Never enable swap as a performance strategy.
- First objective is correctness at short context, then throughput, then 64K / 128K / 256K if memory and correctness allow.

## Gate 0 — exact model inventory
Run the included header-only auditor on the real GGUF:
```bash
MODEL=/mnt/data/sda1/models/Qwen4-35B-A3B-IQ2_M.gguf
python3 tools/qwen4_gguf_audit.py "$MODEL" > qwen4-iq2m-audit.json
free -h
nvidia-smi
```
The audit uses the repository's existing GGUF reader, reports scalar metadata, tokenizer identifiers and array counts, tensor groups, per-type encoded bytes, and structural issues. It reads no weight payload, so it is not a full integrity check or proof of engine support. The file-level label IQ2_M is not necessarily a single GGML tensor type. An unknown block type is reported rather than silently accepted. Inspect both architecture and layout before choosing the existing engine or making a native port. A synthetic valid IQ2_S fixture, a truncated payload fixture and an unknown-type fixture passed local auditor checks; the real model remains untested.

### Reference PC: real IQ2_M header result (2026-12-17)

The user ran the auditor against `Qwen4-35B-A3B-IQ2_M.gguf` on SM75: 912 tensors, no structural issues, file 25,523,409,184 bytes (23.771 GiB); known tensor payload 25,512,402,432 bytes. Not a weight integrity or inference check.

| Role | Bytes | GiB |
|---|---:|---:|
| PLE table (IQ4_NL, 160,003,584 rows × 72 bytes) | 11,520,258,048 | 10.729 |
| Routed experts (IQ2_S, IQ3_S, IQ4_XS, Q4_0, includes MTP) | 11,412,701,184 | 10.629 |
| Other tensors | 2,579,443,200 | 2.402 |

Host available RAM was 27.37 GiB and VRAM use at idle 194/4096 MiB; swap already held 1.6 GiB. Raw payload leaves ~3.61 GiB host headroom before allocations, assuming everything stays on host. Offloading can improve this only if host copies aren't also retained. Never disable swap while memory is under pressure or pin the full payload blindly.

Architecture string is `qwen4exp`, but 41 blocks (including one in-file MTP), fused `attn_qkv_gate.weight`, `ssm_beta_alpha.weight`, `hc_*_down_inject.weight`, tokenizer pre-type `qwen4`, and the 128-dimensional PLE row geometry all require review. The existing `q4_lite` geometry describes the 40-layer trunk dimensions (2048 hidden, 16 query heads, 32 GDN value heads, FF 512, HC rank 256). It does not by itself establish the actual tensor layout or MTP handling. Current Flash-Next defaults use a 48-layer trunk; don't suppress the geometry guard. Existing `PleReader` assumes disk I/O, and the engine already has a resident PLE policy (`--ple-io ram`); investigate its actual row size and resident ownership, rather than invent a second disk cache. The existing tokenizer has no qwen4 pre-type in its dispatch; derive the rule from the matching llama.cpp implementation and validate token IDs before enabling it.

The extended auditor now records small model metadata arrays and layer shape signatures; run again to inspect the recurrent/attention sequence and PLE offsets. Also run `tools/qwen4_intake.py` for the upstream compatibility inventory, but its layout/quant tables describe the inherited engine and may report expected blockers.

### Exact structural contract (2026-12-17)

`tools/qwen4_35b_contract.py` validates the v2 audit JSON, including all 912 tensors, four distinct layer signatures (29 regular recurrent, one recurrent with PLE, ten indexed attention, one MTP), the fused projection shapes and the 16 PLE vocabulary offsets. PLE has 160,003,086 logical rows and 160,003,584 physical rows (498 padding rows). This distinction matters for bounds checks and lookup addressing. The real audit JSON passes, as do seven negative mutations and the synthetic regression tests. This is a fixed structural contract for the audited model, not proof of forward semantics or a working native loader.

```sh
python3 tools/qwen4_35b_contract.py benchmarks/qwen4/iq2m-audit-v2.json
python3 tests/test_qwen4_35b_contract.py
```

The upstream intake selects the Qwen3.6 layout for comparison and reports 363 unrecognized / 204 missing tensors; these are incompatible layouts, not missing bytes in the file. The actual engine port needs fused GDN projection ordering, HC injection/update semantics, indexed attention and PLE hashing from a matching llama.cpp reference implementation. The intake additionally reports ten mixed gate/up quantization pairs and unsupported native dense BF16/F32 paths; resolve these explicitly rather than reinterpreting their bytes. Disable MTP initially while preserving the trunk HC output path.

### Reference semantics (2026-12-19)

Reference: user's clean llama.cpp checkout `b12974` (commit `72a780e`), particularly `src/models/qwen4exp.cpp` and `src/llama-vocab.cpp`. Source checked at that tag. Key facts:

- `qwen4` uses the QWEN35 regex but bypasses ranked merging for an exact byte-mapped vocabulary hit on an entire pre-token piece. Otherwise the ordinary BPE path applies. The Python tokenizer now dispatches this separately from Qwen3.5. Run the vocabulary-only oracle below; a round trip alone does not establish parity.
- Fused GDN QKVZ output: Q 2048, K 2048, V 4096, Z 4096. Only QKV traverses the causal convolution, then SiLU; Q/K L2 norm precedes recurrent attention, Z gates the normalized recurrent output. Fused beta/alpha rows are 32 + 32, in that order. Beta uses sigmoid; alpha uses softplus after adding dt bias, then multiplication by stored A.
- HC: four 2048-dimensional streams, each RMS-normalized with stored gamma (already folded). The fused low-rank and injection projections are 256 + 4; both receive a factor 1/4. The low-rank path is SiLU then up-projection; the mixed input is the mean of normalized streams gated by sigmoid. Residual update adds the block output to each stream weighted by twice sigmoid(injection). The final HC mixer replaces a conventional output norm.
- PLE: 8 bigram and 8 trigram heads. Current token and up to two predecessors are hashed with wrapping uint64 products and XOR; per-head modulo plus offset yields a row index. A missing predecessor or PLE EOS cuts older history, not the current token's context. PLE EOS is metadata-defined (248044 in the audited file), not inferred from chat termination. `include/strata/qwen4/ple_hash.hpp` implements text-only row addressing without cache ownership. CPU tests compare six vectors independently calculated in Python and test bounds and invalid metadata. Actual embedding lookup, state lifecycle, CUDA and model-level parity remain unvalidated.

```sh
python3 tools/qwen4_tokenizer_oracle.py --model "$MODEL" \\
  --llama-tokenize /mnt/data/sda1/llama.cpp2/build/bin/llama-tokenize \\
  --out benchmarks/qwen4/tokenizer-parity.json
g++ -std=c++17 -O2 -Wall -Wextra -Iinclude tests/test_qwen4_ple_hash.cpp -o /tmp/qwen4-ple-test
/tmp/qwen4-ple-test
```

## Gate 1 — eager memory ownership
- Compute a ledger from actual quantized tensor bytes: dense GPU weights, host experts, GPU expert cache, CPU/GPU scratch, stage buffers and context state. Track available RAM as well as VRAM, with explicit reserves. Do not copy a 24 GiB resident file into a second 24 GiB allocation.
- One canonical host copy of CPU-resident quantized weights, loaded sequentially. Use bounded I/O buffers; release temporary copies. Pin only bounded staging buffers first, not all host weights unless measured feasible. Fail before allocation if budget is insufficient; report precise quantities.
- The target is analogous to disabling lazy loading, not necessarily disabling mmap: if using mmap, demonstrate residency and absence of weight page-ins during measured requests. If using eager read, avoid keeping an additional full file copy in process memory. Measure RSS/PSS, swap, major faults and disk reads before/after warmup. No cache-drop commands or privileged tuning required.
- Start at 2K–4K context, native weights intact, no MTP, no experimental reuse or Turbo3 until baseline is correct.

### Resident-weight probe, first allocation gate

The reference desktop reported `TOKENIZER PARITY: 22/22` for eleven samples with special parsing enabled and disabled; the synthetic tokenizer and native PLE hash tests passed too. This validates the tested token IDs, not every possible prompt.

`tools/qwen4_resident_probe.cpp` uses the native GGUF reader to calculate aligned allocations for the audited single-file 35B layout. Run the existing full structural audit/contract before using it. It excludes block 40 (30 tensors), places the PLE table and 120 routed expert matrices in two anonymous RAM arenas, and all 761 other trunk/global tensors in one CUDA arena. No conversion or duplicate permanent full-weight copy. Sequential file-offset reads go straight to host allocations or through a bounded 8 MiB staging buffer into VRAM. Stock Linux page-cache activity during load is possible. The GGUF mapping is closed before allocation and the input file is closed before resident verification. Do not edit the file during the test.

The load defaults to device 0, requires at least 2048 MiB estimated available host headroom and 768 MiB driver-reported GPU headroom before starting, and aborts at periodic checkpoints if the host reserve is breached. These are conservative probe defaults, not a guarantee against concurrent allocations, cgroup limits or swap. Host memory is not pinned. It reports RSS, swap, major faults, read_bytes, GPU free memory and current mincore residency. It compares first/last up to 16 bytes of every loaded tensor, not a full checksum. Arenas are freed on exit; this is a standalone loading experiment, not yet integrated with forward inference or expert cache.

```sh
g++ -std=c++17 -O2 -Wall -Wextra -Iinclude tools/qwen4_resident_probe.cpp -o /tmp/q4-plan
/tmp/q4-plan --self-test
/tmp/q4-plan "$MODEL" --plan
nvcc -std=c++17 -O2 -arch=sm_75 -DSTRATA_Q4_RESIDENT_CUDA -Iinclude -x cu tools/qwen4_resident_probe.cpp -o /tmp/q4-load
/tmp/q4-load "$MODEL" --load
```

Local checks: CPU compile with warnings as errors, anonymous-buffer/bounded-read/EOF self-test, sparse synthetic 912-tensor directory and truncated-file rejection. The CUDA compilation/execution and real resident footprint still need the SM75 desktop; local CUDA branch was syntax-checked only with mock API declarations.

### Real SM75 resident result (2026-12-19)

The reference desktop successfully built and ran the CUDA probe with the real IQ2_M GGUF and MTP skipped. It loaded 25,025,610,240 bytes in 339.851 s.

| Metric | Measurement |
|---|---:|
| PLE RAM payload | 10,986.6 MiB |
| Routed expert RAM payload | 10,452 MiB |
| Dense VRAM payload | 2,427.71 MiB |
| CUDA free before / after | 3,500 / 1,072 MiB |
| Process RSS after load | 22,130,276 KiB |
| Host available after verification | 7,928,912 KiB |
| PLE resident pages | 2,812,563 / 2,812,563 |
| Expert resident pages | 2,675,712 / 2,675,712 |
| Process swap after verification | 4,392 KiB |

Sample weight check passed. The two host arenas were fully resident at the instant of the mincore measurement. Swap was not zero, and this is not a cold disk benchmark: the load reported only 61,440 bytes of physical reads charged to the process despite ~25 GB of logical reads. Page-cache hits and system activity must be distinguished from cold HDD throughput. Full-weight integrity, sustained no-page-in inference, and budget for runtime buffers are still unqualified.

## Gate 2 — numerical reference

### Raw embedding gather

`include/strata/qwen4/embedding.hpp` implements CPU IQ4_NL and Q8_0 row decoding and the 16-head PLE gather (128 values per head, contiguous 2048 output floats). It accepts a row reader so the same function can later read the resident arena. It does not apply PLE scaling, HC expansion, learned projection or recurrent state yet. Synthetic tests cover nibble order, Q8 signed bytes, FP16 subnormal/negative scales, gathering order and out-of-bounds rejection.

`tools/qwen4_embedding_probe.cpp` uses the real GGUF metadata and selected mapped rows, comparing raw values to the exact reference GGML dequantizers. This is a lightweight targeted test, not a second full resident load. It requires the matching llama.cpp GGML library (b12974) only as an oracle. Nine token/history cases cover BOS-like missing history, EOS boundaries and high token IDs; 18,432 scalar comparisons per tensor role, requiring finite values and zero maximum absolute difference. Native self-test and C++ compile against the reference header pass locally; real-model numerical parity remains to be run on the reference PC.

```sh
g++ -std=c++17 -O2 -Wall -Wextra -Iinclude tests/test_qwen4_embedding.cpp -o /tmp/q4-embed-test
/tmp/q4-embed-test
LLAMA=/mnt/data/sda1/llama.cpp2
LIBDIR=$(dirname "$(find "$LLAMA/build" -name libggml-base.so -print -quit)")
g++ -std=c++17 -O2 -Wall -Wextra -Iinclude -I"$LLAMA/ggml/include" \\
  tools/qwen4_embedding_probe.cpp -L"$LIBDIR" -Wl,-rpath,"$LIBDIR" -lggml-base -o /tmp/q4-embed
/tmp/q4-embed "$MODEL"
```

- Use llama.cpp with the identical GGUF, tokenizer, template and deterministic forced tokens / sampling. Save token IDs and full logits where supported; record build revision, quant and parameters.
- Test each actual quant type against the reference dequantization and CPU dot product, then SM75 DP4A kernels. Compare layout, attention / recurrent state (if relevant), router top-k and logits; compare prefill vs decode and chunk partitions.
- Validate a cold run and repeated reset/continuation. Do not declare parity from text resemblance alone.

### Real embedding parity (2026-12-19)

The reference desktop compiled both native test and GGML oracle against its matching llama.cpp checkout. All nine token/history cases passed: PLE IQ4_NL 18,432 scalar values, token Q8_0 18,432 scalar values, both max absolute difference zero. This confirms raw row decoding and the sample gathers, not PLE projections, scaling, recurrent state or full inference.

### Hyper-connections: CPU baseline

`include/strata/qwen4/hyper_connection.hpp` implements the four-stream initialization, per-stream RMS normalization with already-folded gamma, fused low-rank/injection projection scaled by 1/4, SiLU, up-projection, sigmoid-gated mean, and residual scatter weighted by 2*sigmoid(inject). The final mixer omits injection. Supports native Q8_0 trunk matrix rows and BF16 final mixer rows. This is a scalar correctness baseline with floating-point activations; no GPU or quantized-activation matvec yet.

`tools/qwen4_hc_probe.cpp` uses real weights and compares six sampled mixers (layer 0 attention and FFN, layers 1 and 3 attention, layer 39 FFN, output head) against an independent GGML F32 graph with reference-dequantized weights. Inputs are a real token embedding replicated into four streams and a deterministic variant with distinct streams, not actual later-layer activations. It reports per-stage max absolute error, RMSE and number outside the tolerance abs(native-ref) <= 0.0002 + 0.0002*abs(ref). Intermediate normalization, projection, SiLU, gates, mixture, injection and residual combination are checked. This does not qualify the optimized llama.cpp quantized activation path or end-to-end logits.

Local synthetic tests passed (including nonzero gate and injection cases); ASan/UBSan passed with leak detection disabled due to sandbox restrictions. The oracle compiled against the matching GGML headers; actual linked graph execution awaits the reference desktop.

```sh
g++ -std=c++17 -O2 -Wall -Wextra -Iinclude tests/test_qwen4_hc.cpp -o /tmp/q4-hc-test
/tmp/q4-hc-test
LLAMA=/mnt/data/sda1/llama.cpp2
LIBDIR=$(dirname "$(find "$LLAMA/build" -name libggml-base.so -print -quit)")
g++ -std=c++17 -O2 -Wall -Wextra -Iinclude -I"$LLAMA/ggml/include" \\
  tools/qwen4_hc_probe.cpp -L"$LIBDIR" -Wl,-rpath,"$LIBDIR" -lggml-cpu -lggml-base -o /tmp/q4-hc
/tmp/q4-hc "$MODEL"
```

### Real HC parity (2026-12-20)

Reference desktop: all six mixers pass, with 154,664 scalar comparisons (including repeated injection views); no values outside tolerance. Largest absolute error 7.62939e-06; RMS normalization exact for the sampled inputs; largest mixed output error 9.53674e-07. This qualifies the sampled HC floating-point math only.

### Gated DeltaNet: CPU recurrent core

`include/strata/qwen4/gated_delta.hpp` implements a one-sequence, one-layer FP32 stateful baseline for audited Qwen4 35B: Q/K 16 heads, V 32 heads, width 128, causal convolution width 4 over 8192 QKV channels. The 4096 Z values bypass convolution. Q/K L2 norm uses sqrt(sum of squares + eps). Each V head uses Q/K head h modulo 16. The matrix is stored [head][value][key], decayed by exp(A * softplus(alpha + dt)), updated by beta-sigmoid-weighted prediction error, then read with Q and scaled by 1/sqrt(128). Output uses per-head RMSNorm, stored gamma and **sigmoid(Z)**, not Qwen3.5's SiLU output gate. Each layer has 2 MiB matrix plus 96 KiB convolution history (62.8125 MiB for 30 layers, per sequence, excluding scratch). State reset clears both. No CUDA, MTP or replay snapshots.

Synthetic tests cover analytical sparse recurrence, shared Q/K heads, decay, Z=0, causal history and reset. ASan/UBSan passed with leak detection disabled. The real-weight oracle compiles against b12974 headers.

`tools/qwen4_gdn_probe.cpp` uses real convolution, A, dt, norm weights for layers 0, 1, 10. GGML computes QKVZ and beta/alpha projections for identical deterministic inputs, shared by both paths; **native projection math is not tested yet**. Seven tokens are processed in chunks 3+4 with both independent states carried forward. The oracle computes convolution, SiLU, L2, beta, gate, fused GDN, and sigmoid-gated normalization, comparing intermediate outputs and every recurrent-state value and history at each boundary with abs+relative tolerance 2e-4. Native reset/replay must be exact. Execution on the desktop is pending.

```sh
g++ -std=c++17 -O2 -Wall -Wextra -Iinclude tests/test_qwen4_gdn.cpp -o /tmp/q4-gdn-test
/tmp/q4-gdn-test
LLAMA=/mnt/data/sda1/llama.cpp2
LIBDIR=$(dirname "$(find "$LLAMA/build" -name libggml-base.so -print -quit)")
g++ -std=c++17 -O2 -Wall -Wextra -Iinclude -I"$LLAMA/ggml/include" \\
  tools/qwen4_gdn_probe.cpp -L"$LIBDIR" -Wl,-rpath,"$LIBDIR" -lggml-cpu -lggml-base -o /tmp/q4-gdn
/tmp/q4-gdn "$MODEL"
```

### Full-forward CPU diagnostic milestone (2026-12-21)

On the GTX 1650 SUPER desktop, the CPU diagnostic at commit `a4d0975fb` used eagerly resident IQ2_M trunk weights (25,025,610,240 bytes), MTP skipped, one token per step, GGML CPU dot and diagnostic HC/GDN/PLE/MoE/QSA graphs. For forced input IDs 42, 17, 1024, the reference llama.cpp CPU forward and this independently assembled forward produced 744,960 identical F32 logits (raw file comparison PASS), top-1 agreement 3/3, top-10 overlap 10/10 at each position, zero RMSE, zero KL. All 120 layer-position residual comparisons had zero NRMSE.

The QSA replay matrix tested layers 3, 7 and 11 at three positions: alignments 16, 32, 64, 128 and 256 yielded exact sampled pre-gate, gated and projected activations with both softmax variants; no padding did not. The full-forward diagnostic now uses masked padding to 256 slots and fused softmax, matching the reference's cache geometry convention. Padding is not extra logical history.

This is a short-context diagnostic baseline, not a native CUDA or scalar-path certification. It does not validate sparse QSA selection, long context, multi-token prefill, reset/reuse, or free-running generation. Run the new strict 32-token gate (known prefix plus varied/repeated IDs and the audited PLE EOS ID) before optimizing:

```sh
bash tools/qwen4_qualify_cpu.sh "$MODEL" /mnt/data/sda1/llama.cpp2
```

The two processes load weights sequentially to avoid simultaneously holding two models in RAM. The gate checks finite full logits, exact byte equality, and all 1,280 residual records (8192 floats per layer-position). It saves the token list, revisions, logs and binary traces in a fresh benchmark directory. Expect two full model loads and substantial local trace files. The initial 32-token run failed at position 6, layer 1 (27/32 top-1, 266/1280 exact residuals). First divergence was PLE convolution, while gathered embedding, gate and gated value were exact. A teacher-forced replay of eight accumulation variants found FP32-rounded products accumulated in FP64, then cast to FP32 before GGML SiLU, exactly matched all 262,144 convolution outputs. The diagnostic PLE state path was corrected at `f3b598a`; no other state or attention operation changed. On the reference PC, reusing the original oracle trace and inputs, the fixed forward produced 7,946,240 bit-identical logits (32/32 positions, zero RMSE/KL), and 1,280/1,280 residual tensors bit-identical (10,485,760 floats).

The 128-token real-text prefix gate at `f2f6c28a` passed on the same GTX 1650 SUPER desktop: 31,784,960 logits bit-identical, 128/128 top-1, 10/10 top-10 at every position, and 5,120/5,120 residual tensors bit-identical (41,943,040 floats). The fixture uses a multilingual programming-related text prefix, not a chat template. This qualifies the CPU diagnostic only for the tested sequences; it is not a CUDA, arbitrary-context, multi-token prefill, or generation certification.

```sh
bash tools/qwen4_qualify_cpu.sh "$MODEL" /mnt/data/sda1/llama.cpp2 --text128
```

### Native SM75 CUDA GDN recurrent core (2026-12-21)

Reference desktop, GTX 1650 SUPER (SM75), IQ2_M model, 128 real-text trace positions, layers 0, 1 and 10; probe at commit `b568d802`. CPU prepares the projected inputs, GPU owns the recurrent matrix and gated output. Each row represents 524,288 values per comparison.

| Layer | Mean recurrent kernel ms/token | Gated vs llama NRMSE | Final matrix vs scalar NRMSE |
|---:|---:|---:|---:|
| 0 | 0.108375 | 1.52175e-07 | 7.79932e-07 |
| 1 | 0.102788 | 2.11013e-07 | 3.92069e-07 |
| 10 | 0.102494 | 2.30683e-07 | 9.36004e-07 |

All raw output, gated output (scalar and llama trace references), final matrix comparisons and GPU prefix reset/replay passed. Zero values outside tolerance; maximum gated-vs-llama absolute error 1.43051e-06. Mean kernel time across sampled layers is 0.104552 ms/token; this excludes host transfers, input preparation, projections and the rest of the model, and is not end-to-end throughput.

The optional `--full` mode added at `7d42109e` moves the causal convolution, its history, SiLU, Q/K L2 normalization and beta/alpha preparation to CUDA as well. It compares prepared Q/K, V, beta/gate and bypass Z, final convolution history (bit-exact), recurrence and reset/replay. It still consumes recorded reference projections and is not a full native layer or engine. On the reference desktop, the full state mode passed at all 128 positions for layers 0, 1, 10. All 24 numerical comparisons passed (11,034,624 scalar comparisons, zero outside tolerance), final convolution history bit-exact and GPU reset/replay passed on all three layers. Maximum gated-vs-llama error 1.43051e-06; maximum final matrix NRMSE 9.47062e-07.

| Layer | Mean full state kernels ms/token | Gated vs llama NRMSE |
|---:|---:|---:|
| 0 | 0.117671 | 1.51109e-07 |
| 1 | 0.115263 | 2.13241e-07 |
| 10 | 0.115586 | 2.31743e-07 |

Mean 0.116173 ms/token/layer, versus 0.104552 ms for the recurrent core alone. Both timings exclude transfers and matrix projections.

```sh
nvcc -O3 -std=c++17 -arch=sm_75 -Iinclude tools/qwen4_cuda_gdn_probe.cu -o /tmp/q4-cuda-gdn
/tmp/q4-cuda-gdn "$MODEL" benchmarks/qwen4/text128.I2miJt/llama.f32.trace --full
```

### Native SM75 dense DP4A projections (2026-12-21)

Reference GTX 1650 SUPER, IQ2_M model, 16 selected positions from the 128-token real-text trace; nine GDN matrices across layers 0, 1, 10. Probe commit `7b674405`. Native GPU dots operate on original quantized GGUF rows, with GGML CPU Q8 activation packing. All 27 comparisons passed (2,073,600 scalar comparisons); CPU dot vs llama trace bit-exact for all 691,200 projection outputs. GPU vs reference maximum absolute error 3.8147e-06, largest NRMSE 1.07075e-06, zero outside tolerance.

| Layer | QKVZ type | QKVZ ms | Beta/alpha F32 ms | Output type | Output ms |
|---:|---|---:|---:|---|---:|
| 0 | Q6_K | 0.293128 | 0.0076728 | Q8_0 | 0.145635 |
| 1 | Q5_K | 0.313428 | 0.0076592 | Q5_K | 0.108615 |
| 10 | Q4_K | 0.251168 | 0.0076634 | Q5_K | 0.108586 |

These are repeated resident-matrix kernel timings, not end-to-end inference measurements. The arithmetic sum of mean projection and full-state kernel times is about 0.531 ms per sampled layer/token; excludes transfers, activation packing, HC, MoE and QSA.

The optional `--gpu-pack` mode at `a64227f` adds native Q8_0 and Q8_K activation packing. It requires exact scale bytes, integer codes and (Q8_K) sixteen block sums against the actual reference CPU packer, with separate diagnostics on mismatches and separate GPU kernel timings. The same projection and trace comparisons remain mandatory. F32 input bypasses packing. GGML is still linked as the oracle, not as the GPU compute path. First desktop run: Q8_K 896/896 encoded blocks bit-exact (229,376 codes and 14,336 block sums), all five associated projection matrices passed. Q8_0 codes were also exact (65,536/65,536), but only 5/2,048 FP16 scale blocks matched; 2,043 scales differed. First scale bytes GPU [0,26] vs CPU [58,26]. The Q8_0 output projection then failed (NRMSE 0.0942233, max absolute error 0.424345, 32,730/32,768 outside tolerance). CPU packing mode remains qualified; native GPU packing as a whole is not qualified. The failure is localized to Q8_0 scale representation, not the previously validated DP4A dot or integer codes.

Commit `874309c` replaces Q8_0 scale conversion and storage with explicit IEEE binary16 nearest-even encoding and a two-byte-aligned store. Adds a GPU conversion self-test covering normal numbers, ties, subnormals and overflow. No tolerance changed; CUDA recurrent, Q8_K, and dot code are unchanged. Desktop retest passed: binary16 self-test 10/10; Q8_0 2,048/2,048 blocks exact; Q8_K 896/896 blocks exact. All 294,912 INT8 codes, 2,944 encoded scale blocks and 14,336 Q8_K block sums matched. All 27 projection comparisons (2,073,600 scalar comparisons) passed, zero outside tolerance. GPU Q8_0 projection NRMSE returned to 1.74131e-07, identical to CPU-packed GPU result. Packing kernel times ranged 2.7992–3.343 µs across the six matrices. The precise compiler/intrinsic/store cause of the original corruption remains unproven; the explicit conversion/store path resolves the observed failure.

### Integrated native CUDA GDN chain

The standalone probe at `7f99bde` assembles the qualified kernels in `include/strata/qwen4/cuda_probe_kernels.cuh` (extracted from the prior probes). It loads three projection matrices and state weights per sampled layer, uses reference HC mixed input for all 128 positions, and runs activation packing, QKVZ and beta/alpha projections, convolution, normalization, recurrence, output gating, output packing and output projection without any host transfer between these operations. It compares QKVZ, beta/alpha, gated output and projected output with the llama trace, and final recurrent matrix/history with the scalar teacher-forced state. Exact full-sequence reset/replay of projected outputs and final states is required. Output activation pack differences versus quantized reference gated activations are reported diagnostically, not separately gated; propagated output error must meet the existing projection tolerance. No GGML library is needed. This is not a full transformer layer: HC, PLE and MoE are outside the tested chain. Desktop result: strict chain FAIL at final projection only; all upstream comparisons, final teacher-forced matrix/history comparisons and full-sequence reset/replay passed on all three layers. Across 786,432 projected output values, 2,458 exceeded the existing elementwise tolerance. Four of 1,572,864 output activation integer codes changed by one level after propagation of tiny upstream errors.

| Layer | Chain ms/token | Final projected NRMSE | Outside | Output pack codes changed | Scale blocks changed |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.573573 | 1.43875e-05 | 614 | 2 | 3/16384 |
| 1 | 0.463835 | 1.8903e-05 | 853 | 1 | 1501/2048 |
| 10 | 0.402565 | 5.72227e-05 | 991 | 1 | 1532/2048 |

Mean 0.479991 ms/token/layer. This is measured device chain time, excluding diagnostic downloads and reference checks. Upstream gated max absolute error <=1.43051e-06; final projected max absolute error 0.00298497 (layer 10). First out-of-tolerance positions: 9, 99, 17. First changed-code positions: 69, 99, 17, respectively; the earlier layer-0 failure suggests FP16 scale rounding can also contribute. These observations motivate isolation rather than relaxation of thresholds.

Commit `cb9368bc` adds untimed counterfactual projections: reference gated input packed and projected entirely on GPU, actual codes with reference scales, reference codes with actual scales, and reconstruction of their combined perturbation. Reports per-position violations and failures with identical packs. Diagnostic metrics do not replace the strict chain qualification; original tolerances, device operation order and output reset/replay are unchanged. Desktop retest: reference isolation PASS on all three layers (786,432 output values, zero outside tolerance). No violating position had identical packs. Only 7/384 layer-token positions failed the unchanged chain gate. Layer 0: codes-only 430 outside, scales-only 184 outside; layer 1: 855 and 0; layer 10: 989 and 0. Combined perturbation reconstruction passed (max absolute difference <=1.19209e-07). Strict chain remains FAIL, reset/replay PASS 3/3. Measured chain times 0.574909, 0.489284 and 0.403528 ms/token/layer. These controlled results attribute the observed projection amplification to activation repacking differences rather than a demonstrated error in the isolated native pack/dot operators.

```sh
nvcc -O3 -std=c++17 -arch=sm_75 -Iinclude tools/qwen4_cuda_gdn_chain_probe.cu -o /tmp/q4-cuda-gdn-chain
/tmp/q4-cuda-gdn-chain "$MODEL" benchmarks/qwen4/text128.I2miJt/llama.f32.trace
```

### Hybrid full-forward propagation diagnostic (pending desktop run)

The optional `STRATA_Q4_CUDA_GDN_CHAIN` build of the CPU diagnostic replaces the first N recurrent layers (default 30) with the native CUDA chain, including input and output projections, packing, recurrent state and convolution history. All weights are first loaded eagerly into RAM by the existing reference runner; selected GDN weights are then duplicated in VRAM for this diagnostic. Other operations retain the exact CPU reference graph path. No teacher-forced intermediate activation is used and no automatic unsupported-type fallback is allowed. The only forced input is the same 128-token sequence. There is no requirement of GPU bitwise equivalence, and no new tolerance or PASS criterion has been introduced. The unchanged CPU and isolated CUDA gates remain separate. This does not yet test indexed long-context attention, free-running generation, API, or final performance. GPU raw convolution trace is omitted; residual, router, gated and final logit comparisons remain available.

```sh
bash tools/qwen4_probe_hybrid_gdn.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 30
```

Creates a fresh `benchmarks/qwen4/hybrid-gdn.XXXXXX` directory, reports its path and saves config, forward, parity and summary logs. Optional final argument 0..30 allows diagnosing propagation from only the first N recurrent layers (0 is CPU-only control). The script reuses the saved reference and does not reload llama.cpp. No CUDA execution verified yet. Keep short-context F32 CPU reference configuration unchanged while evaluating this step.

Desktop hybrid run `hybrid-gdn.1xdkJ8` at `1b252fb1`: all 30 recurrent layers allocated on SM75 and 128/128 tokens executed. Load 25,025,610,240 bytes on host; CUDA free memory 3478 -> 2752 MiB (726 MiB incremental), CUDA total 3728 MiB. Fixed-input logit agreement 117/128 top1; 1140/1280 top10 overlap; mean KL(ref||native) 0.04666022, maximum 0.514622 at position 49, min cosine 0.78661122. Sum of 128 forward durations 139.03291 s (0.92065 token/s), diagnostic only, excludes initial weight load and offline analysis. Not a qualification PASS; quality drift requires investigation. Initial summary parser expected one pipe instead of two in the KL field; fixed in standalone `tools/qwen4_summarize_hybrid_gdn.py` and invoked by the wrapper. The saved real log passed the fixed parser locally; residual and route summary exercised with synthetic records; real trace analysis pending on desktop. To recover without rerunning inference:

```sh
python3 tools/qwen4_summarize_hybrid_gdn.py benchmarks/qwen4/hybrid-gdn.1xdkJ8 benchmarks/qwen4/text128.I2miJt
```

Real hybrid trace summary recovered: residual coverage 5120/5120, last layer mean NRMSE 0.18406823 and max 0.63613198; worst residual NRMSE 0.68031299 at position 32 layer 37. Expert overlap 38191/40960. Layer 0 route overlap 1024/1024, residual maximum NRMSE 0.004675983; layer 1 overlap 1022/1024, NRMSE max 0.0086426214; layer 2 overlap 1018/1024, NRMSE max 0.036121623. Pos 1 first residual NRMSE >1e-4 at layer 0 with first route change at layer 5; pos 0 first >1e-4 at layer 7 with first route change at layer 19. These measurements establish drift propagation but do not identify its precise cause. Next: use stage-level trace comparisons on layers 0,1,2,3,7 before changing kernel arithmetic. The selective trace reader and metrics were checked on a synthetic fixture including truncated-record rejection; real run pending.

```sh
python3 tools/qwen4_locate_hybrid_drift.py benchmarks/qwen4/hybrid-gdn.1xdkJ8 benchmarks/qwen4/text128.I2miJt
```

Stage-level hybrid trace result (desktop, real 128-token prefix): layer 0 HC attention was numerically exact at all 128 positions. At position 1 GDN projection NRMSE was 1.877e-7 but HC FFN mix NRMSE was 0.00171776, router 0.000782326, FFN output 0.0054693 and final residual 0.00467598. At pos 0 layer 7, QSA projection NRMSE was 6.873e-7 but HC FFN NRMSE 0.001228 and residual 0.001259. These observations suggest sensitivity at a quantized HC activation boundary; they do not prove which quantizer or exclude a graph mismatch.

Added selective two-trace HC replay to `tools/qwen4_replay_probe.cpp` (build with `STRATA_Q4_LLAMA_DOT` and GGML CPU/base as before). Reconstructs HC attention/FFN for both traces and checks bitwise reconstruction, reports down/up packed integer/scale differences and swaps only attention output or incoming residual/inject. Reads selected records at layer 0 positions 0,1,2,9,69,117 and layer 7 position 0; only HC weights are accessed in the mapped GGUF. Standalone selective trace-reader fixture passed (including truncated skipped payload rejection); HC replay function syntax checked with stub declarations, full GGML build and real-model replay pending desktop. No math, thresholds, or inference-path defaults changed.

```sh
/tmp/q4-replay "$MODEL" benchmarks/qwen4/text128.I2miJt/llama.f32.trace --hc-boundary benchmarks/qwen4/hybrid-gdn.1xdkJ8/hybrid.f32.trace
```

Desktop HC boundary replay: 7/7 cases reconstructed bit-exact for both CPU and hybrid traces. Layer 0 position 1 incoming residual and inject were exact; GDN output NRMSE 1.87661e-7 caused one Q8_0 integer code difference among 8192 in HC down (same scales), then one code and one scale difference in HC up; gate NRMSE 0.00133427, mixed NRMSE 0.00171776. Swapping only the attention output reproduced the hybrid HC mix exactly; swapping only the residual/inject reproduced the reference exactly. Layer 7 position 0: two down and two up integer codes changed (one up scale); incoming residual/inject swap reproduces the large HC difference to within NRMSE 9.63379e-8, while swapping only attention output stays close to reference. This establishes local quantization-boundary amplification, not full-model quality equivalence.

Extended the same replay with DOWN_F32, UP_F32, BOTH_F32 experimental precision policies: decode existing Q8_0 weights into temporary F32 matrices, use GGML F32 activation matmul for selected projections, compare native/reference residual inputs under **the same** policy and report policy-induced departure from original CPU Q8 separately. No forward changes or tolerance relaxation. Function syntax checked with stub declarations; actual GGML compile and real replay pending. If robust locally, evaluate an explicitly opt-in full-forward sensitivity test with CPU and hybrid using identical policies and compare both against the original llama.cpp baseline; lower local sensitivity alone does not establish improved model quality.

Desktop precision replay results (NRMSE, same-policy native/reference inputs): at layer 0 pos 1 Q8 0.00171776, DOWN_F32 1.88411e-7, UP_F32 0.000144487, BOTH_F32 2.1105e-7. Layer 7 pos 0 Q8 0.00122773, DOWN_F32 2.51794e-7, UP_F32 2.36548e-5, BOTH_F32 2.67967e-7. Worst across seven targeted cases: Q8 0.00171776, DOWN_F32 0.00101883, UP_F32 0.000418361, BOTH_F32 0.000104293. All original trace reconstructions bit exact 7/7. F32 changes local CPU output relative to the original Q8 policy (BOTH_F32 NRMSE 0.00869071 to 0.0145832 across cases, not a quality score). The isolated precision experiment confirms numerical sensitivity, not whole-model equivalence.

Next diagnostic: opt-in BOTH_F32 for both HC projections in all 40 trunk layers (attention and FFN); original output HC stays BF16 and every other projection is unchanged. Expands 160 validated Q8_0 matrices into a resident F32 cache, estimated 1,352,663,040 extra bytes (1.260 GiB); preflight includes actual cache payload and the existing 1 GiB margin. Original Q8 path remains default. A paired forward run shares immutable loaded weights but reconstructs all per-sequence states; first CPU GDN (0 GPU layers), then hybrid (30 GPU GDN layers). Compare logits with the same-policy CPU reference and separately against original llama.cpp for both paths; summarize full residual/router drift and per-token forward timing. This is diagnostic only, not a quality qualification or optimized benchmark. Resident changes syntax-checked against stub API; shell syntax and summary parser tested on synthetic fixture; actual full build and GPU run pending desktop.

```sh
bash tools/qwen4_probe_hc_precision.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt
```

Paired BOTH_F32 desktop run `benchmarks/qwen4/hc-f32-paired.NtorTu`: 160 cached matrices/1,352,663,040 bytes; one resident load 25,025,610,240 bytes; both 128-token runs complete. GPU free 3478 -> 2752 MiB. Same-policy hybrid vs CPU: top1 115/128, top10 1125/1280, KL mean 0.099433249/max 4.27911 (pos 48), min cosine 0.7090676; residual coverage 5120/5120, last-layer mean NRMSE 0.18068118/max 0.6309989, worst residual 0.63139927 at pos 90 layer 23; router overlap 38309/40960. CPU F32 HC vs original llama Q8 HC: top1 114/128, top10 1137/1280, KL mean 0.075647642/max 1.8053. Hybrid F32 HC vs original llama Q8 HC: top1 118/128, top10 1116/1280, KL mean 0.072019511/max 1.97389. CPU forward time 270.699s (0.47285 t/s), hybrid 250.708s (0.510554 t/s), excludes model load but includes diagnostic tracing. At pos 1 first residual NRMSE >1e-4 moved from layer 0 (Q8) to layer 6 (F32), but whole-model metrics did not improve consistently, and hybrid speed was ~45% lower than original Q8 diagnostic. Keep Q8 default; no quality qualification inferred.

Next isolation: optional `STRATA_Q4_CUDA_GDN_MODE=STATE_ONLY` performs QKVZ, beta/alpha and SSM output projections with existing CPU GGML dot path and only convolution, head prep and GDN state/gate on CUDA. No GPU projection matrices allocated in this mode. Native activations in each run, no reference injection. Compare against original CPU Q8 fixture, previously exact against llama.cpp on 128 positions. Wrapper logs residual/router and early-stage trace summaries. Full GPU GDN and Q8 remain default; paired precision wrapper pins FULL. CUDA bridge host control flow compiled/run against stub CUDA operations (including state-only return size and full-mode rejection); shell syntax passed. Actual NVCC kernel build and hardware run pending. This tests whether recurrent rounding alone propagates through the quantized network; it is not an optimized execution policy.

```sh
STRATA_Q4_CUDA_GDN_MODE=STATE_ONLY bash tools/qwen4_probe_hybrid_gdn.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 30
```

Desktop STATE_ONLY run `benchmarks/qwen4/state-only-gdn.xm9K4X`: all 30 recurrent layers, Q8 HC; 128 tokens complete. Free VRAM 3477 -> 3405 MiB (72 MiB delta vs 726 MiB FULL); forward 153.598 s (0.8333 tok/s, tracing included, load excluded). Top1 120/128, top10 1105/1280, KL mean 0.064643296/max 1.48715 (pos 49), min cosine 0.69789438. Residual coverage 5120/5120, last-layer mean NRMSE 0.19860054, worst 0.90963015 at pos 6 layer 32; router overlap 37984/40960. At layer 0 CPU inputs and QKVZ/beta-alpha are bit-exact 128/128; CUDA gated output NRMSE max 2.52569e-7, CPU output projection exact 123/128 with max NRMSE 6.47597e-5; HC FFN max NRMSE 0.000968457. State rounding alone can cross quantization boundaries. Compared to FULL, top1 improves but KL, top10 and residual metrics worsen; no serving or quality certification.

Complementary isolation `PROJECTIONS_ONLY`: all three GDN projections run on CUDA while recurrent/convolution computation stays on the CPU reference graph. GPU recurrent buffers are not allocated (only minimal inactive placeholders). This completes the CPU/FULL/STATE_ONLY/PROJECTIONS_ONLY diagnostic matrix with original Q8 HC and identical token IDs. Trace comparison uses real propagated activations, not teacher forcing. No tolerance changes. Bridge control-flow/shape and mode-rejection tests passed with stub CUDA, and wrapper shell syntax passed. Actual NVCC build and hardware run pending.

```sh
STRATA_Q4_CUDA_GDN_MODE=PROJECTIONS_ONLY bash tools/qwen4_probe_hybrid_gdn.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 30
```

Desktop PROJECTIONS_ONLY run `benchmarks/qwen4/projection-only-gdn.k5JsAD`: 30 GPU projection layers with CPU GDN state, Q8 HC; 128 tokens complete. Free VRAM 3478 -> 2822 MiB (656 MiB delta), forward 151.642 s (0.8441 tok/s, tracing included, load excluded). Top1 117/128, top10 1105/1280, KL mean 0.062611117/max 0.744909 (pos 49), min cosine 0.76525264; residual coverage 5120/5120, last-layer mean NRMSE 0.2011548, worst 0.78090072 at pos 20 layer 32; router overlap 37881/40960. Layer 0 HC is exact, QKVZ max NRMSE 1.1903e-7, beta/alpha 6.21824e-8, gated 2.86632e-7, output projection 0.00035805, HC FFN 0.00485977. Both split modes demonstrate divergence when only one GDN part is moved to CUDA. FULL has best mean KL and speed among these three GPU diagnostics, STATE_ONLY best top1 and memory; no GPU quality certification. Preserve all diagnostic modes; use the exact CPU path as optimization control.

## Gate 3 — optimization

Initial opt-in CPU vocabulary-head row parallelism: independent contiguous row shards, original activation pack and GGML vec-dot unchanged within each worker; concatenate in vocabulary order. Default remains serial. `STRATA_Q4_PROFILE=1` times embedding, PLE, HC, GDN, QSA, MoE, residual and output head separately. Paired wrapper runs serial then parallel on identical IDs, one resident load, fresh states, trace disabled for both. Strict byte comparison of both logits to each other and the matching prefix of the 128-token CPU oracle; any mismatch fails. 32/64/128 token options. Synthetic row-shard partition and profile helper compiled/tested with a mock projection, Bash syntax passed; actual desktop compilation, bit-exactness and speedup pending. Thread start costs and warm-cache/order effects are included; not yet a production speed benchmark.

```sh
bash tools/qwen4_profile_head.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 6 32
```

- Measure prefill and decode at short contexts with stable resident footprint. Test expert cache placement, native CPU experts and GPU DP4A, then bounded staging and phase-aware reclaim only when correctness holds.
- Enable longer contexts and hybrid KV one change at a time; include real RAM/VRAM telemetry. Reuse earlier Q36 techniques only after testing their applicability to this architecture.

Desktop paired head run `benchmarks/qwen4/head-profile.ZwQpXr`: 32 real prefix tokens, 1 vs 6 head threads; both head modes bit-exact against each other and llama.cpp (7,946,240 logits). Serial stage total 36.3898 s (0.879367 t/s), parallel 34.1964 s (0.93577 t/s); head 1.59759 -> 0.531418 s (3.006x). Parallel CPU profile: MoE 16.7469 s (48.97%), GDN 5.46833 s (15.99%), HC FFN 4.98813 s (14.59%), HC attention 4.69551 s (13.73%), QSA 1.2395 s (3.62%), logits 0.531418 s (1.55%). Fixed ordering, stage times only, trace disabled; total gain includes run-order effects. CPU head remains opt-in.

Next optimization: `STRATA_Q4_WEIGHT_ACCESS=BORROW` uses aligned immutable resident pointers in CPU HC/MoE graph weight tensor metadata instead of copying bytes per graph. Activation allocation remains unchanged, unaligned weights fall back to COPY. No changes to quantization, routing, operation order or CUDA mode; COPY default unchanged. Paired wrapper uses the same six head threads and Q8 HC for both, fresh states, one load. Validates borrowed byte coverage and all logits against original CPU reference. Synthetic mock GGML copy/borrow/alignment fallback tested and shell syntax checked; actual GGML integration and speedup pending.

```sh
bash tools/qwen4_profile_weights.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 6 32
```

Desktop weight profile `benchmarks/qwen4/weight-profile.SZpGbA`: 32 real tokens, six head threads both runs. COPY 34.1489 s (0.937071 t/s), BORROW 11.2147 s (2.85341 t/s), 3.045x speedup; coverage 42304 tensors, 29,698,818,048 bytes copied vs borrowed, zero copy fallback. Both modes bit-exact against each other and llama.cpp (7,946,240 logits). MoE 16.7357 -> 2.80641 s, HC attention 4.71578 -> 0.547399 s, HC FFN 4.93568 -> 0.803467 s. GDN now 5.11158 s (45.58% of total), MoE 25.02%, QSA 10.11%. These times are sequential diagnostic stages, not production throughput. COPY remains default; use BORROW explicitly in next CPU optimization trials.

Next opt-in `STRATA_Q4_TRUNK_THREADS=6`: persistent parked worker pool splits direct CPU trunk projections into independent contiguous output-row ranges, for matrices >=1 MiB and >=1024 rows. Same dot/activation pack per shard, concatenated in row order. No change to GDN graph recurrence, MoE or HC operations. Both paired runs use six output-head threads and BORROW, with one resident load, fresh states, no trace. Coverage and bit-exact checks against the same CPU oracle. Synthetic projection partition, repeat dispatch, small fallback, exception recovery and Bash syntax tested; full GGML build and desktop proof pending. Serial remains default.

```sh
bash tools/qwen4_profile_trunk.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 6 32
```

Desktop trunk pool pair `benchmarks/qwen4/trunk-profile.pAtGMg`: 32 real tokens, six head threads and BORROW in both. Serial trunk 11.7392 s (2.72592 t/s), six workers 9.55825 s (3.34789 t/s), +22.8% throughput; pool coverage 2624 calls / 25,898,778,624 bytes of weight matrices processed. Both modes bit-exact vs each other and llama.cpp (7,946,240 logits). GDN 5.27521 -> 3.84214 s, QSA 1.17167 -> 0.844399 s, PLE 0.105277 -> 0.0538011 s. Parallel profile: GDN 40.20%, MoE 28.46%, HC attention 5.81%, HC FFN 8.65%, QSA 8.83%, head logits 5.39%. Fixed execution order and timing of diagnostic stages only.

Next opt-in persistent GGML graph executor: compile with `STRATA_Q4_PERSISTENT_GRAPH_POOL` and select `STRATA_Q4_GRAPH_POOL=1`. Reuses one six-thread GGML CPU pool and aligned, grow-only graph-plan workspace for sequential graphs, including HC/MoE, GDN and QSA; polling disabled to avoid competing with trunk row workers. Same operation graph and numerical kernels; no default change. Paired script enables BORROW, six head threads and same trunk workers for both runs; strict prefix comparisons and actual persistent graph call coverage. Mock GGML API lifecycle, buffer growth and legacy fallback plus Bash syntax checked. Actual API compatibility/build, numerical parity and speed on desktop pending.

```sh
bash tools/qwen4_profile_graph.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 6 32
```

Desktop graph pool pair `benchmarks/qwen4/graph-profile.OI4rcd`: 32 real tokens, six head/trunk workers and BORROW both runs. Ephemeral 10.2076 s (3.13492 t/s); persistent 10.1865 s (3.1414 t/s), +0.21% throughput. 21,536 graph calls, 2 workspace grows, 3,148,544 bytes reusable workspace. All three bit-exact checks PASS (7,946,240 logits); no meaningful speedup established. Keep persistent optional, use ephemeral for subsequent comparison.

Next optimized paired CPU/CUDA diagnostic: allow CPU-only graph BORROW and trunk row workers in the CUDA-enabled runner; same settings for the forced CPU run and hybrid run. Q8, six head/trunk workers, ephemeral graph pool, trace off, 128 real token IDs, one load. Exact CPU vs llama logits required; hybrid compare reports top1/top10/KL/cosine, not a pass threshold. FULL default, split modes selectable (1..30 CUDA GDN layers). Existing diagnostic defaults unchanged. Shell syntax and summary parsing tested against a synthetic 128-row log; actual desktop compilation and matched performance/quality pending.

```sh
STRATA_Q4_CUDA_GDN_MODE=FULL bash tools/qwen4_profile_hybrid.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 30
```

Desktop optimized hybrid pair `benchmarks/qwen4/optimized-hybrid.Uo13d7`: 128 real-text IDs, one resident load, BORROW/6 head/6 trunk workers, ephemeral graph pool, tracing disabled. Forced CPU 39.5959 s (3.23266 t/s), CUDA FULL 24.7207 s (5.17784 t/s), +60.17% throughput. CPU bit-exact vs original llama.cpp oracle. Hybrid quality metrics unchanged from original unoptimized FULL diagnostic: top1 117/128, top10 1140/1280, mean KL 0.0466602221, max KL 0.514622 at pos 49, min cosine 0.78661122. GDN 15.8285 -> 2.19875 s (7.20x); MoE 10.6335 s (43.01% of hybrid stage total). CUDA free memory 3477 -> 2751 MiB (726 MiB footprint, total reported 3728 MiB). This is a fixed-token diagnostic, not free-running generation, API or quality qualification. Preserve exact CPU path as control.

Next expert-cache experiment: offline replay of existing Q4TRACE1 route records, using actual per-layer expert tensor payload bytes from the GGUF header. Cache entries group gate/up/down for each (layer, expert). Compare global LRU, equal-byte per-layer LRU and static frequency-trained storage (first 32 tokens only); evaluate on remaining 96 tokens, warm LRU on the same first 32. Report hit rates by access and payload byte, warm/final payload and missed payload MiB/token. Sweep 256, 512, 1024, 1536, 2048 MiB. No GPU allocation, weight reads or full trace materialization; no estimate of real GPU throughput or proof of cache effectiveness on unrelated prompts. Synthetic trace, truncation detection, LRU and static policy tests passed; real trace and GGUF validation pending.

```sh
python3 tools/qwen4_expert_cache_sim.py --self-test
python3 tools/qwen4_expert_cache_sim.py "$MODEL" benchmarks/qwen4/text128.I2miJt/llama.f32.trace | tee benchmarks/qwen4/expert-cache-sim.log
```

Desktop expert-cache simulation: 5120/5120 route records, 40960 accesses, 10452 MiB trunk expert payload, 326.62 MiB/token selected. First 32 train/warm, last 96 eval (30720 accesses). Global LRU hit percentages 0 / 47.41 / 66.63 / 77.13 / 82.05 for 256 / 512 / 1024 / 1536 / 2048 MiB respectively. Corresponding miss payload MiB/token 326.62 / 173.03 / 110.18 / 75.47 / 59.29. At 1536 MiB layer LRU 75.10%, static trained 45.41%; global LRU is the candidate for first cache integration at 1536 MiB (1215 MiB nominal remaining after measured GDN allocation). Locality is fixture-specific, transfer volume hypothetical, no measured GPU cache or PCIe rate.

Next native expert CUDA dot qualification: original IQ2_S, IQ3_S and IQ4_XS blocks, Q8_K activations, signed DP4A in groups of eight with shared subscale, copied format codebooks only. Sample layers 0/10/39, six real positions, highest and lowest ranked selected expert per position; all three matrices (108 tests). Gate/up inputs are reference FFN HC mixes; down receives CPU-derived SwiGLU (with model clamp) identically on both paths. Compare native GPU pack bytes with CPU Q8_K, then dots using reference packing with original GGML CPU vec_dot, report per type and matrix coverage and resident kernel timings; no full weight load, no concatenated CUDA expert chain or cache yet. Host arithmetic scale grouping tested across 3000 synthetic blocks; actual compilation and SM75 testing pending. No claim of bit-exact dot product or model quality.

```sh
LLAMA=/mnt/data/sda1/llama.cpp2
LIBDIR=$(dirname "$(find "$LLAMA/build" -name libggml-base.so -print -quit)")
nvcc -O3 -std=c++17 -arch=sm_75 -Iinclude -I"$LLAMA/ggml/include" tools/qwen4_cuda_expert_probe.cu -L"$LIBDIR" -lggml-cpu -lggml-base -o /tmp/q4-cuda-expert
LD_LIBRARY_PATH="$LIBDIR:${LD_LIBRARY_PATH:-}" /tmp/q4-cuda-expert "$MODEL" benchmarks/qwen4/text128.I2miJt/llama.f32.trace | tee benchmarks/qwen4/cuda-expert-parity.log
```

Desktop native IQ expert projection isolation: PASS 108/108 matrices, 110592 output values, 648/648 Q8_K activation blocks exact, all outside=0, maximum absolute error 9.53674e-7, per-category NRMSE <= 1.073e-7. Resident dot timings 13.89–16.41 microseconds/matrix on SM75. Actual integrated chain quality not established.

Next opt-in GPU expert diagnostic: keep CPU graph router, shared expert and ordered reduction; routed gate/up/SwiGLU/down run on CUDA from original quantized matrices. Single byte-bounded contiguous arena, best-fit extents and global LRU with coalescing, possible extra evictions from fragmentation. Immutable resident host pointers are uploaded on misses (pageable host memory/default stream); staging mode reuses just one 2 MiB slot. Batch returns eight outputs once per layer. 1536 MiB initial budget, minimum 256 MiB CUDA reserve before scratch. Report real hit/miss/eviction and upload bytes; no SSD access on forward. Three fixed-token runs per resident load, same GDN FULL, six CPU workers, BORROW; CPU experts then GPU staging then GPU cache. Strict byte comparison staging vs cache; quality comparison of all modes vs llama oracle is diagnostic, not numerical certification. Host allocator self-test (50,000 randomized accesses) and shell syntax passed; CUDA compilation and desktop execution pending. Fixed order, no transfer overlap optimization, no long-context or free generation yet.

```sh
bash tools/qwen4_profile_experts.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 1536
```

Desktop expert/cache integration (user-supplied run `expert-profile.OGhcLe`, code cee49390): one 25,025,610,240-byte resident load, same 128 real-text positions. GTX 1650 SUPER SM75, 4 GiB nominal, Ryzen 1600 AF, 32 GiB host, 6 workers. GDN+CPU experts 24.6832 s / 5.18571 t/s; GDN+GPU staging 24.2179 s / 5.28536 t/s; GDN+GPU cache 1536 MiB 21.1414 s / 6.05447 t/s (+16.75% vs CPU experts; +14.55% vs staging). MoE 82.921 / 78.5734 / 53.3332 ms/token respectively. Cache 29746/40960 hits (72.62%), 11214 misses, 9819 evictions, peak 1609867264 bytes, 1216 MiB CUDA free after allocation. Upload 43838865408 -> 12114771968 bytes (326.625 -> 90.2621 MiB/token). All 31,784,960 staged and cached GPU logits bit-exact. Against llama CPU oracle: GDN top1 117/128, top10 1140/1280, mean KL 0.0466602221; stage/cache top1 117/128, top10 1119/1280, mean KL 0.0603926078, max KL 1.03876. Cache itself introduces no additional difference on this fixture, but GPU numerics not certified, and fixed-token throughput is not production decode throughput.

Next: bounded free-running greedy text continuation (not chat). Same immutable resident weights and fresh sequence state for forced CPU, GPU staging and GPU cache. Native tokenizer round-trip for a raw text prompt, prompt+generation budget <=128, max 64 generated tokens, stop on declared EOS/EOT/EOM token IDs, no MTP/sampling beyond argmax. The first generated ID comes from the last prompt evaluation; subsequent forward steps feed previous generated IDs, with separate prefill and decode wall times. Save raw IDs, decoded text and evaluated logits; compare CPU/cache common generated prefix and require GPU staging/cache IDs and evaluated logits bit-exact. Synthetic extracted-loop test (fixed mode, one-token budget, stop token) and shell syntax passed; CUDA compilation and real model free generation pending. This does not qualify chat templates, tools, long context or OpenCode.

```sh
bash tools/qwen4_greedy_smoke.sh "$MODEL" /mnt/data/sda1/llama.cpp2 1536
```

Desktop free-running generation milestone (user-supplied run `greedy.BD6XUy`, code d8eb368f): raw prompt "The capital of France is", 5 prompt IDs and 64 freely generated IDs per mode (budget stop; 63 decode steps). CPU prefill 1.70963 s, decode 20.1222 s / 3.13088 t/s; staged GPU 0.989222 s, 11.9158 s / 5.28711 t/s; cached GPU 0.910897 s, 9.51977 s / 6.61781 t/s (+25.17% vs staging, 2.11x CPU). All three continuations start correctly with Paris and continue with coherent lists of country capitals. Staging/cache generated IDs and all 16,885,760 evaluated logits bit-exact (68 x 248320). Cache hits 18904/21760 (86.875%), misses 2856, evictions 1429; transfer 326.625 -> 43.011 MiB per evaluated token. This repetitive prompt is not a representative coding workload. CPU/GPU share 5 generated IDs, first generated divergence at index 5 (context row 9, CPU ID 279, GPU ID 9564); even earlier prefill argmax differences at rows 0 and 1. Different continuation is not automatically a quality failure, nor proof that remaining numerical drift is harmless. No chat template, coding, tool calls or stop-token behavior qualified by this run.

Offline alignment diagnostic: use existing prompt IDs, generated IDs and both full logits files, compare only rows with identical input histories through and including first differing prediction; check stored greedy argmax identities, report rank, candidate probability and top1 margin on divergent row, KL and cosine on all aligned rows. Never compare subsequent divergent histories. Synthetic tests for first divergence, identical and unequal lengths, immediate divergence and truncated logits passed. Real run pending; no model load needed.

```sh
python3 tools/qwen4_greedy_alignment.py --self-test
python3 tools/qwen4_greedy_alignment.py benchmarks/qwen4/greedy.BD6XUy | tee benchmarks/qwen4/greedy.BD6XUy/alignment.log
```

User llama.cpp comparison (reported, not reproduced): 20–22 decode t/s with same IQ2_M GGUF on desktop GTX 1650 SUPER, `-ngl 999 -cmoe --moe-cache-mib 500 --moe-cache-cpu-share 0 -lv 4 -fa on --jinja -t 8 -tb 8 -b 128 -ub 128 -np 1 --reasoning on -lzm off --load-mode none -ctk q4_0 -ctv q4_0 -c 100000`. No explicit MTP flag; actual resolved tensor placement, occupied context and MTP state not yet confirmed. Mini-Strata's 6.62 t/s raw continuation is not directly matched to that server workload.

Real greedy alignment: 10 comparable rows, top1 7/10, mean KL CPU||GPU 0.0184908761, max 0.0675905338. First generated divergence row 9: CPU ID 279 p=0.157402353 vs ID 9564 p=0.144818997 (gap 0.0833206177 logits); GPU ID 9564 p=0.185287687 vs ID 279 p=0.115204965. Top10 overlap 10/10 at this row. Ranking change, not quality certification.

Next GPU output head experiment: original Q8_0 output.weight, 2048 x 248320, 540344320 bytes (515.3 MiB), no weight conversion. Allocate after 1536 MiB expert cache and enforce 256 MiB CUDA reserve including scratch; quantize input and use existing SM75 DP4A kernel, return full F32 vocabulary to CPU. Compare CPU vs GPU head on identical 128 input IDs with one resident host load, fresh states/cache, same 8 head/trunk workers in both runs. Check matching expert cache counters (not proof of state parity), compare all head logits and report measured head and total throughput. Fixed order, isolated head change; no GPU quality certification. Shell syntax verified; real CUDA compilation and desktop execution pending. Not yet an optimized output kernel, and no promised throughput gain.

```sh
bash tools/qwen4_profile_cuda_head.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 1536
```

Desktop GPU output head (run cuda-head-profile.Gc7rsr, code a9e46f44): 128 identical input IDs, 8 workers in both, 1536 MiB expert cache, CPU head 21.9658 s / 5.82725 t/s, CUDA head 20.7974 s / 6.15462 t/s (+5.62%); head 17.0282 -> 8.218 ms/token (2.07x), 540344320 Q8_0 bytes resident, free CUDA 700 MiB after allocation. Matching expert cache counters, top1 128/128, top10 1280/1280, max abs 6.19888e-6, mean RMSE 3.85985969e-7, mean KL 3.96371379e-13 vs matched cached CPU head. Fixed-token comparison, not free generation. 8 workers do not establish benefit over 6; earlier run was separate. Preserve CPU exact oracle.

Next resident GPU trunk HC: 80 mixers, original Q8_0 down/inject (8192 x 260) and up (256 x 8192), F32 norm gamma, 345.15625 MiB total plus shared workspace ~115 KiB, allocate after GPU head and cache with >=256 MiB reserve. GPU RMS normalization, Q8 pack/dot, SiLU, gate and four-stream reduction, return only mixed 2048 floats + four injection logits; output BF16 HC mixer and residual combine remain CPU. One activation workspace, no per-mixer scratch allocations. Compare both modes with GPU head and GDN, same expert budget, 8 workers, fixed 128-token sequence and fresh recurrent/cache state; include original llama CPU oracle. Routing may change due to HC quantization/numeric drift, so cache counters are measured rather than forced equal. Shell syntax passed; CUDA compilation, throughput and end-to-end accuracy pending. No claim of full GPU resident activation pipeline yet.

```sh
bash tools/qwen4_profile_cuda_hc.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 1536
```

Desktop HC experiment `cuda-hc-profile.XHLjOd` (ae47bb68): both paths replayed 128 identical real-text IDs with GPU head/GDN, resident host weights and 1536 MiB expert cache. CPU HC 19.9789 s / 6.40676 t/s; CUDA HC 16.0848 s / 7.95783 t/s (+24.2%). HC attention 17.9249 -> 5.23614 ms/token; HC FFN 24.3267 -> 12.0998 ms/token. CUDA HC path QSA 27.9222 ms/token, MoE 50.4769 ms/token. Cache upload 90.2621 -> 89.7565 MiB/token. Against matched CPU-HC path top1 116/128, mean KL 0.0825717568; against llama CPU oracle top1 117/128, mean KL 0.0813405685. Numerical divergence remains unacceptable as a strict parity result; no quality certification. Despite only 345.156 MiB HC payload, reported free VRAM fell from 700 to 58 MiB after the 80 mixers (240 separate weight/gamma allocations plus workspace). Actual overhead must be measured, not inferred from payload.

Next experiment: group HC matrices and gamma in one aligned CUDA arena, retaining identical kernels and original weights. Add an opt-in ten-layer CUDA short-dense QSA bank in a separate aligned arena: original Q/K/V/output weights (~177.7 MiB from audited IQ2_M tensor groups, plus alignment), 5 MiB F32 KV capacity (128 positions across ten layers), shared workspace. GPU RMS/RoPE, causal dot/softmax/value gather, sigmoid gate and output projection, with only mixed input and final output transferred in the untraced run. No indexer projection on this path because all 128 visible positions fit within the reference dense budget; this is not sparse QSA, quantized KV or production long context. Compare CPU QSA vs CUDA QSA with **both** using arena-backed HC, GPU GDN/head and same 1024 MiB expert cache. Fresh states, fixed sequence, reported memory and logits metrics; use 768 MiB if memory preflight rejects 1024. The arena layout is an optimization hypothesis, not a measured saving yet. Actual CUDA compiler and numerical/performance test pending on desktop; script syntax checked.

```sh
bash tools/qwen4_profile_cuda_qsa.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 1024
```

Desktop QSA/HC arena experiment `cuda-qsa-profile.HGIGBS` (953ae884): matched 1024 MiB cache, all GPU GDN/HC/head, 128 fixed IDs. CPU QSA 16.4659 s / 7.77362 t/s; short dense CUDA QSA 12.5712 s / 10.182 t/s (+30.98%). QSA stage 28.0892 -> 3.13808 ms/token (8.95x). HC arena measured 1210 -> 864 MiB free, 346 MiB cost versus previous separate allocations 700 -> 58 MiB (642 MiB cost); inferred measured reduction 296 MiB, accounting for allocator reporting granularity. QSA bank 186306560 matrix bytes + 5242880 KV bytes, 678 MiB free after allocation. MoE 51.3891 ms/token (52.32% of profile); routed cache batch 3.52095 s across 128 tokens (~27.51 ms/token, includes transfer and output copies), 123.136 MiB weight upload/token, 25663 hits/15297 misses. QSA versus matched CPU QSA top1 116/128, mean KL 0.0506178752; versus llama CPU oracle 115/128, mean KL 0.0626759652. No free-generation or long-context qualification.

Next resident MoE experiment: keep all 40 F32 router matrices, scalar shared gates and Q8_0 shared gate/up/down matrices resident in a single 217907200-byte (207.8125 MiB) aligned arena; GPU dense router, stable softmax/top8 and normalized weights, routed expert DP4A unchanged, GPU shared SwiGLU and weighted reduction. Host still resolves/cache-stages selected expert views; short ID/probability readback is required after routing, but no eight separate expert output vectors are returned. Both runs use GPU QSA/HC/GDN/head and same 1024 MiB routed expert cache. Report real allocated memory, 5120 resident calls, route and finish time, cache counters and full logits comparison. Legacy batch timing remains isolated; resident route/finish measurements include shared/merge and cannot be equated to routed-only batch timing. GPU route rounding/tie behavior can change selected experts. Host-body synthetic route/merge checks (uniform ties, normalizing weights and factor/epsilon, weighted output) and Bash syntax passed; CUDA compilation and real inference test pending. This does not yet overlap PCIe transfers or validate long context, chat or free generation.

```sh
bash tools/qwen4_profile_cuda_moe.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 1024
```

Desktop resident MoE experiment `cuda-moe-profile.vpwAla` (a68ae599): matched GPU QSA/HC/GDN/head and 1024 MiB cache, 128 fixed IDs. CPU router/shared/reduction 13.4916 s / 9.48737 t/s; CUDA resident MoE 12.6264 s / 10.1375 t/s (+6.85%). MoE 55.5029 -> 46.075 ms/token; route 2.04647 s (15.988 ms/token, includes input upload, router matvec, selection and readback), finish 3.78653 s (29.5823 ms/token, includes routed weight uploads, kernels, shared and merge). Actual resident arena 217907200 bytes, 470 MiB CUDA free. Cache 25709/40960 hits, 122.700 MiB upload/token. Versus matched hybrid MoE top1 109/128 KL 0.0598378543; versus llama CPU oracle top1 114/128 KL 0.0791035017. Modest measured speed gain, slower than previous 10.182 t/s separate run; numerical parity and free generation still not qualified.

Next opt-in router optimization: preserve original F32 router matvec, serial FP64 softmax and selected-weight accumulation order, but use one 256-thread block with parallel exponentiation/normalization and stable warp top8 reductions (lower ID breaks ties), rather than serial scan inside each top-k iteration. Same GPU resident MoE, cache, transfers and expert kernels on both runs. A six-case CUDA synthetic byte-comparison must pass before the optimized run (including ties, extreme softmax underflow, scaling and epsilon); full 128-token logits byte comparison is a strict acceptance gate, not a quality certificate against llama CPU. Host simulation of warp selection topology matched stable sorting on 1000 fixtures; Bash syntax checked. Actual CUDA compilation and timings remain pending. Route wall time includes more than the selection kernel, so no claimed speedup until measured.

```sh
bash tools/qwen4_profile_cuda_router.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 1024
```

### SM75 decode audit — 2026-12-21

**First experiment: time and replace the CPU residual graph behind an opt-in switch.** Then measure a device-resident HC path and compare expert placement policies independently. Keep the existing CUDA router pair as a control. This is a plan based on supplied logs and source inspection at `fc1f7aa03`. No new GPU runs or kernel changes.

#### Ornith 1.5 35B IQ3_XXS reference

GTX 1650 SUPER 4 GiB, Ryzen 5 1600 AF, 32 GiB. User's 17 December expert-capacity sweep, `configs/hybrid-sm75.sh`, 128 resident KV pages, chunk 512, hybrid rows 8, five pool workers, MTP and CUDA Graphs off. The allocated limit was 262144. The benchmark actually processed 512 prompt tokens followed by 128 generation steps. The [Q36 benchmark](../src/qwen35/q36_engine.cu) includes greedy selection. No forced IDs in the command.

| Slots per layer, prompt → decode | PP512 tok/s | TG128 tok/s | Median TG | GPU share of hybrid entries |
|---|---|---|---:|---:|
| 17 → 26 | 132.6 / 132.2 / 132.1 | 40.1 / 32.9 / 33.6 | 33.6 | 50.9% |
| 18 → 27 | 132.1 / 131.0 / 131.0 | 31.6 / 34.8 / 35.4 | 34.8 | 46.0% |
| 19 → 28 | 131.2 / 131.1 / 131.0 | 28.5 / 39.5 / 33.3 | 33.3 | 50.1% |
| 20 | allocation failed, 1244 MiB required and 1243 free | — | — | — |

The three successful settings reclaimed 414.84 MiB each. Keep 40.1 as the peak and 34.8 as the best observed three-run median. Three repetitions cannot establish the optimal slot count. More GPU hits alone did not predict the best median. For actual longer prompts see the [separate GQA series](../benchmarks/reports/v5.3e-gqa.md).

#### Branches reviewed

All 18 `experimental/` tips are ancestors of or equal to `hybrid-kv` (295cb41dc), 191 commits behind this review. Two names point to 1004ac36c. The independent `main` (2b9bdd1af) contains the roadmap and research history. The executable Qwen4 work lives on `dev/qwen4-sm75`. No branch merge is needed.

| Experimental branches | What to reuse |
|---|---|
| pascal-iq2-mmq, turing-dp4a | Quantized matrix work for batched prefill. Measure single-row decode separately. |
| adaptive-cache-v2, layer-aware-cache | Forced IDs, per-layer cost, replacement limits and hysteresis. Rank by time saved per byte. |
| phase-aware-vram, unified-expert-arena, dynamic-staging-reclaim, multi-region-reclaim, activation-tail-reclaim | Separate prompt and decode lifetimes. Only lend scratch after proving the last reader has finished. The 414.84 MiB figure belongs to Q36. |
| adaptive-kv-cache, kv-expert-fusion, attention-optimization, gqa-fused | Revisit KV formats and grouped reads after validating Qwen4 attention semantics. |
| tiled-prefill, compact-attention-scratch, windowed-split-k, paged-kv, hybrid-kv | Bound scratch and move cold pages for longer contexts. Current QSA diagnostic caps positions at 128. |

Q36 submits GPU work and runs `moe_hybrid_cpu` for missing experts on small batches, then merges result rows in slot order. Qwen4 has 30 GDN and 10 QSA layers, four residual streams and a 10.729 GiB PLE table accessed by row. Keep that table in RAM for now. PLE accounts for 2.08 ms/token here. The [Qwen4 bridge](../tools/qwen4_cuda_expert_bridge.cu) reads back selected IDs, uploads gate/up/down on each miss on stream 0, executes all eight routed experts on GPU, then runs the shared branch and reads back the result. Moving misses to CPU would require compatible quantized dots, clamps and ordered reduction. A Q36 cache setting alone cannot enable this.

#### Qwen4 IQ2_M paired run

User's 21 December `cuda-router-profile.ZJpwNX`, 128 fixed IDs, 1024 MiB expert cache, [paired script](../tools/qwen4_profile_cuda_router.sh). Serial ran first. Repeat in both orders before attributing the full gain to the kernel.

| Metric | Serial | Warp parallel |
|---|---:|---:|
| Sum of profiled stages, seconds | 12.2406 | 10.4010 |
| Profiled positions/s | 10.457 | 12.3065 |
| Sum of TOKEN seconds | 13.6263 | 11.7572 |
| Positions/s from TOKEN durations | 9.394 | 10.887 |
| Route ms/position | 15.90 | 1.76 |
| Finish ms/position | 28.75 | 28.81 |

The [probe](../tools/qwen4_forward_probe.cpp) ends stage timing after logits. TOKEN also covers step teardown, writing 248320 floats and argmax. The parallel gap is 10.60 ms/position. Isolate those costs before assigning the gap to I/O. Neither rate measures free generation. Both runs had 25709 hits out of 40960 (62.77%), 15251 misses, 14344 evictions and 122.7 MiB uploaded per position. Finish includes computation and synchronization. Transfer time was not isolated.

Full serial and parallel logits matched byte for byte. Against llama.cpp the parallel run matched top-1 at 114/128 positions and 1090/1280 top-10 entries, mean KL 0.07910. Keep the CPU oracle and diagnose the first divergence before release.

#### Time budget and experiment order

Parallel stages total 81.26 ms/position. MoE takes 31.01, leaving 50.25 ms even with a hypothetical zero-cost MoE, or 19.90 positions/s. HC attention, HC FFN and residual together take 24.60 ms. These buckets also include CPU work and checks. Even eliminating both groups leaves about 25.64 ms before selection. Improving GDN (13.03), logits (6.77) or another stage is necessary to cross 40 on this workload.

| Target tok/s | Total ms/token | Reduction from profiled stages alone, ms |
|---:|---:|---:|
| 22 | 45.45 | 35.80 |
| 34 | 29.41 | 51.85 |
| 34.8 | 28.74 | 52.52 |
| 40 | 25.00 | 56.26 |
| 40.1 | 24.94 | 56.32 |

1. Split timing for both combines, HC mix, finite checks, step teardown, output writes and argmax. Compare the current [GGML combine](../include/strata/qwen4/hc_graph.hpp) with the existing native CPU combine independently of the mixer. The current build creates 80 graph contexts per position. Check all 80 residuals per position and full logits against the unchanged GPU path. Locate any first differing value.
2. Keep the 8192-float residual and injection factors on GPU across combines and mixers. Preserve the layer 1 PLE boundary. Track host round trips and synchronize only at required dependencies. Measure GDN and QSA boundaries separately.
3. Replay the same routes. Compare existing uploads, CPU misses overlapping GPU hits, and a capped CPU share with selective uploads. Start with fixed placement, then test promotion. Use separate scratch and completion events before slot reuse. Record CPU wait, copy time, GPU time, overlap, per-layer misses, bytes, VRAM and page faults. Keep the fastest correct wall time even if its hit rate is lower.
4. Measure device argmax with deterministic ties separately from full-logit validation. Check greedy IDs, reset and replay. Run at least five timed repetitions after warm-up, alternate order, report median and p95 latency. Compare to the reported llama.cpp 20–22 tok/s with the same model, IDs, context, KV types, sampler and output policy. Record both commits and clocks. Use a short shared test first, then PP512/TG128 only after lifting the QSA limit. Keep 128K/262K qualification separate.

### Opt-in CPU residual experiment

Run from the repository root with the same model and 128-ID reference as the router pair. Reserve about 610 MiB for five logit files plus build space.

```bash
MODEL=/mnt/data/sda1/models/Qwen4-35B-A3B-IQ2_M.gguf
bash tools/qwen4_profile_cuda_router.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 1024 residual
```

The fifth argument selects the residual experiment. Omitting it retains the serial vs parallel router benchmark. The forward probe also accepts `STRATA_Q4_RESIDUAL=NATIVE` to replace only the two residual combines per layer. The native implementation mirrors GGML's sigmoid formula and stores the rounded product before adding the residual.

The harness first compares synthetic vectors against the linked GGML. With `STRATA_Q4_RESIDUAL=ABBA` it loads the model once and uses the parallel router for every pass. A verification pass checks all 10,240 combines against GGML and reports the first mismatch. Four fresh runs follow in graph, native, native, graph order. The summary requires identical input IDs and byte-identical full logits across all five files. It reports step throughput separately from writes and argmax. The final llama.cpp top-1 score measures a separate reference difference. These fixed positions do not qualify free generation.

Local CPU test on AMD EPYC 9V74, GCC 14, llama.cpp b12974 (72a780e), -O3 -march=native, five runs. All 657,920 synthetic float values matched per run. Median elapsed time for 80 width-2048 combines was 8.48 ms with GGML and 0.175 ms native. This isolated microbenchmark does not predict Ryzen or end-to-end speed. The following run measures the full step on the target machine.

#### GTX 1650 SUPER result — 2026-12-21

User run `cuda-residual-profile.X6dH2D` on 5b8d17e39, Qwen4 35B IQ2_M, 128 fixed IDs, parallel router, 1024 MiB expert cache. The verification pass checked 10,240 combines. The harness reports byte-identical full logits across all five passes. Top-1 agreement with llama.cpp remains 114/128.

| Timed pass | Step positions/s | Both combines ms/position | Logit writes ms/position |
|---|---:|---:|---:|
| Graph A1 | 11.6643 | 16.9143 | 96.8883 |
| Native B1 | 14.7940 | 0.3201 | 23.3870 |
| Native B2 | 14.7181 | 0.3248 | 25.8354 |
| Graph A2 | 11.9810 | 15.7154 | 32.1783 |

Pooled step throughput rose from 11.8205 to 14.7560 positions/s (+24.83%). Both combines fell from 16.315 to 0.322 ms/position. Treat native as the next experimental baseline. Preserve the graph control. Full logit file writes vary substantially and are outside step timing. The two native TOKEN series including those writes and argmax yield 10.80 positions/s. Neither metric measures free generation.

Next isolate MoE (31.56 of 67.77 ms/position, including 122.7 MiB of uploads per position with transfer time still unknown). Separate cache misses, routed kernels, shared work and synchronization. Compare against identical routes before choosing CPU offload. GDN takes 13.09 ms and both HC mixers together take 9.00 ms. Retaining residuals on device can help mixer boundaries but the two combines alone now cost less than 0.5% of the step.

### Opt-in MoE timing on SM75

Use the Qwen4 checkout that contains the previous 128-ID reference. Allow about 610 MiB for logits plus build space.

```bash
cd /mnt/data/sda1/mini-strata-work/mini-strata-qwen4
MODEL=/mnt/data/sda1/models/Qwen4-35B-A3B-IQ2_M.gguf
bash tools/qwen4_profile_cuda_router.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 1024 moe
```

The first pass verifies native combines against GGML. All four measured passes use native combines and the parallel router. A runs without CUDA timing events. B records stream intervals. Order is A B B A. The probe checks the 40,960 selected expert IDs in order against the first pass. The summary checks the cache totals, input IDs, interval counts and all five logit files. Use control_pos_s for fixed-input throughput. time_overhead_pct is the relative increase in step time from A to B, including run variability.

The summary gives milliseconds per input position averaged over both B runs and each run separately. Pack covers the routed input. Upload covers all three weight copies on each miss. Hit and miss cover expert compute after placement. Shared includes its scalar gate. Merge combines the outputs. CUDA events run on stream 0 and are read after the existing blocking output copy. Intervals can include idle gaps while the CPU submits work. They are not pure kernel or DMA times.

Host measurements overlap stream intervals. Upload API time can include host staging. Route and result reads include waiting for preceding work as well as copying. Collect measures event retrieval. Do not add these host measurements to the GPU totals. Compare A and B step times before interpreting small differences. No CPU expert offload or cache policy changes are enabled. See the first paired measurement below.

#### SM75 MoE result — 2026-12-21

User run `cuda-moe-profile.tpDwaF` on 8028f0e7c, GTX 1650 SUPER, IQ2_M, 1024 MiB cache, 128 fixed IDs. Controls reached 15.0617 and 14.9799 positions/s, pooled 15.0207 (66.575 ms/position). Instrumented passes reached 14.6801 and 14.5874, pooled 14.6336 (+2.65% elapsed time). MoE averaged 30.822 ms in controls and 32.657 ms with events. The harness reports matching ordered routes, 10,240 exact residual checks and byte-identical full logits across all five passes. Top-1 against llama.cpp remains 114/128.

| Stream interval | ms/position with events | Average per routed expert in that group |
|---|---:|---:|
| Upload on miss | 12.039 | 101.0 µs |
| Compute on hit | 8.446 | 42.1 µs |
| Compute after upload | 5.360 | 45.0 µs |
| Shared expert | 2.662 | — |
| Pack and merge | 0.430 | — |

25,709 hits and 15,251 misses give 119.15 misses/position and 122.700 MiB uploaded/position. Host upload calls took 16.869 ms/position, route reads 1.337 and result reads 5.989. These overlap stream intervals. The 146 µs combined miss interval is a comparison point for a CPU experiment, subject to event overhead and host gaps.

Next compare CPU work on misses against GPU hits on the same recorded routes. Start with a shadow run that retains the GPU output, checks each CPU expert against it and measures worker dispatch, packing, transfer of result rows and wait time per layer. Separate promotion from execution so that skipping an upload does not silently change subsequent cache hits. Keep an all-GPU control. At 22 positions/s the step budget is 45.45 ms, a reduction of 21.12 ms. Even the measured upload plus miss compute intervals total only 17.40 ms. Also profile GDN (13.08 ms in controls) and batched expert kernels before projecting a sustained rate.

### CPU miss shadow experiment

Run in the Qwen4 checkout with the same model, reference and cache. Reserve about 610 MiB for five logit files plus build space.

```bash
cd /mnt/data/sda1/mini-strata-work/mini-strata-qwen4
MODEL=/mnt/data/sda1/models/Qwen4-35B-A3B-IQ2_M.gguf
STRATA_Q4_SHADOW_WORKERS=5 bash tools/qwen4_profile_cuda_router.sh "$MODEL" /mnt/data/sda1/llama.cpp2 benchmarks/qwen4/text128.I2miJt 1024 shadow
```

The verification pass records a mask of the actual misses for each of the 5120 layer visits. Controls and shadow passes check each mask against the live cache and compare all ordered route IDs. Only the two B passes create a persistent CPU pool (1–8 workers, default 5). Each CPU job handles one missed expert with the original quantized matrices, GGML CPU dots and the layer clamp. Jobs start before the GPU finish call. All GPU uploads, expert calculations, cache updates and ordered reductions remain enabled.

The diagnostic reads back the eight unweighted GPU rows after finish, checks every missed row against the corresponding CPU result and reports exact row count, maximum absolute error, worst coordinate and RMSE. The additional CPU result upload goes to separate scratch. It measures a blocking packed copy without placement or reduction. CPU results never enter the logits. Full logit equality tests that the diagnostic preserved the GPU computation. It does not certify CPU equivalence.

| Summary metric | Interpretation in ms per fixed position |
|---|---|
| cpu | Sum of layer wall times from dispatch start to last worker completion, including input copy and packing |
| dispatch | Submission time included in cpu |
| tail | Worker time extending past the full GPU finish call |
| join | Observed host wait including wakeup, overlaps tail |
| read | Diagnostic download of all eight GPU rows on layers with misses |
| upload | Separate synchronized upload of compact CPU result rows |

A short tail against the full GPU workload cannot predict overlap against hits alone. Use control_pos_s for throughput. Compare CPU time, numerical errors and result upload before testing actual substitution. The diagnostic B passes deliberately duplicate work. Real SM75 and Ryzen measurements pending.

## Gate 4 — server and coding reliability
- API smoke, exact long tool payload round-trip (streamed and nonstreamed), repeated tool calls with reuse off/on, clean reset, compaction, identical llama.cpp comparator.
- Require syntax checks and completion on a small coding task and a larger original falling-block puzzle; record total generated tokens, retries, tool result and end-to-end time as well as tok/s.

## Deferred Ornith V6 regression (not fixed by this branch)
Observed on the 1650 SUPER during OpenCode qualification: simple pelican task completed in 160 s at 33.5 tok/s, but a larger single-file coding task repeatedly rewrote invalid/incomplete JS. The supplied engine excerpt recorded six completed requests with 315, 204, 5081, 5319, 10011 and 3464 generated tokens, all with engine stop status. The sixth had zero reused prompt tokens; thus it is not justified to attribute the failure solely to the prefix cache. The user aborted the longer session after further attempts and compaction. The file ended with an unclosed JavaScript IIFE and missing game logic. The 4096 limit was increased to 16384 before this trial. Root cause unresolved: distinguish model behavior, tokenization/template, numerical drift, streaming tool serialization, prefix state and agent loop. Keep status RC; don't present this benchmark as a successful functional qualification.

## Roadmap
- [x] Separate development branch and metadata inventory tool.
- [x] Real IQ2_M header/byte audit on reference PC (no structural issues).
- [x] Exact layer and PLE structural reconciliation; real intake inventory.
- [x] Inspect matching reference source for fused tensor semantics and tokenizer.
- [x] Isolated CPU PLE hash implementation and vector tests.
- [x] Real Qwen4 tokenizer ID parity against llama-tokenize (22/22 tested cases).
- [x] Standalone native resident-weight allocation probe and CPU self-test.
- [x] Real SM75 resident memory load, transfer and snapshot footprint (warm page cache).
- [ ] Cold-start and sustained no-page-in qualification.
- [x] Native CPU raw embedding gather and synthetic tests.
- [x] Real GGML raw embedding parity (36,864 float values, zero difference).
- [x] CPU HC mix/combine and final mixer implementation, synthetic tests.
- [x] Real HC F32 graph parity on sampled trunk and head weights.
- [x] Native CPU GDN recurrent core and synthetic tests.
- [ ] Real GDN recurrent-core parity across chunk boundaries.
- [x] Native CUDA GDN input/output projection dots (Q4_K, Q5_K, Q6_K, Q8_0 and F32), nine sampled matrices with CPU activation packing.
- [x] Native CUDA Q8 activation packing, exact encoded blocks and projection parity on six sampled quantized matrices.
- [ ] Integrated CUDA GDN chain (HC mixed input to projected attention output), 128-token teacher-forced gate.
- [ ] Integrate resident weight ownership with forward engine.
- [x] Three-token CPU diagnostic: full logits bit-exact against llama.cpp, all 120 residual comparisons numerically exact.
- [x] Strict 32-token CPU reference gate: bit-exact logits and 1,280/1,280 residual tensors after PLE rounding correction.
- [x] 128-token real-text prefix CPU reference gate: 31,784,960 logits and 5,120/5,120 residual tensors bit-exact.
- [x] Native CUDA GDN recurrent core on three sampled layers, 128 real trace positions, tolerance and reset/replay passed.
- [x] Native CUDA GDN full state path (convolution and input preparation included), three sampled layers, 128 real trace positions.
- [x] Native CUDA IQ2_S/IQ3_S/IQ4_XS isolated expert projection parity (108 matrices).
- [x] SM75 integrated expert/cache fixed-token diagnostic, staged/cache logits exact; further performance and quality qualification pending.
- [x] Short free-running greedy continuation CPU vs staged/cached GPU (64 IDs, exact staged/cache outputs, GPU quality still diagnostic).
- [ ] Align first free-running CPU/GPU divergence and qualify chat templates / EOS.
- [ ] Long-context and reusable state qualification.
- [ ] OpenAI API and OpenCode integration.
- [ ] Release decision after reproducible quality and performance tests.



