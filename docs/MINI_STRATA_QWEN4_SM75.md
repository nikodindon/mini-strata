# Qwen4 35B-A3B on SM75 — development track

**Status: bring-up, no Qwen4 inference qualified.** This branch starts from Ornith V6 RC (295cb41dc12659780cad93565e504d1988d3d893). The existing `experimental/hybrid-kv` branch is preserved. No Q36 guard is bypassed and no assumption is made that a Qwen4 name implies the existing `qwen4exp` (Flash-Next) layout.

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

## Gate 1 — eager memory ownership
- Compute a ledger from actual quantized tensor bytes: dense GPU weights, host experts, GPU expert cache, CPU/GPU scratch, stage buffers and context state. Track available RAM as well as VRAM, with explicit reserves. Do not copy a 24 GiB resident file into a second 24 GiB allocation.
- One canonical host copy of CPU-resident quantized weights, loaded sequentially. Use bounded I/O buffers; release temporary copies. Pin only bounded staging buffers first, not all host weights unless measured feasible. Fail before allocation if budget is insufficient; report precise quantities.
- The target is analogous to disabling lazy loading, not necessarily disabling mmap: if using mmap, demonstrate residency and absence of weight page-ins during measured requests. If using eager read, avoid keeping an additional full file copy in process memory. Measure RSS/PSS, swap, major faults and disk reads before/after warmup. No cache-drop commands or privileged tuning required.
- Start at 2K–4K context, native weights intact, no MTP, no experimental reuse or Turbo3 until baseline is correct.

## Gate 2 — numerical reference
- Use llama.cpp with the identical GGUF, tokenizer, template and deterministic forced tokens / sampling. Save token IDs and full logits where supported; record build revision, quant and parameters.
- Test each actual quant type against the reference dequantization and CPU dot product, then SM75 DP4A kernels. Compare layout, attention / recurrent state (if relevant), router top-k and logits; compare prefill vs decode and chunk partitions.
- Validate a cold run and repeated reset/continuation. Do not declare parity from text resemblance alone.

## Gate 3 — optimization
- Measure prefill and decode at short contexts with stable resident footprint. Test expert cache placement, native CPU experts and GPU DP4A, then bounded staging and phase-aware reclaim only when correctness holds.
- Enable longer contexts and hybrid KV one change at a time; include real RAM/VRAM telemetry. Reuse earlier Q36 techniques only after testing their applicability to this architecture.

## Gate 4 — server and coding reliability
- API smoke, exact long tool payload round-trip (streamed and nonstreamed), repeated tool calls with reuse off/on, clean reset, compaction, identical llama.cpp comparator.
- Require syntax checks and completion on a small coding task and a larger original falling-block puzzle; record total generated tokens, retries, tool result and end-to-end time as well as tok/s.

## Deferred Ornith V6 regression (not fixed by this branch)
Observed on the 1650 SUPER during OpenCode qualification: simple pelican task completed in 160 s at 33.5 tok/s, but a larger single-file coding task repeatedly rewrote invalid/incomplete JS. The supplied engine excerpt recorded six completed requests with 315, 204, 5081, 5319, 10011 and 3464 generated tokens, all with engine stop status. The sixth had zero reused prompt tokens; thus it is not justified to attribute the failure solely to the prefix cache. The user aborted the longer session after further attempts and compaction. The file ended with an unclosed JavaScript IIFE and missing game logic. The 4096 limit was increased to 16384 before this trial. Root cause unresolved: distinguish model behavior, tokenization/template, numerical drift, streaming tool serialization, prefix state and agent loop. Keep status RC; don't present this benchmark as a successful functional qualification.

## Roadmap
- [x] Separate development branch and metadata inventory tool.
- [ ] Real IQ2_M architecture/layout audit on reference PC.
- [ ] Resident memory loader and measured cold-start budget.
- [ ] Correct short-context inference vs llama.cpp.
- [ ] SM75 expert/cache optimization.
- [ ] Long-context and reusable state qualification.
- [ ] OpenAI API and OpenCode integration.
- [ ] Release decision after reproducible quality and performance tests.
