### Checklist

- [x] If this is not a feature request but a general question, please start a discussion at https://github.com/sgl-project/sglang/discussions. Otherwise, it will be closed.
- [x] Please use English. Otherwise, it will be closed.

### Motivation

In SGLang today, a speculative drafter either reads a short window of the context, or keeps the whole context as draft KV on the GPU. At long context the first loses acceptance, and the second takes GPU memory that the target's KV pool needs.

**Drafter acceptance falls with context.** Native DFlash2 (2K sliding window) at 256K tokens, relative to short context (paper, Figure 3):

| Target | RULER (vs 2K) | MRCR (vs 8K) |
|---|---:|---:|
| Qwen3.8-27B | 38% lower | 36% lower |
| Qwen4-35B-A3B | 37% lower | 43% lower |
| Qwen3.8-Flash-Next | 30% lower | 33% lower |
| Inkling-2-Mini | 24% lower | 15% lower |
| GLM-5.3-Flash | 20% lower | 33% lower |

<img src="https://raw.githubusercontent.com/yahya010/sglang/35f63488b614532e8e3fc091ed07c65b33e38944/hidraft_bench/upstream/figures/fig3_acceptance.png" width="900" alt="DFlash2 acceptance length vs context length on RULER and MRCR for five targets, native vs with target-guided selection">

*DFlash2 acceptance length across context lengths. Blue: native 2K window; orange: target-guided page selection within the same 2K budget (this RFC). From [arXiv:2612.14420](https://arxiv.org/abs/2612.14420), Figure 3.*

**Before and after this RFC.** One speculative step in SGLang:

<img src="https://raw.githubusercontent.com/yahya010/sglang/f2b6cbe4c8b23b679035b430251f8f186238fad1/hidraft_bench/upstream/figures/before_after.png" width="900" alt="One SGLang speculative step today and with --enable-hidraft: the target verify pass also scores 64-token pages, selected pages are fetched from pinned host DRAM, and the draft reads the newest 512 tokens plus the selected far pages">

What changes for each drafter SGLang serves (numbers from the paper):

| Drafter | Today: what the draft reads, GPU draft KV | With `--enable-hidraft` | Paper result |
|---|---|---|---|
| **DFlash2** (sliding window) | newest 2K tokens; bounded ring (default since #56848) | newest 512 tokens + target-selected far pages, same 2K budget; same ring + a small GPU stage | decode speedup over the target 2.82× → 4.04× (mean of four targets); Qwen3.8-27B 3.44× → 5.72× |
| **DSpark** (full attention) | whole context; full-length pool, 40 GiB for eight 256K-token Qwen3.8-27B requests | same 2K budget; bounded ring + pinned host DRAM, draft KV on GPU no longer grows with context | 45% faster than full attention at 256K (Qwen3.8-Flash-Next); acceptance held at 5.43 vs 4.03 for full attention |
| **Built-in MTP heads** | whole context; resident pool that grows with context | same 2K budget | decode speedup over the target 2.17× → 2.58× vs a 2K window (mean of three targets) |

**What stays the same:**
- HiDraft is off unless `--enable-hidraft` is set.
- Target verification is untouched, so outputs are lossless.
- Prompts within the budget read exactly what they read today.
- EAGLE-3 chain drafting is supported but not a target of this RFC.

### Proposal

A self-contained speculative-decoding subsystem, enabled with two flags. They follow the `--enable-hisparse` / `--hisparse-config` convention:

```bash
--enable-hidraft                      # defaults: budget = drafter's native window (or 2047), recent 512, auto-sized host tier
--enable-hidraft --hidraft-config '{"budget": 2047, "recent": 512, "host_memory_gb": 0, "prefix_cache": true}'   # JSON or a path to a JSON file
```

It is opt-in and inert when off: all code lives in `kernels/ops/speculative/hidraft/` and `srt/speculative/hidraft/`, and no model files change.

#### Components

1. **Target page scorer** (`TargetPageScorer`). It hooks one target `RadixAttention` (the middle full-attention layer, auto-discovered). It keeps a small ring of recent target queries per request and computes exact per-page attention mass with a Triton scan, then selects the top pages within the far budget. It runs on a side CUDA stream inside the captured verify graph, overlapped with the remaining target layers, and is joined at the logits processor. Requests at or below the budget skip scoring entirely. With TP, it reduces over symmetric memory with an `all_reduce` fallback.
2. **Hierarchical draft KV** (`DraftPageTier`, for ring drafters DFlash/DFlash2/DSpark):
   - **The ring:** a bounded paged draft KV ring on the GPU, built on the existing `DFlashDraftKVRing` and extended to full-attention drafts and DSpark.
   - **Host pool:** pinned, ref-counted 64-token pages, auto-sized to the target's KV capacity. Short requests never touch host memory or PCIe (lazy spill).
   - **GPU stage cache:** a shared LRU cache that a persistent gather kernel fills while verification runs.
   - **Draft prefix cache:** finished requests' pages stay in the host pool keyed by token prefix, so a radix-cache prefix hit restores the draft's context instead of starting it empty.
3. **Draft attention** (`HiDraftController`). It hooks the draft `RadixAttention` calls:
   - **MHA/GQA drafters:** one Triton kernel, `hidraft_attend`, over far pages + local window + draft block (causal or block, optional RoPE re-rotation for short-trained drafters, FP8 KV with scales).
   - **Sparse-index drafters (QSA/DSA MTP):** the selection becomes the drafter's `topk_indices`, and the native sparse kernel is unchanged.

#### Changes to existing files (+429 / −33 lines over 13 files)

- `RadixAttention`, `LogitsProcessor`, `ModelRunner`: optional hook attributes, `None` when HiDraft is off.
- `DFlashDraftKVRing`: a `restore_floors` hook, and full-attention drafts allowed when HiDraft backs the ring.
- DFlash / DSpark / EAGLE / MultiLayerEagle workers: attach the controller; DSpark gets ring wiring.
- `arg_groups/speculative_hook.py`: `_resolve_hidraft`, plus ring resolution when HiDraft is on.
- **Fails fast on unsupported setups:** PP > 1, DP attention, PD disaggregation, DCP / attention CP, `--enable-hisparse`, and EAGLE tree drafting (`--speculative-eagle-topk > 1`).

### Relation to existing SGLang features

- **DFlash draft KV ring (#56848).** HiDraft reuses it. On its own the ring serves sliding-window DFlash drafts. HiDraft adds full-attention DFlash and DSpark drafts (made safe by the host tier) and fills the ring's far budget with target-selected pages.
- **HiSparse.** It's complementary rather than overlapping:
  - HiSparse tiers the **target's** KV, selected by the target's own sparse indexer (DSA/MLA, MiniMax sparse).
  - HiDraft tiers the **draft's** KV, selected by the target's attention for a different model.
  - Today the two can't run together: HiDraft's scorer scans the target keys on GPU, while HiSparse keeps most target KV on host. The combination is rejected at launch.
  - The natural integration is to take HiDraft's page selection straight from the target's native indexer (HiSparse / DSA / QSA top-k) on sparse-attention targets. That removes the scan and is likely better. We propose it as a follow-up and would like the HiSparse owners' view (question 2 below).
  - Both have a pinned host page pool plus a GPU staging cache. We kept them separate rather than generalizing HiSparse's DSA/MLA pools pre-emptively, but could share them if maintainers prefer.
- **HiCache.** Compatible: the draft prefix cache is sized against HiCache's host pool.
- **EAGLE-3.** Chain drafting is supported; it isn't a target of this RFC.

### Results

From [arXiv:2612.14420](https://arxiv.org/abs/2612.14420), implemented in SGLang. Contexts go up to 256K tokens. Speedups are decode speed over the target alone at batch size 1, with greedy, lossless verification.

<img src="https://raw.githubusercontent.com/yahya010/sglang/473d4568a8e3758f356e432cf2a7a8f5c512a779/hidraft_bench/upstream/figures/paper_speedup.png" width="720" alt="Mean decode speedup over the target alone: DFlash2 2.82x to 4.04x, DSpark 2.35x to 3.26x, MTP head 2.17x to 2.58x, 2K sliding window vs HiDraft">

*Mean decode speedup over the target alone, 2K sliding window vs HiDraft with the same 2K budget. Eight datasets: RULER, RULER v2, MRCR, CodeSpan, LongProc, AgentLongBench, Open-SWE-Traces, SPEED-Bench. Paper, Table 1.*

| Target | MTP head | DSpark | DFlash2 |
|---|---|---|---|
| Qwen3.8-27B | 2.43× → 2.92× | 3.32× → 4.76× | 3.44× → 5.72× |
| Qwen3.8-Flash-Next | 2.21× → 2.57× | 2.22× → 3.52× | 2.94× → 3.88× |
| GLM-5.3-Flash | 1.87× → 2.26× | 2.10× → 2.26× | 2.69× → 3.42× |
| Inkling-2-Mini | — | 1.74× → 2.49× | 2.21× → 3.12× |

**Long-context workloads gain most.** On retrieval and aggregation (RULER v2, MRCR, AgentLongBench), DFlash2 on Qwen3.8-27B goes from 3.01×–3.34× to 6.22×–7.90× over the target. Shorter-horizon SPEED-Bench tasks gain modestly, because their relevant context is already inside the 2K window.

**Full-attention drafters.** On Qwen3.8-Flash-Next, DSpark's acceptance length falls from 5.39 to 4.03 by 256K with full attention. With HiDraft it holds at 5.43 through 256K, decoding 18% faster than full attention at 64K and 45% faster at 256K, while its GPU draft KV stops growing with context.

**Serving** (Qwen3.8-Flash-Next + DFlash2):
- 2.3× the throughput of the 2K window.
- 2.2× more concurrent requests than GPU-resident selection, which runs out of memory past 18 requests on LongProc.
- Step latency stays close to the window's: 41.8 ms vs 39.1 ms at 32 concurrent requests.

### PR plan

Stacked PRs. Each builds on the one before it; review one commit at a time:

| # | PR | Contents |
|---|---|---|
| 1 | **[Feat] speculative/hidraft: Add target page-scoring and sparse draft attention kernels** | Triton kernels + reference tests; no wiring |
| 2 | **[Feat] speculative/hidraft: Add target-guided sparse draft attention** | Scorer, controller, CLI, hooks; DFlash/DFlash2/DSpark/MTP over the resident draft KV pool; docs; end-to-end parity test |
| 3 | **[Feat] speculative/hidraft: Tier draft KV in a bounded GPU ring and pinned host memory** | Bounded ring for full-attention drafts and DSpark, pinned host tier, stage cache, draft prefix cache |
| 4 | **[Feat] speculative/hidraft: Support sparse-index (QSA/DSA) MTP drafts** | Target-guided `topk_indices` for QSA/DSA MTP heads; easy to drop if reviewers prefer |

### Questions for maintainers

1. **Naming and flags:** is `--enable-hidraft` / `--hidraft-config` acceptable, or should this live under `--speculative-*`?
2. **HiSparse:** should the follow-up take HiDraft's selection from the target's sparse indexer on DSA/QSA targets, and should the host page pool and staging cache eventually be shared with HiSparse?
3. **Hook placement:** are optional `_hidraft_*` hook attributes on `RadixAttention` / `LogitsProcessor` acceptable to avoid per-model edits, or is a registration mechanism preferred? The verify-side join must sit inside the captured target graph, which is why it hooks the logits processor.
4. **Ring naming:** the DFlash draft KV ring now serves DSpark and full-attention drafts too. Rename it to a generic draft KV ring?
5. **Scope:** keep the sparse-index (QSA/DSA MTP) mode in the first stack, or defer it?

### Related resources

- Paper: Po-Shen Chen, Brian J Chan, Chi-Chih Chang, Yahya Emara, Hen-Hsen Huang, Mohamed Abdelfattah, Kai-Chiang Wu. *HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV.* arXiv:2612.14420, 2026. https://arxiv.org/abs/2612.14420
- Code: https://github.com/sharar-project/HiDraft
- Related SGLang features: DFlash draft KV ring (#56848), HiSparse, HiCache.




