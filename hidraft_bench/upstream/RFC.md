### Checklist

- [x] If this is not a feature request but a general question, please start a discussion at https://github.com/sgl-project/sglang/discussions. Otherwise, it will be closed.
- [x] Please use English. Otherwise, it will be closed.

### Motivation

Long-context speculative decoding forces a choice on the drafter: read everything and pay for it in GPU memory and draft time, or read a short window and lose acceptance. HiDraft lets the drafter read a window-sized budget of the right context: its newest tokens plus the far pages the target is attending to.

<img src="https://raw.githubusercontent.com/yahya010/sglang/35f63488b614532e8e3fc091ed07c65b33e38944/hidraft_bench/upstream/figures/fig1_concept.png" width="560" alt="What a drafter reads: full attention reads every page, a sliding window reads the newest pages, HiDraft reads the newest pages plus the pages the target attends to">

*What a drafter reads to draft the next tokens (one cell = a 64-token page; counts illustrative). Paper, Figure 1.*

| Drafter | Reads | GPU draft KV | Draft time | Acceptance at long context |
|---|---|---|---|---|
| **Full attention** (DSpark, full-attention DFlash, MTP heads) | whole context | grows with context: 40 GiB for 8 × 256K Qwen3.8-27B requests with DSpark, 64× its 4K footprint | grows: 2.22× longer at 256K than at 4K | kept |
| **Sliding window** (DFlash2; SGLang's default draft KV ring since #56848) | newest 2K tokens | fixed: 0.31 GiB | fixed: 1.05× at 256K | **falls 20–38% on RULER and 15–43% on MRCR by 256K** |
| **HiDraft** | newest 512 tokens + target-selected far pages, same 2K budget | bounded GPU ring; all pages in pinned host DRAM | about the window's | stays near the short-context level |

Acceptance length of native DFlash2 (2K window) at 256K, relative to short context:

| Target | RULER (vs 2K) | MRCR (vs 8K) |
|---|---:|---:|
| Qwen3.8-27B | −38% | −36% |
| Qwen4-35B-A3B | −37% | −43% |
| Qwen3.8-Flash-Next | −30% | −33% |
| Inkling-2-Mini | −24% | −15% |
| GLM-5.3-Flash | −20% | −33% |

<img src="https://raw.githubusercontent.com/yahya010/sglang/35f63488b614532e8e3fc091ed07c65b33e38944/hidraft_bench/upstream/figures/fig3_acceptance.png" width="900" alt="DFlash2 acceptance length vs context length on RULER and MRCR for five targets, native vs with target-guided selection">

*DFlash2 acceptance length across context lengths. Blue: native 2K window; orange: target-guided selection within the same 2K budget. Paper, Figure 3.*

<details><summary>Cost of full-attention drafters (paper, Figure 2)</summary>

<img src="https://raw.githubusercontent.com/yahya010/sglang/35f63488b614532e8e3fc091ed07c65b33e38944/hidraft_bench/upstream/figures/fig2_cost.png" width="560" alt="Drafter KV on GPU and draft time per step vs context length for EAGLE-3, MTP, DSpark, DFlash2 and DFlash2 + HiDraft">

*Qwen3.8-27B, eight concurrent requests: (a) GPU drafter KV, (b) draft time per step. Full-attention drafters grow with context; DFlash2 and DFlash2 + HiDraft stay flat within the 2K budget.*

</details>

The method and evaluation are in [arXiv:2612.14420](https://arxiv.org/abs/2612.14420), over eleven drafter–target pairs, implemented in SGLang:
- up to 2.6× faster decoding than the sliding window;
- DFlash2's speedup over the target raised from 2.82× to 4.04×;
- DSpark 45% faster at 256K;
- 2.2× more concurrent requests than GPU-resident selection.

HiDraft is training-free and lossless: verification is untouched.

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
- **EAGLE-3.** Supported (chain drafting) but not recommended except for far-context tasks: −1% to −12% elsewhere on H100.

### Results

All runs use the real engine, with identical flags in native and HiDraft arms apart from `--enable-hidraft`. Decoding is greedy, RadixCache is on, with overlap scheduling and CUDA graphs. ± is the std over 3 runs.

**Losslessness:** byte-identical outputs to native on cold prompts for 27B DFlash2, DSpark and MTP, including RULER 64K at 150/150 per row. For 8B and Flash-Next, native output itself changes when only the draft changes; every HiDraft token is the target's argmax or a near-tie inside native's own variation.

NVIDIA B200, `--context-length 131072 --mem-fraction-static 0.85`:

| Target + drafter | Draft KV on GPU, native → HiDraft | Target KV tokens | SPEED-Bench short (11 categories): τ / decode Δ | SPEED-Bench 32K c1: τ / decode Δ | RULER 64K: τ / decode Δ per task | Draft step @32K bs8 |
|---|---|---|---|---|---|---|
| Qwen3.8-27B + DFlash2 | ring in both arms (0.67 GB, default since #56848); HiDraft adds ~1 GB staging | equal | 4.23 → 4.26 / +0.0 ± 0.6% | 3.67 → 4.13 / +12.7 ± 0.3% | 3.42 → 8.05 / +35% … +265% | 1.26 → 1.33 ms |
| Qwen3.8-27B + DSpark | 35.1 → 1.9 GB | 1.84M → 2.92M (+59%) | 3.85 → 3.80 / +0.9 ± 2.6% | 3.54 → 3.63 / +3.9 ± 0.4% | 5.29 → 5.38 / −4% … +26% | 2.04 → 1.16 ms |
| Qwen3.8-27B + MTP (built-in) | resident (unchanged) | unchanged | 2.88 → 2.87 / −1.1 ± 0.3% | 2.89 → 2.88 / −0.8 ± 0.3% | 3.68 → 3.67 / −1% … +3% | 1.96 → 1.62 ms |
| Qwen3.8-Flash-Next + DFlash2 (QSA) | ring in both arms by default (not re-measured on B200 since #56848) | equal (expected) | 2.78 → 2.79 / −0.4 ± 1.5% | 2.60 → 2.71 / +2.5 ± 1.5% | 3.21 → 3.64 / +3% … +39% | 0.77 → 0.78 ms |
| Qwen3.8-Flash-Next + MTP (QSA, sparse-index mode) | resident (unchanged) | unchanged | 2.84 → 2.83 / −0.8 ± 1.2% | 2.79 → 2.75 / −2.5 ± 0.8% | 3.69 → 3.64 / −15% … +5% | 1.98 → 1.97 ms |
| Qwen3-8B + DFlash (full attention) | 16.3 → 2.0 GB | 0.85M → 0.96M (+12%) | 3.11 → 3.12 / −1.0 ± 0.2% | 1.55 → 2.53 / +75.8% (n=1) | — (40K context) | — |

**DFlash2 against today's ring default** (current `main` + HiDraft, H100 80GB, Qwen3.8-27B-NVFP4, 64K context, byte-identical outputs in every cell):
- code editing over 16K / 32K of source: +82% / +89% decode (τ 4.27 → 7.82, 4.06 → 7.76);
- quoting from a 32K document: +18%;
- multi-turn: +6%;
- short prompts and story continuation: ±0% to +2%.

The B200 SPEED-Bench and RULER rows above for DFlash2 predate #56848, but the attention window is the same in both baselines, so τ and decode speed are unaffected; only the memory comparison changed.

**Concurrency:**
- 27B DSpark: 39 → 59 concurrent 32K requests at equal GPU memory.
- DFlash2: no capacity change. Sliding-window DFlash drafts already use the bounded ring by default (#56848), so HiDraft's DFlash2 gain is acceptance only.
- At 32K–64K on B200, decode is KV-bandwidth bound, so the extra capacity shows up as more concurrent requests and less queueing rather than higher aggregate tok/s (+1% to +3%).

**Draft step vs context:** native full-attention draft steps grow with context (27B DSpark batch 8: 1.25 ms at 4K → 4.76 ms at 128K); HiDraft's stays flat (about 1.16 ms), up to 4.1× cheaper.

**Overhead:**
- Verify-step scorer: +0.5% to +6.2% with overlap; prefill TTFT +2–8% at long context.
- Pinned host memory: about the target KV capacity × the draft's per-token KV size, plus 25%.
- GPU staging: about 60 MiB per concurrent long request on 27B.

**Known limits:**
- Flash-Next DFlash2 on short high-entropy prompts: −5.5%, because HiDraft's 512-token recent window is smaller than the drafter's 2K window; `recent` 1024–1536 recovers most of it.
- Beyond 64 concurrent long requests, the default stage pool falls back to the native window. It's configurable.

Full tables, H100 results, plots and reproduction scripts: https://github.com/yahya010/sglang/tree/hidraft-bench/hidraft_bench

### PR plan

Opened as stacked drafts. Each targets `main` and includes the PRs below it; review only the top commit (a compare link in each PR body shows just its diff):

| # | PR | Contents |
|---|---|---|
| 1 | #57143 **[Feat] speculative/hidraft: Add target page-scoring and sparse draft attention kernels** | Triton kernels + reference tests; no wiring |
| 2 | #57144 **[Feat] speculative/hidraft: Add target-guided sparse draft attention** | Scorer, controller, CLI, hooks; DFlash/DFlash2/DSpark/MTP over the resident draft KV pool; docs; end-to-end parity test |
| 3 | #57145 **[Feat] speculative/hidraft: Tier draft KV in a bounded GPU ring and pinned host memory** | Bounded ring for full-attention drafts and DSpark, pinned host tier, stage cache, draft prefix cache |
| 4 | #57146 **[Feat] speculative/hidraft: Support sparse-index (QSA/DSA) MTP drafts** | Target-guided `topk_indices`; neutral on Flash-Next MTP today, so it's easy to drop if reviewers prefer |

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

