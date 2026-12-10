> Part 3 of 4 of the HiDraft stack, RFC: RFC_LINK. Draft until the RFC is discussed.
> Stack: #PR1 → #PR2 → **#PR3 (this)** → #PR4. Review only this PR's commit: https://github.com/yahya010/sglang/compare/hidraft/stack-2-runtime...hidraft/stack-3-tier

## Motivation

Full-attention drafters (DSpark, full-attention DFlash) keep a full-length draft KV on the GPU: 35.1 GB for Qwen3.8-27B + DSpark at 128K context on B200. Their draft attention also grows with context. HiDraft only ever reads a bounded set of positions per request: the recent window plus the selected far pages. So only those need to be on the GPU. This PR adds the **hierarchical draft KV**:
- a bounded GPU ring;
- every draft page in pinned host DRAM;
- selected pages fetched into a GPU stage cache while verification runs;
- a draft prefix cache so radix-cache prefix hits keep the draft's context.

## Modifications

- **`kernels/ops/speculative/hidraft/pages.py`:**
  - the pinned host page pool, with a UVA view;
  - lazy ring→host spill, and graph-safe mirroring of freshly written ring rows to host;
  - host→ring refill;
  - the GPU stage cache: an LRU plan kernel plus a persistent gather kernel.
- **`srt/speculative/hidraft/tier.py`, `DraftPageTier`:**
  - Ref-counted 64-token host pages. Each request owns a contiguous range, so allocation is O(new pages) per step.
  - Short requests never touch host memory or PCIe; pages spill lazily when a request first crosses the budget.
  - The **draft prefix cache:** a finished request's pages stay in the pool keyed by token prefix, with the partial last page as a leaf. A prefix hit maps them back (copying the partial page) and refills the ring. Idle pages are evicted LRU under memory pressure.
  - Saturation is lossless: the request falls back to the native window, with a one-time warning.
- **Config keys:** `offload` (default on), `host_memory_gb` (0 = auto: the target KV capacity + 25%, capped at a quarter of host RAM per rank and sized against HiCache's host pool when HiCache is on), `stage_slots`, `stage_memory_mb` (default room for 64 concurrent long requests), `spill_margin`, `prefix_cache`.
- **`dflash_draft_ring.py`:**
  - The ring can serve full-attention drafts when HiDraft backs it with the host tier (`allow_full_attention`).
  - The ring window comes from the HiDraft budget.
  - A `restore_floors` hook lets HiDraft lower a fresh request's floor after restoring its cached prefix.
- **`speculative_hook.py`:**
  - HiDraft with offload turns the ring on for DFlash/DFlash2 and DSpark.
  - DSpark gets a ring-capable draft attention backend (`fa4` on sm100, `fa3` on sm90).
  - A warning names the fix when the ring isn't available.
- **DSpark ring wiring:** `dspark_kv_inject.py`, `dspark_verify.py`, `dspark_worker_v2.py`.
- **DFlash worker tier hooks:** prefill/decode page allocation and ring→host mirroring.

## Accuracy Tests

- `test/registered/unit/spec/test_hidraft.py` + kernels: 35 tests. New tests cover:
  - lazy spill and graceful pool saturation;
  - ring→host copies with partial commits;
  - the radix floor (`min_pos > 0`);
  - O(new pages) allocation and reclaim of finished requests;
  - prefix-cache retire/restore with a byte-exact ring refill, a miss on a different prefix, a sub-page prefix, and LRU eviction;
  - the ring-fallback warning.
- The end-to-end test `test/registered/spec/dflash/test_hidraft.py` passes 2/2 with the ring and host tier on (at #PR4).
- `test/registered/unit/spec/test_dflash_draft_kv_ring.py`: 20/20.

## Speed Tests and Profiling

B200 (183 GB), Qwen3.8-27B-NVFP4, `--context-length 131072 --mem-fraction-static 0.85`, greedy, native vs HiDraft:

| | DSpark | full-attention DFlash (Qwen3-8B) |
|---|---|---|
| Draft KV on GPU | 35.1 → 1.9 GB | 16.3 → 2.0 GB |
| Target KV tokens | 1.84M → 2.92M (+59%) | 0.85M → 0.96M (+12%) |
| Concurrent 32K requests at equal memory | 39 → 59 | — |
| Draft step @32K, batch 8 | 2.04 → 1.16 ms (flat with context; up to 4.1× cheaper at 128K) | — |

**Sliding-window DFlash2:** native already uses the bounded ring (#56848), so memory and capacity are equal. HiDraft costs about 1 GB of GPU staging and pinned host RAM, and its gain is acceptance (see #PR2).

**Prefix hits** (H100, Qwen3-8B): without the draft prefix cache, a repeated prompt or a multi-turn follow-up started the draft with no context. With it:
- DFlash 5.9K repeat: τ 2.70 → 3.35 (native 2.78);
- DFlash multi-turn: τ 2.44 → 4.06 (native 3.37);
- DSpark 5.9K repeat: τ 2.96 → 3.85 (native 3.80).

**Overhead:**
- Pinned host memory: about the target KV capacity × the draft's per-token KV size, + 25% (21 GiB for 27B DFlash2 at 64K on H100, pinned in about 4 s at startup).
- GPU staging: about 60 MiB per concurrent long request.

## Checklist

- [x] Format your code according to the [Format code with pre-commit](https://docs.sglang.io/developer_guide/contribution_guide.html#format-code-with-pre-commit).
- [x] Add unit tests according to the [Run and add unit tests](https://docs.sglang.io/developer_guide/contribution_guide.html#run-and-add-unit-tests).
- [x] Update documentation according to [Write documentations](https://docs.sglang.io/developer_guide/contribution_guide.html#write-documentations).
- [x] Provide accuracy and speed benchmark results according to [Test the accuracy](https://docs.sglang.io/developer_guide/contribution_guide.html#test-the-accuracy) and [Benchmark the speed](https://docs.sglang.io/developer_guide/contribution_guide.html#benchmark-the-speed).
- [x] Follow the SGLang code style [guidance](https://docs.sglang.io/developer_guide/contribution_guide.html#code-style-guidance).
