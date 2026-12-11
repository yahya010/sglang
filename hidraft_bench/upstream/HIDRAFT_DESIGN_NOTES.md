# HiDraft in SGLang: the draft KV ring, HiCache, HiSparse, and how to implement it

*Internal design notes, December 2026. Code references are to `sgl-project/sglang` `main` as of Dec 10, 2026.*

## TL;DR

- **Draft KV** is the attention cache of the speculative **drafter** model, separate from the target model's KV.
- SGLang stores draft KV in one of two ways today:
  - **Full-length draft pool:** one draft KV entry per token, for the whole context. Used by DSpark, MTP heads and full-attention DFlash.
  - **Draft KV ring:** a small fixed buffer per request that keeps only the newest ~2K tokens. Used by sliding-window DFlash drafts such as DFlash2, and **on by default since PR #56848 (Dec 10, 2026)**.
- **The ring and HiDraft conflict.** The ring throws away exactly the far context HiDraft wants the drafter to read. So HiDraft either turns the ring off and keeps the full pool on GPU (**phase 1, no offload**), or keeps the ring and stores far pages somewhere else, fetching the selected ones each step (**offload, later**).
- **HiCache** caches prefixes across requests (GPU, then host, then storage). It can already back up a full-length draft pool ("sidecar"), but does nothing for a ring.
- **HiSparse** offloads the **target's** KV for sparse-attention models only, and requires the radix cache to be off. Its owners are moving its storage onto HiCache (#35488, #49326).
- **Recommendation:**
  - Ship HiDraft for DFlash2 with **no offload** first. It reuses the full draft pool, so radix cache and HiCache work through existing code.
  - Then ask maintainers to decide the offload design, likely **HiCache-backed**, together with the HiSparse/HiCache owners.

<img src="https://raw.githubusercontent.com/yahya010/sglang/f2b6cbe4c8b23b679035b430251f8f186238fad1/hidraft_bench/upstream/figures/ring_modes.png" width="900" alt="Draft KV modes: full-length pool reads everything; the ring keeps only the newest pages; HiDraft phase 1 keeps the full pool and reads newest plus selected pages; HiDraft with offload keeps a GPU ring and every page in host memory">

*What each mode keeps and what the drafter reads (one cell = a 64-token page; illustrative).*

---

## 1. Draft KV in SGLang today

A speculative drafter is a small model. Like any model it attends over a KV cache, built here from the target's hidden states (DFlash, DSpark) or from its own layers (MTP heads). SGLang stores it in one of two ways.

### 1a. Full-length draft pool (no ring)

- One draft KV entry for every token of every request, for the whole context.
- The draft pool **shares the target's token slot IDs**: the draft KV for a token sits at the same slot as the target KV for that token. Two consequences:
  - **Radix prefix hits reuse draft KV for free.** A cached prefix's slots still hold its draft KV.
  - **HiCache can back the draft pool up to host memory** alongside the target ("sidecar" mode), and restore it on a host-tier hit.
- **Cost:** memory grows with total context. Examples:
  - Qwen3.8-27B + DFlash2 at 64K context, H100: 10.7 GB of draft KV; the target's KV holds 563K tokens.
  - Qwen3.8-27B + DSpark at 128K, B200: 35.1 GB.
- **Used by:** DSpark, built-in MTP heads, full-attention DFlash, and sliding-window DFlash2 before #56848.

### 1b. Draft KV ring (`DFlashDraftKVRing`)

- **What it is:** a fixed block of rows per request in the draft pool, sized to the draft's sliding window plus one draft block (paged for MHA drafts). It lives in `python/sglang/srt/speculative/dflash_draft_ring.py`.
- **How it works:** position `p` lands at row `(p − floor) mod rows_per_req`, so new tokens overwrite the oldest ones. This is fine for a sliding-window draft, which only ever reads its last ~2K tokens.
- **Status:** it's in SGLang now, and **on by default since #56848** (`SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1`).
- **Conditions:** it's used only when every draft layer is sliding-window and the draft attention backend can read a ring (`fa3`, `fa4`, `trtllm_mha`). It's not used with DP attention, context parallelism, or `--speculative-draft-window-size`.
- **Benefit:** draft memory stops growing with context. Qwen3.8-27B + DFlash2 at 64K, H100: 10.7 GB → 0.67 GB of draft KV, and the target's KV capacity grows 563K → 893K tokens (+59%).
- **Trade-offs:**
  - **The draft never sees anything older than its window.** That's inherent to sliding-window drafters; acceptance falls 20–38% by 256K (paper, Figure 3).
  - **On a radix prefix hit, the ring starts at the uncached suffix** (its `min_pos` floor). It has no draft KV for the cached prefix, so the draft starts with an empty window.
  - **HiCache backs up nothing for it.** The worker returns an empty HiCache draft plan: *"A ring holds no prefix: a cached prefix brings no draft KV back."*

| | Full-length draft pool | Draft KV ring |
|---|---|---|
| Keeps | every token | newest window (~2K) per request |
| GPU memory | grows with context | fixed per request |
| Radix prefix hit | draft KV reused (same slots) | draft starts empty at the suffix |
| HiCache | backs draft KV up as a "sidecar" pool | nothing to back up |
| Used for | DSpark, MTP, full-attention DFlash | sliding-window DFlash2 (default since #56848) |

## 2. HiCache and draft KV

**HiCache** (`--enable-hierarchical-cache`) extends the radix (prefix) cache to more tiers: GPU → pinned host memory → optional storage (file, Mooncake, 3FS). It works per radix-tree node. When a request's prefix was evicted from GPU but is still on the host, HiCache loads it back before the forward pass.

For speculative decoding, HiCache chooses a **draft plan** (`HiCacheDraftMode` in `speculative/base_spec_worker.py`):
- **`none`:** draft KV isn't backed up. This is what a ring gets.
- **`fused` / `packed`:** draft layers ride inside the target's backed-up pages (fused drafts, MTP heads).
- **`sidecar`:** the draft pool gets its own host pool, backed up and restored alongside the target's. This is what a full-length DFlash pool gets.

What HiCache does **not** do today: hold the KV of a **running** request that doesn't fit on GPU, or fetch a different set of pages on every decode step. It's a cache for reusing finished prefixes, not working-set offload.

## 3. HiSparse

**HiSparse** (`--enable-hisparse`) is hierarchical sparse attention for the **target** model, for sparse-attention architectures only: DSA (DeepSeek V3.2, GLM-5), DeepSeek V4, MiniMax M3.
- Each request keeps a small hot buffer on GPU, and its full KV in a private pinned host pool.
- Every step, the model's own sparse indexer picks the top-k tokens or blocks, and HiSparse swaps the missing ones in (`swap_in_selected_pages` / `swap_in_selected_blocks`).

Its limits, and why HiDraft can't simply sit on it today:
- **Target-only by design.** `model_runner.py`: *"HiSparse owns target KV only. Draft KV keeps its logical GPU page space and must not construct a second sparse coordinator."*
- **Requires `--disable-radix-cache`** (hard assert in `arg_groups/hisparse_hook.py`). After prefill it remaps each request's GPU rows and keeps a private host copy, so prefixes can't be shared.
- **It's wired into the target's KV allocator and the scheduler's request lifecycle:** admission, staging, release, retraction. The DFlash draft shares the target's allocator, so you can't make only the draft HiSparse.
- **Its write path is one token per step** (plus scratch for target-side verify). A DFlash draft commits a whole prefill and up to 16 tokens per verify.

Where HiSparse is heading (open upstream PRs):
- **#35488** "HiCache as the plugin logical KV pool" makes *where non-hot KV lives* a pluggable backing: today's private host pool, or HiCache (radix on, write-back).
- **#49326** "Share prompt prefixes on the decode host-tier radix cache" shares prefixes through the radix tree's host tier.

Both point toward **HiCache as the common storage layer**, with radix-cache support.

## 4. What HiDraft needs

HiDraft lets the drafter read its usual budget (~2K tokens), but split between the **newest 512 tokens** and the **far pages the target is attending to**. Those far pages are chosen fresh in every verify pass, by scoring 64-token pages at a middle target layer. So the drafter needs access to **every** page's draft KV, not just the newest window.

That's the conflict with the ring: the ring has already thrown the far pages away. There are two ways around it:
1. **Turn the ring off** for HiDraft and keep the full-length draft pool on GPU. Simple, but draft memory grows with context again.
2. **Keep the ring on GPU and store every page elsewhere** (host memory), fetching just the selected pages into a small GPU buffer each step. Memory-neutral, but it needs an offload system.

## 5. Implementation options

| Option | What it is | Draft GPU memory | Radix cache / HiCache | Changes to existing SGLang systems | Status |
|---|---|---|---|---|---|
| **1. No offload** | ring off; selected pages read from the full-length draft pool | full pool (as before #56848) | works: draft KV reused on prefix hits; HiCache sidecar backs it up | none; about 2.3K new lines (selector, draft attention, hooks) | built (layer 2 of our fork stack) |
| **2. HiCache-backed offload** | ring on GPU; far draft pages in HiCache's host pool; per-step selective fetch | ring + small stage | radix, eviction and storage shared with HiCache | HiCache must hold a running request's draft KV and allow random per-step page reads (aligns with #35488) | design only |
| **3a. Generalize HiSparse to the draft** | a second HiSparse coordinator for the draft pool | ring-sized hot buffer | inherits `--disable-radix-cache` until #35488/#49326 land | 10–15 shared files (allocator, coordinator, scheduler call sites); high risk for HiSparse users | not recommended |
| **3b. Reuse HiSparse's pieces** | its MHA host pool + MHA swap-in kernel under a thin draft-side manager | ring-sized hot buffer | like the ring today (draft starts at the suffix) | none; about 700–900 new lines | feasible on paper; per-layer synchronous swap, so no overlap with verify |
| **4. Dedicated HiDraft tier** | our prototype: bounded ring + pinned host pool + GPU stage + draft prefix cache | ring + stage | prefix cache of its own, sized against HiCache | none, but a third host-memory system next to HiCache and HiSparse | built and measured (the paper's results) |

## 6. Recommendation and plan

**Phase 1 (first upstream PR): HiDraft for DFlash2, option 1 (no offload).**
- It adds only what's new: the target page scorer and the sparse draft attention kernel.
- It reuses SGLang's existing full-length draft pool, so the radix cache and HiCache sidecar work through today's code.
- The cost, stated plainly in the PR: draft memory returns to the full pool. For Qwen3.8-27B at 64K (H100), target KV capacity is about 35% lower than with the default ring.
- The controller exposes a small drafter-adapter interface, so other drafters plug in later.

**Phase 2: offload, decided with maintainers.**
- Proposed: **option 2, HiCache-backed**, using the same pluggable-backing idea as #35488.
  - Storage: HiCache.
  - Per-step selective fetch: HiSparse-style swap-in, reusing its MHA kernel if it fits.
  - Selection: HiDraft's scorer.
- Option 4 (our prototype) stays on the fork as the reference implementation and the source of the paper's numbers.

**Phase 3: more drafters as adapters:** DSpark, full-attention DFlash, MTP heads, QSA/DSA MTP heads.

## 7. Phase 2 in detail: the ring plus HiCache-backed draft pages

In phase 2 the ring comes back on, and HiCache holds the rest. GPU memory stays what it is with today's ring, and the far pages live in host memory under HiCache.

### What lives where

| Where | What it holds | Who owns it |
|---|---|---|
| GPU: draft KV ring | each request's newest ~2K tokens of draft KV, as today | existing `DFlashDraftKVRing` |
| GPU: small stage buffer | the far pages selected for the current step (a few dozen pages per long request) | HiDraft |
| Host: HiCache's host pool | **every** page of draft KV for each request | HiCache |

### One speculative step

1. **Verify.** The target verifies the draft as usual. On a side CUDA stream inside the verify graph, HiDraft scores 64-token pages at a middle target layer and picks the far pages for the next draft.
2. **Fetch.** While verification is still running, HiDraft copies the selected pages from HiCache's host pool into the GPU stage buffer. Pages already in the stage from earlier steps are reused.
3. **Draft.** The drafter attends over the newest 512 tokens (from the ring) plus the selected pages (from the stage), within the same ~2K budget.
4. **Commit.** The newly accepted tokens' draft KV goes into the ring as today, and is also written to HiCache's host pool, so they can be selected later once they age out of the ring.

### What HiCache would need to support

These are the parts to agree with the HiCache owners:
- **A live working set, not just finished prefixes.** Today HiCache backs up KV when a prefix enters the radix tree, mostly after a request finishes. Here, a *running* request's draft KV has to reach host memory as it's produced, because the ring will overwrite it.
- **A draft host pool for ring drafts.** The `sidecar` mode already backs up a full-length draft pool, but a ring currently gets `none` ("a ring holds no prefix"). Phase 2 gives ring drafts a sidecar-style host pool as well.
- **Per-step random page reads.** HiDraft reads an arbitrary set of pages every step, from inside the CUDA graph. HiCache's pinned host buffers can be read directly by the GPU (our prototype does this), given a per-request page lookup table.
- **Shared accounting and eviction.** One host-memory budget for target and draft pages, with HiCache's eviction deciding what stays.

### What this fixes beyond memory

**Prefix hits get their draft context back.** If the radix tree owns the draft pages, a prefix hit, whether from GPU or host, restores the draft's context instead of starting it empty at the suffix. Native DFlash2 with the ring doesn't get that today.

### Relation to what we built

It's the same data flow as our prototype tier (option 4: ring + host pool + stage + prefix cache). The only difference is that host storage and prefix ownership move into HiCache instead of a private pool. That's also the direction HiSparse is taking in #35488, where HiCache is the place non-hot KV lives.

### Summary

| | Phase 1 | Phase 2 |
|---|---|---|
| Ring | off | on |
| Draft KV on GPU | full-length pool | ring + small stage |
| Far pages read from | the full pool on GPU | HiCache's host pool, fetched into the stage each step |
| Prefix hits | draft KV reused (shared slots); HiCache sidecar restores it | radix-owned draft pages restore it |
| New memory system | none | none: it extends HiCache |

## 8. Questions for maintainers

1. Is phase 1 acceptable as v1, given that it trades draft memory for acceptance (the ring is off when HiDraft is on)?
2. For offload: HiCache-backed (option 2, alongside #35488), HiSparse's components (option 3b), or a dedicated tier (option 4)?
3. Flag naming (`--enable-hidraft` / `--hidraft-config`), and the optional hook attributes on `RadixAttention` / `LogitsProcessor`.

## Glossary

- **Draft KV:** the drafter model's attention cache.
- **Target KV:** the main model's attention cache.
- **Page:** 64 consecutive tokens, the unit HiDraft selects and moves.
- **Draft KV ring:** a fixed per-request buffer holding only the newest window of draft KV. It wraps around.
- **Floor (`min_pos`):** the first position a ring holds. It's set to the prefix length on a radix hit.
- **Radix cache:** SGLang's prefix cache; requests sharing a prompt prefix reuse its KV.
- **HiCache:** the radix cache extended to host memory and storage.
- **Sidecar:** HiCache's mode for backing up a separate draft KV pool alongside the target's.
- **HiSparse:** target-side sparse KV offload for sparse-attention models.
- **Stage:** a small GPU buffer that holds the far pages fetched for the current step.

## References

- Paper: Chen, Chan, Chang, Emara, Huang, Abdelfattah, Wu. *HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV.* arXiv:2612.14420. https://arxiv.org/abs/2612.14420
- Draft KV ring: `python/sglang/srt/speculative/dflash_draft_ring.py`; on by default in sgl-project/sglang#56848.
- HiCache draft plans: `python/sglang/srt/speculative/base_spec_worker.py` (`HiCacheDraftMode`, `_build_hicache_draft_plan`); ring opt-out in `dflash_worker_v2.py`.
- HiSparse:
  - `python/sglang/srt/managers/hisparse_coordinator.py`
  - `python/sglang/srt/arg_groups/hisparse_hook.py`
  - open PRs sgl-project/sglang#35488 and #49326
- Our fork: `yahya010/sglang`.
  - Branches: `hidraft/stack-1-kernels`, `-2-runtime` (phase 1), `-3-tier` (option 4), `-4-qsa`.
  - RFC draft: issue #2.
