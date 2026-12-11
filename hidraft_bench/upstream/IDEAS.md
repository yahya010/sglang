# HiDraft ideas for later

Ideas kept out of the RFC and the phase-1 PR. Each has a tracking issue on the fork, labelled `idea`.

## Score-retained draft KV ring (bounded GPU draft KV, no offload)

Tracking issue: https://github.com/yahya010/sglang/issues/16

### Idea

A bounded GPU draft KV that keeps the **important** pages instead of all of them, with no host offload.

- Extend the DFlash draft KV ring with a per-request **retention budget**, e.g. 4–8K tokens of far pages on top of the ~2K window.
- When a page is about to fall out of the window, keep it if the target's page scores (HiDraft's scorer) rank it highly; otherwise drop it.
- Each step, HiDraft selects far pages only among the retained ones.

### Why it's interesting

- Bounded GPU memory (window + retention budget): no host memory, no new memory system. It's close to "the ring, but bigger", so it may be the easiest no-offload design for maintainers to accept.
- Still lossless: verification is untouched, so only acceptance can drop.
- Related to KV-eviction methods (H2O, SnapKV), applied to the draft, with the target doing the scoring.

### Why you can't just enlarge the ring to "window + currently chosen pages"

A page's draft KV is computed once, from the target's hidden states, when the token is committed, and can't be rebuilt later. Pages not chosen right now would be overwritten, and the target may pick them a few steps later. Retention trades that away on purpose: pages dropped at eviction can't come back.

### Risks

- **Pages that become relevant later are lost:** long generations, or multi-turn chats where the question shifts. Probably fine for typical long-prompt tasks, where the prompt already tells the target what matters.
- **Retention policy:** scores at eviction time vs scores accumulated over time; per-request budget vs a shared pool.

### Experiment

Prototype on the fork; the ring, scorer and benchmarks already exist.
- **Compare:** acceptance and decode speed at 32K, 64K and 128K, for retention budgets of 2K, 4K and 8K, against HiDraft phase 1 (full pool) and native DFlash2 (ring).
- **Workloads:** RULER and MRCR (retrieval), multi-turn (shifting relevance), long generation.
- **Model:** Qwen3.8-27B + DFlash2.

### Context

- Design notes: https://github.com/yahya010/sglang/blob/hidraft-docs/hidraft_bench/upstream/HIDRAFT_DESIGN_NOTES.md (section 5, implementation options).
- RFC draft: #2.
