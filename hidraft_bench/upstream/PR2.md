> Part 2 of 4 of the HiDraft stack, RFC: RFC_LINK. Draft until the RFC is discussed.
> Stack: #PR1 → **#PR2 (this)** → #PR3 → #PR4. Includes #PR1's commit; review only this PR's commit: https://github.com/yahya010/sglang/compare/hidraft/stack-1-kernels...hidraft/stack-2-runtime

## Motivation

Sliding-window drafters (DFlash2) can't read context older than their window, so acceptance falls at long context. HiDraft gives the drafter the far pages the target attends to, inside the drafter's existing budget. This PR adds the runtime in **resident mode**: the draft reads the selected pages from its normal draft KV pool. The bounded ring and host tier that shrink draft memory come in #PR3. It's opt-in via `--enable-hidraft`, and everything is inert when the flag is off.

## Modifications

- **New package `python/sglang/srt/speculative/hidraft/`:**
  - `config.py`: `--hidraft-config` parsing (a JSON string or a path to a JSON file, type-checked). Keys: `budget`, `recent`, `pick_layer`, `overlap`, `compact_rope`.
  - `scorer.py`: `TargetPageScorer`.
    - Hooks the middle full-attention target layer and keeps target queries.
    - During verify, runs page scoring and selection on a side CUDA stream inside the captured verify graph. It's joined at the logits processor because the join has to be recorded in that graph.
    - Runs the initial page pick after prefill.
    - With TP, reduces page mass over symmetric memory, with an `all_reduce` fallback.
  - `controller.py`: `HiDraftController`. It attaches to DFlash/DFlash2, DSpark, and EAGLE-family workers (built-in MTP heads, EAGLE-3 chain) and replaces their draft attention with `hidraft_attend`.
- **CLI:** `--enable-hidraft` / `--hidraft-config` (`fields/spec.py`, `field_order.py`), and `_resolve_hidraft` in `speculative_hook.py`.
  - Fails fast on PP > 1, DP attention, PD disaggregation, DCP / attention CP, and `--enable-hisparse`. HiDraft's scorer reads the full target K on GPU, while HiSparse keeps most target KV on host; the RFC proposes an indexer-based integration as a follow-up.
  - Also rejects EAGLE tree drafting (`--speculative-eagle-topk > 1`), and sparse-index MTP drafts until #PR4.
- **Hooks:** optional `None`-when-off attributes on `RadixAttention` (target scorer and draft attention), `LogitsProcessor` (verify join) and `ModelRunner` (prefill start). Worker attach calls in `dflash_worker_v2.py`, `dspark_worker_v2.py`, `eagle_worker_v2.py` and `multi_layer_eagle_worker_v2.py`.
- **Draft KV ring:** HiDraft reads draft KV by position through `req_to_token`, so when it's on, `_resolve_dflash_draft_kv_ring` keeps the native sliding-window ring (on by default since #56848) off. **In this PR, enabling HiDraft therefore uses the full-length draft KV pool for DFlash2.** #PR3 restores a bounded ring backed by host memory.
- **Docs:** a "HiDraft" section in `docs/docs/advanced_features/speculative_decoding.mdx` covering when to enable it per drafter, flags, and limitations.

## Accuracy Tests

- `test/registered/unit/spec/test_hidraft.py`: config, scorer, controller and launch-validation tests (including the HiSparse rejection). 22 tests pass with the kernel tests.
- `test/registered/spec/dflash/test_hidraft.py` (end to end): greedy outputs with `--enable-hidraft` match native DFLASH on short prompts and on a ~14K-token prompt that triggers far-page selection. 2/2 pass on H100 at this commit.
- Lossless by construction, since verification is unchanged. With the full stack, outputs are byte-identical to native on cold prompts for Qwen3.8-27B + DFlash2/DSpark/MTP (RULER 64K: 150/150 per drafter).

## Speed Tests and Profiling

H100 80GB, Qwen3.8-27B-NVFP4 + DFlash2 (16 draft tokens), this commit (resident mode), greedy, decode tok/s with τ in parentheses:

| workload | native (ring default) | HiDraft, this commit (resident) | Δ | identical output |
|---|---:|---:|---:|:-:|
| quote from a 16K document | 891 (13.01) | 907 (13.16) | +2% | yes |
| quote from a 32K document | 347 (5.14) | 415 (6.11) | +19% | yes |
| code edit over 16K of source | 293 (4.27) | 540 (7.82) | +84% | yes |
| code edit over 32K of source | 275 (4.06) | 527 (7.76) | +91% | yes |

Outputs are byte-identical to native in every cell. Short prompts and story continuation are unchanged (±0% to +2%).

**Memory at this commit:** HiDraft reads the full-length DFlash2 draft pool, so target KV capacity drops from 721K tokens (native, with the default ring) to 470K tokens (−35%). #PR3 brings it back to 721K with the bounded ring + host tier and keeps the same acceptance: code edit +82% / +89%, quote 32K +18%.

Short-context results are unchanged at every layer: requests at or below the budget skip scoring. Full B200 SPEED-Bench and RULER results are in the RFC.

## Checklist

- [x] Format your code according to the [Format code with pre-commit](https://docs.sglang.io/developer_guide/contribution_guide.html#format-code-with-pre-commit).
- [x] Add unit tests according to the [Run and add unit tests](https://docs.sglang.io/developer_guide/contribution_guide.html#run-and-add-unit-tests).
- [x] Update documentation according to [Write documentations](https://docs.sglang.io/developer_guide/contribution_guide.html#write-documentations).
- [x] Provide accuracy and speed benchmark results according to [Test the accuracy](https://docs.sglang.io/developer_guide/contribution_guide.html#test-the-accuracy) and [Benchmark the speed](https://docs.sglang.io/developer_guide/contribution_guide.html#benchmark-the-speed).
- [x] Follow the SGLang code style [guidance](https://docs.sglang.io/developer_guide/contribution_guide.html#code-style-guidance).
