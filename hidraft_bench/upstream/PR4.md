> Part 4 of 4 of the HiDraft stack, RFC: RFC_LINK. Draft until the RFC is discussed.
> Stack: #PR1 → #PR2 → #PR3 → **#PR4 (this)**. Review only this PR's commit: https://github.com/yahya010/sglang/compare/hidraft/stack-3-tier...hidraft/stack-4-qsa

## Motivation

Some MTP drafters attend sparsely through explicit key indices: the QSA / DSA MTP heads, such as Qwen3.8-Flash-Next's. HiDraft can't swap their attention kernel. Instead, it turns its target-guided page selection into the drafter's `topk_indices`, and the native sparse kernel runs unchanged. This PR completes drafter coverage. Kept as its own PR so reviewers can defer or drop it: on Flash-Next it is neutral to slightly negative today, because QSA's own indexer already bounds the draft (results below).

## Modifications

- `kernels/ops/speculative/hidraft/mtp_rows.py`: `build_sparse_indices`, a single launch that writes each row's valid-prefix key positions (selected far pages + recent window, `-1` padded) from a `PageSelection`.
- `controller.py`: `sparse_index` mode. It's chosen automatically when the draft pool has `qsa_token_topk`. Decode / verify / draft-extend rows use the kernel; the prefill rows build the same indices eagerly.
- `speculative_hook.py` / docs: replaces #PR2's refusal of sparse-index MTP drafts with this path.

## Accuracy Tests

- `build_sparse_indices` vs a reference, including CUDA graph capture: 36 HiDraft tests pass at this commit.
- End to end on B200, Qwen3.8-Flash-Next-NVFP4 + its built-in MTP head:
  - RULER 64K accuracy matches native within native-vs-native variation (QA ±0.04);
  - 136/150 identical outputs, with native-vs-native runs differing as much;
  - every differing HiDraft token is the target's argmax or a near-tie.
- The end-to-end DFLASH test `test/registered/spec/dflash/test_hidraft.py` passes 2/2 at this commit.

## Speed Tests and Profiling

B200, Qwen3.8-Flash-Next-NVFP4 + built-in MTP (QSA), native vs HiDraft:

| SPEED-Bench short (11 categories) | SPEED-Bench 32K c1 | RULER 64K (τ, per-task decode) | Aggregate @32K c16 |
|---|---|---|---|
| τ 2.84 → 2.83, −0.8 ± 1.2% | τ 2.79 → 2.75, −2.5 ± 0.8% | τ 3.69 → 3.64, −15% … +5% | −0.9 ± 0.6% |

The docs recommend leaving HiDraft off for QSA MTP heads. A follow-up proposed in the RFC would take the selection from the target's own sparse indexer on QSA/DSA targets instead.

## Checklist

- [x] Format your code according to the [Format code with pre-commit](https://docs.sglang.io/developer_guide/contribution_guide.html#format-code-with-pre-commit).
- [x] Add unit tests according to the [Run and add unit tests](https://docs.sglang.io/developer_guide/contribution_guide.html#run-and-add-unit-tests).
- [x] Update documentation according to [Write documentations](https://docs.sglang.io/developer_guide/contribution_guide.html#write-documentations).
- [x] Provide accuracy and speed benchmark results according to [Test the accuracy](https://docs.sglang.io/developer_guide/contribution_guide.html#test-the-accuracy) and [Benchmark the speed](https://docs.sglang.io/developer_guide/contribution_guide.html#benchmark-the-speed).
- [x] Follow the SGLang code style [guidance](https://docs.sglang.io/developer_guide/contribution_guide.html#code-style-guidance).
