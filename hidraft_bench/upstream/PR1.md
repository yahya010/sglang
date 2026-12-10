> Part 1 of 4 of the HiDraft stack, RFC: RFC_LINK. Draft until the RFC is discussed.
> Stack: **#PR1 (this)** → #PR2 → #PR3 → #PR4. This PR's diff on its own: https://github.com/yahya010/sglang/commit/0f2cc578

## Motivation

HiDraft (RFC_LINK, [arXiv:2612.14420](https://arxiv.org/abs/2612.14420)) lets a speculative drafter read the distant context the target attends to, within a fixed draft budget. This first PR adds only the Triton kernels and their reference tests. Nothing calls them yet, so behavior is unchanged.

## Modifications

New package `python/sglang/kernels/ops/speculative/hidraft/`:
- `scan.py`:
  - `page_mass`: exact per-64-token-page softmax attention mass of a request's recent target queries over its KV, below a cut. BF16/FP16/FP8 KV (with `k_scale`), and MLA via D-tiling (`D=576`).
  - `select_pages`: greedy selection of the heaviest pages that fit the far budget, returned in ascending order.
  - `symm_reduce_mass`: a cut-aware TP reduction over symmetric-memory peers.
  - All three are CUDA-graph capturable (fixed grids, no host syncs) and exit immediately for requests at or below the budget (`cut = 0`).
- `keep.py`: maintains the per-request ring of recent target queries during verify (accepted rows promoted, `cut` / `active` computed) and prefill. Pure GPU.
- `attn.py`: `hidraft_attend`, one split-K kernel over `[selected far pages][recent window][draft block]`:
  - causal or block attention;
  - optional in-register RoPE re-rotation of far pages to compact positions, for short-trained drafters;
  - FP8 cached KV with `k_scale` / `v_scale`;
  - reads either the resident draft KV pool through `req_to_token`, or a ring plus a GPU stage cache;
  - a direct-output path when there is one split.
  - Also `PageSelection`, the per-request selection tensors shared by the scorer and the drafters.

## Accuracy Tests

`test/registered/unit/spec/test_hidraft_kernels.py` (15 tests, `register_cuda_ci`) checks every kernel against dense FP32 references:
- `page_mass` + `select_pages` vs a dense softmax (BF16 and FP8 KV, MLA `D=576` non-power-of-two);
- `keep_*` bookkeeping, including the `cut = 0` short-request skip;
- every `hidraft_attend` variant (resident / stage, causal / block, compact / absolute RoPE) vs a dense gather-and-softmax reference;
- FP8 KV with scales vs the dequantized cache;
- single-split direct output vs multi-split;
- CUDA graph capture and replay.

Passes on H100. The same tests passed on B200 before they were split into their own file.

## Speed Tests and Profiling

No runtime change in this PR. In the full stack (#PR4), `hidraft_attend` keeps the draft step flat as context grows. Qwen3.8-27B + DSpark on B200, batch 8, draft step: 1.25 ms at 4K → 4.76 ms at 128K natively, vs about 1.16 ms with HiDraft. Numbers in the RFC.

## Checklist

- [x] Format your code according to the [Format code with pre-commit](https://docs.sglang.io/developer_guide/contribution_guide.html#format-code-with-pre-commit).
- [x] Add unit tests according to the [Run and add unit tests](https://docs.sglang.io/developer_guide/contribution_guide.html#run-and-add-unit-tests).
- [ ] Update documentation according to [Write documentations](https://docs.sglang.io/developer_guide/contribution_guide.html#write-documentations).
- [x] Provide accuracy and speed benchmark results according to [Test the accuracy](https://docs.sglang.io/developer_guide/contribution_guide.html#test-the-accuracy) and [Benchmark the speed](https://docs.sglang.io/developer_guide/contribution_guide.html#benchmark-the-speed).
- [x] Follow the SGLang code style [guidance](https://docs.sglang.io/developer_guide/contribution_guide.html#code-style-guidance).
