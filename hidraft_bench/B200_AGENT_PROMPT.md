You are taking over the HiDraft project, an SGLang speculative-decoding feature, on a B200 machine. Your job: validate it on Blackwell, finish the missing drafter coverage (MTP, QSA / Flash-Next), run a rigorous benchmark suite, fix what breaks, and deliver a complete, honest report. Read this whole prompt before starting.

# 1. Context

**What HiDraft is.**
- Target-guided sparse draft attention for speculative decoding.
- During verify (and prefill), the target model's own middle full-attention layer scores the context in 64-token pages, on a side CUDA stream inside the captured verify CUDA graph.
- The draft model then attends to the highest-mass far pages plus a recent window, inside a bounded budget (default `2047 = 1535 far + 512 recent`), instead of the full context.
- For ring drafters (DFlash/DFlash2, DSpark), the draft KV lives in a bounded GPU ring plus a pinned host page tier. This frees most of the GPU memory the native full-length draft KV pool takes.
- Verification is unchanged, so greedy outputs are lossless.
- Flags: `--enable-hidraft` and `--hidraft-config '<json or path>'`.

**Repos and branches** (fork `yahya010/sglang`; never open anything against upstream `sgl-project/sglang`):
- `feat/hidraft`: the code. It has PRs #3, #4 and #5 merged on top of the original commit 75e9e355.
- PR #1 (https://github.com/yahya010/sglang/pull/1): draft PR, `feat/hidraft` → fork `main`, with the current results write-up.
- Issue #2 (https://github.com/yahya010/sglang/issues/2): the RFC/design doc. It stays on the fork only.
- Branch `hidraft-bench`, folder `hidraft_bench/`: the ad-hoc benchmark harness (`bench.py`, `run_matrix.py`, `summarize*.py`, `results_md.py`, `repeat_bs8.py`, `smoke_e2e.py`), the raw H100 results (`h100_results/`), `PLAN.md` and a README. Never merge this branch into `feat/hidraft`.

**Code map** (all on `feat/hidraft`):
- `python/sglang/kernels/ops/speculative/hidraft/`: Triton kernels.
  - `attn.py`: `hidraft_attend` and `PageSelection`.
  - `scan.py`: page mass and selection.
  - `keep.py`: query ring.
  - `pages.py`: host pool, UVA, spill/copy/refill, GPU stage gather.
  - `mtp_rows.py`: sparse-index rows for QSA/DSA MTP.
- `python/sglang/srt/speculative/hidraft/`:
  - `config.py`: HiDraftConfig. Keys: budget, recent, pick_layer, offload, host_memory_gb (0 = auto), stage_slots, stage_memory_mb, overlap, compact_rope, spill_margin, prefix_cache.
  - `scorer.py`: TargetPageScorer.
  - `tier.py`: DraftPageTier, which includes the ref-counted host pages and the draft prefix cache restored on radix hits.
  - `controller.py`: HiDraftController. Modes: `dflash`, `dspark`, `eagle_mha` (EAGLE/EAGLE3/NEXTN-MTP/Standalone), `sparse_index` (QSA/DSA MTP).
- Hooks in core files:
  - `layers/radix_attention.py`, `layers/logits_processor.py`, `model_executor/model_runner.py`.
  - `speculative/dflash_draft_ring.py`: its `restore_floors` hook is used by the prefix cache.
  - The DFlash, DSpark, EAGLE and MultiLayerEagle workers.
  - `arg_groups/speculative_hook.py` (`_resolve_hidraft`, ring resolution).
- Tests:
  - `test/registered/unit/spec/test_hidraft.py`: 25 unit/kernel tests.
  - `test/registered/spec/dflash/test_hidraft.py`: end-to-end parity vs native DFlash.

**What has been verified (all on H100 80GB, TP1):**
- 25/25 unit tests pass, the end-to-end parity test passes, and pre-commit is clean.
- Greedy outputs are identical to native on cold prompts for every chain drafter.
- Memory: 27B DFlash2/DSpark draft KV drops from 10.7–11.0 GB to 1.7 GB, so target KV capacity rises 59% (563K → 893K tokens). 8B: +12%.
- Speed: big wins only when the output reuses distant context:
  - 27B DFlash2: code edit +82% / +90% at 16K/32K (τ 4.3 → 7.8).
  - 8B DFlash: +50% to +259% on long context.
  - 27B story continuation: about flat.
  - DSpark (long-context trained): mostly a memory win, +1% to +28%.
- Short context: unchanged.
- Prefix hits (repeat, multi-turn): match or beat native since the draft prefix cache landed.
- Full tables: the PR #1 body and `hidraft_bench/results_section.md`.

**Known issues and caveats from H100. Don't rediscover them; re-check them on B200:**
- 27B DSpark has τ 4.37 vs native 4.67 under 20-way concurrency, while single-request τ is even. Verify picks were confirmed not to be skipped (every verify replays the captured graph that contains the pick). Root cause unknown.
- EAGLE-3 is 1–12% slower on tasks that don't use far context. Decision: keep EAGLE-3 supported, but exclude it from headline results.
- Native EAGLE-3 tree verify isn't bit-exact even without HiDraft, and radix prefix-hit repeats differ numerically from cold runs in native SGLang too. Claim parity on cold prompts only.
- Single-run short bs=8 numbers swing ±10%. With 5 repeats they are flat (27B DFlash2 833 ± 12 vs 829 ± 9). Headline numbers must be repeated.
- The H100 capacity tests were prefill-dominated. A decode-heavy capacity design (long outputs, load above native KV capacity) is needed to show batching gains.
- On H100, 8B DFlash capacity measured 816 vs 945 tok/s across two runs with only the stage-group count changed. Likely noise; never repeated.
- The QSA/Flash-Next paths (Flash-Next + DFlash2, Flash-Next MTP via `sparse_index` mode) have never run end to end. Neither has 27B MTP.
- The Triton kernels have never run on Blackwell (sm100).
- The first 27B launch JIT-compiles for 10–15 minutes; later launches use the cache.
- 27B DFlash2 used `--speculative-num-draft-tokens 16`.

# 2. Ground rules
- Use the real engine (this SGLang fork) for everything. No simulators or toy reimplementations. Native and HiDraft arms use the same build and identical flags, except `--enable-hidraft` / `--hidraft-config`.
- Greedy (`temperature 0`), identical prompts across arms, and cold-prompt parity checks for every arm pair. A parity failure blocks results until explained.
- Be honest: report regressions, mean ± std (3 repeats for headline cells), and the exact commands, versions and hardware. Never cherry-pick workloads or tune one arm differently. Say what was not run.
- Code changes:
  - Branch from `feat/hidraft` and open PRs into `feat/hidraft` on `yahya010/sglang`.
  - Follow the repo's PR template and pre-commit: ruff `--select=F401,F821,F823,UP037`, ruff-format, isort, codespell, and tests under `test/registered/` with `register_cuda_ci`.
  - Commit messages and PR bodies must not contain Co-Authored-By or "Generated with" lines.
- Benchmark code, raw JSON, plots and the report go on the `hidraft-bench` branch under `hidraft_bench/b200/`. Commit and push after every phase.
- Don't edit the PR #1 or RFC #2 bodies yourself. Draft the replacement sections in your report; the user decides.
- If a decision is genuinely ambiguous (scope, a design change, a large compute spend), ask the user instead of guessing.

# 3. Plan

## Phase 0: environment (B200)
- Clone the fork (`feat/hidraft` and `hidraft-bench`) and install it so `python -m sglang.launch_server` runs this fork.
- Download the models:
  - `RadixArk/Qwen3.8-27B-NVFP4`, which has a 1-layer MTP head (`mtp_num_hidden_layers: 1`).
  - `incoai/Qwen3.8-27B-DFlash2` and `RadixArk/Qwen3.8-27B-DSpark`.
  - `RadixArk/Qwen3.8-Flash-Next-NVFP4`, a QSA / hybrid target with a built-in MTP head.
  - `incoai/Qwen3.8-Flash-Next-DFlash2`.
  - Supporting: `Qwen/Qwen3-8B`, `z-lab/Qwen3-8B-DFlash-b16`, `deepseek-ai/dspark_qwen3_8b_block7`.
- Run `test/registered/unit/spec/test_hidraft.py` on B200 first. The kernels are untested on sm100: fix any failures, and check the tuned configs (`default_config` in `attn.py`: splits, num_stages; scan program counts) on Blackwell.
- Then run `test/registered/spec/dflash/test_hidraft.py`.
- Record GPU model, driver, CUDA, torch, triton, the fork commit, host RAM, and whether the host link is PCIe or C2C. The host tier uses pinned memory over UVA, so this matters.
- On H100, flashinfer's JIT failed when nvcc and the CUDA headers mismatched. Make sure the toolkit matches.

## Phase 1: code (no GPU needed)
- Docs: a short section on when to enable HiDraft per drafter. DFlash/DFlash2: long context, especially code/RAG/quoting. DSpark: memory and concurrency. MTP: per your results. EAGLE-3: supported, helps only far-context tasks.
- Optional, ask the user first: remove the EAGLE-tree-only `BRANCH_MODE` path if MTP never uses tree drafting.

## Phase 2: smoke tests and parity (before any benchmarking)
For each setup below: launch, check greedy parity vs native on short/16K/32K cold prompts (`hidraft_bench/smoke_e2e.py` is a template), and record τ.
1. **27B + MTP.** Use the fork's algorithm name for Qwen3.5/3.8 built-in MTP: check `speculative/spec_info.py` and `--help`; NEXTN is in `HIDRAFT_SUPPORTED_ALGORITHMS`. Mode `eagle_mha`; the MTP head is 1 layer, so expect no memory win. The question is τ at long context.
2. **Flash-Next + DFlash2.** On H100 this ran at TP2 with `--attention-backend fa3 --linear-attn-verify-backend triton --speculative-num-draft-tokens 8 --speculative-draft-model-quantization unquant --context-length 131072`. fa3 is Hopper-only, so choose the right B200 backends. Risk: the scorer must find a full-attention layer with a standard KV buffer in a hybrid linear-attention/QSA target (`discover_pick_attention` in `scorer.py`). Check the startup log line `HiDraft TargetPageScorer: pick_layer=...` and that the picks actually change τ.
3. **Flash-Next + MTP (QSA).** This should engage `sparse_index` mode (the controller sets it when the draft pool has `qsa_token_topk`). HiDraft rewrites the MTP's `topk_indices` from target-guided pages via `build_sparse_indices`. This is the first end-to-end run of that path. Check parity, and compare τ against QSA's own indexer (native).
4. Re-check 27B DFlash2 and DSpark parity on B200.

Fix whatever breaks, add unit or end-to-end coverage for each fix, and open the PRs.

## Phase 3: benchmark matrix
**Rows (model + drafter):**
- 27B: DFlash2, DSpark, MTP.
- Flash-Next: DFlash2, MTP.
- 8B (supporting): DFlash, DSpark.

**Arms:** native (full draft KV) vs HiDraft (defaults), plus a no-speculation baseline per model.

**Benchmarks:**
1. **SPEED-Bench**, run through AIPerf with this fork as the engine; it's the team's standard.
   - **Qualitative split:** short prompts by category (coding, math, writing, RAG, multilingual, …), at concurrency 1 and 8. Report τ and decode speedup per category. This is the "no short-context regression" evidence.
   - **Throughput split:** input-length buckets from about 1K to 32K, low and high entropy, × concurrency 1/4/8/16/32. Report decode tok/s, aggregate throughput, τ, and TTFT. This is the long-context and batching evidence.
   - The team's harness ran the throughput dataset `speed_bench_throughput_16k_low_entropy` with `sampling: shuffle`, seed `int(sha256("speedbench/16k-low_entropy/c1")[:8], 16) = 3772474077`, 16 requests at concurrency 1. Mirror that convention for every bucket so numbers are comparable with the team's.
   - SPEED-Bench preparation needs Hugging Face access to gated datasets (accept the cais/hle terms; use an HF token).
   - The team's suite configs (sharar-eval bench-kit) may not be available. If not, reproduce them from AIPerf's public SPEED-Bench loader and document the exact config.
2. **RULER** at 8K/16K/32K/64K: niah single/multi-key, multi-value, variable tracking, QA. This is where far context matters. Report τ and speedup per length. Report accuracy once as a sanity check: HiDraft is lossless, so it must be identical to native.
3. **LongBench code** (repobench-p, lcc): realistic far-context code completion.
4. **Draft-step microbenchmark:** time per draft step and per verify step vs context length (4K, 8K, 16K, 32K, 64K, 128K) at bs 1/8/32, native full-KV vs HiDraft. Also measure the scorer's side-stream overhead per verify, with overlap on and off. The claim to test: native draft attention grows with context while HiDraft's stays flat. Use `torch.profiler` or nsys on the real server, or isolate the draft forward in the engine; no toy models.
5. **Capacity at equal GPU memory**, decode-heavy:
   - Send concurrent 32K (and 64K) requests with 2048 output tokens.
   - Size the load at about 1.5× native's KV capacity on B200. B200 has far more HBM than H100, so the load must grow; compute it from `max_total_num_tokens` in the server log.
   - Report max concurrent requests, aggregate throughput, τ, queueing delay, and wall time.
   - Make sure the host tier isn't saturating: check for the `HiDraft: ... exhausted` warning in the log.
6. **Repeats:** run every headline cell 3 times and report mean ± std.

**Fairness:** identical `--mem-fraction-static`, `--max-running-requests`, context length and CUDA graph settings across arms. RadixCache stays on (the default serving mode). Report draft-KV GB from the server log (`KV Cache is allocated`, `draft KV ring`, `DraftPageTier`) and `max_total_num_tokens`.

## Phase 4: investigate
- The 27B DSpark τ drop under concurrency, if it reproduces on B200. Candidates: per-request page selection quality as batch composition changes, stage-group or LRU churn, chunked-prefill interaction with the prefill pick. Find the root cause or bound it.
- Anything that regresses on B200 but not H100.

## Phase 5: report
Write `hidraft_bench/b200/REPORT.md` on `hidraft-bench` and push it, with:
1. **Summary:** what works, what doesn't, and the recommended defaults per drafter.
2. **Headline table**, one row per model + drafter:
   - draft KV GB, native full-KV vs HiDraft
   - target KV capacity, native vs HiDraft
   - τ native → HiDraft and decode speedup %, on SPEED-Bench short, SPEED-Bench 32K bucket, and RULER 32K
   - draft-step time at 32K, native vs HiDraft
   - aggregate throughput at concurrency 16 at 32K, and max concurrent requests in the capacity test
   - every cell mean ± std
3. **Per-benchmark tables:**
   - SPEED-Bench by category
   - SPEED-Bench by bucket × concurrency
   - RULER by length and task
   - LongBench code
   - capacity
4. **Plots (PNG):**
   - draft-step time vs context length (native vs HiDraft)
   - throughput vs concurrency at 16K and 32K
   - τ vs context length
5. **Parity results** for every arm pair.
6. **Memory overhead:** GPU (ring plus stage), pinned host RAM per rank, and startup pin time.
7. **Regressions and caveats**, stated plainly.
8. **QSA/Flash-Next findings:** does it work, does it help, and what had to be fixed.
9. **Bugs found and fixed**, with links to their PRs.
10. **Comparison with the H100 numbers**, where both exist.
11. **Drafted replacement sections** for the PR #1 body and RFC #2, generated from the JSONs (as `hidraft_bench/results_md.py` does). Don't publish them yourself.
12. **Exact reproduction commands**, versions and commit hashes.
13. **What was not run, and why.**

Commit and push after each phase. At the end, reply with a short summary and links to the report, the PRs and the branch.
