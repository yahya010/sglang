# HiDraft benchmark & finish plan

Status 2026-12-06. Code: `yahya010/sglang` branch `feat/hidraft` (PRs #3, #4, #5 merged), draft PR #1, RFC #2 (fork only, never upstream).
Local clone: `/ephemeral/hidraft/sglang`. Ad-hoc benchmark harness + results so far: `/ephemeral/hidraft/bench`.
Status: waiting for the user to say GPUs are free.

## Decisions
- EAGLE-3 stays supported but out of the headline results; docs say when to enable HiDraft per drafter. No refusal at launch.
- Focus drafters: MTP, DFlash/DFlash2, DSpark. Models: Qwen3.8-27B-NVFP4, Qwen3.8-Flash-Next-NVFP4 (QSA, TP2), Qwen3-8B (supporting).
- Use ccchang's SPEED-Bench setup (sharar-eval + AIPerf), with our sglang fork as the engine.

## Phase 1: code (no GPU)
- [ ] Docs: one line on when to enable HiDraft per drafter (EAGLE-3: far-context tasks only).
- [ ] Optional: drop the EAGLE tree branch mode (`BRANCH_MODE`) if MTP never uses tree drafting.

## Phase 2: smoke tests and parity (2-4 GPUs, ~1h)
- [ ] 27B + MTP (NEXTN, eagle_mha path): launch, greedy parity vs native, τ at short/16K/32K.
- [ ] Flash-Next + DFlash2 (TP2): check the scorer finds a full-attention layer in the hybrid QSA / linear-attention target; parity.
- [ ] Flash-Next + MTP (QSA, sparse_index mode): first end-to-end run; parity; τ vs QSA's own indexer.
- [ ] Fix whatever breaks; add unit/e2e coverage for it.

## Phase 3: benchmark matrix
Rows: 27B {DFlash2, DSpark, MTP}, Flash-Next {DFlash2, MTP}, 8B {DFlash, DSpark}. Arms: native (full draft KV) vs HiDraft.
- [ ] SPEED-Bench qualitative split (short, by category): τ and speedup. Shows no short-context regression.
- [ ] SPEED-Bench throughput split: input-length buckets (~1K to 32K, low and high entropy) x concurrency 1/4/8/16/32. Shows long context and batching.
- [ ] RULER 8K/16K/32K/64K (niah, multi-key, variable tracking, QA): far-context τ and speedup; accuracy once as a sanity check (lossless, so identical).
- [ ] LongBench code (repobench-p, lcc; cached locally): realistic far-context code.
- [ ] Draft-step microbenchmark: draft step time vs context length (4K to 128K), native full-KV vs HiDraft; scorer overhead per verify step.
- [ ] Capacity at equal GPU memory: concurrency sweep at 16K/32K with long outputs (decode-bound): throughput, τ, max concurrent requests, queueing delay.
- [ ] Repeat headline cells 3x and report mean ± std (single runs at bs=8 vary ±10%).
- [ ] Repeat the open items: 8B DFlash capacity (816 vs 945), 8B DSpark capacity, 8B bs=8 for DFlash/DSpark.

## Phase 4: investigate
- [ ] 27B DSpark τ under 20-way concurrency (4.37 vs native 4.67). Not skipped picks; confirmed via capture count.

## Phase 5: write-up
- [ ] Headline table per model + drafter: draft KV GB (full-KV vs HiDraft), target KV capacity, τ and speedup (SPEED-Bench short / long, RULER 32K), draft step time at 32K, throughput at concurrency 16 at 32K, max concurrent requests.
- [ ] Plots: draft step time vs context length; throughput vs concurrency.
- [ ] Regenerate the PR #1 and RFC #2 sections from JSON (`bench/results_md.py` pattern).

## Blockers / notes
- SPEED-Bench suite configs live in `/home/ccchang/research/draft-select/bench-kit` (permission denied for us). `sharar-eval` is at `/data/ccchang/venvs/sharar-eval/bin/sharar-eval`. Ask ccchang to share the bench-kit suites (e.g. copy them to /data) or grant read access. SPEED-Bench prep needs HF access to gated datasets (cais/hle terms); our HF token exists.
- Env recipe for our fork: `~/venv-sgl` python, `PYTHONPATH=/ephemeral/hidraft/sglang/python`, `CUDA_HOME=/ephemeral/hidraft/cudahome` (shim over pip CUDA 13), `NVCC_APPEND_FLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK`, `PATH` including `~/venv-sgl/bin`, `HF_HUB_OFFLINE=1`.
- 27B first launch JIT-compiles for ~15 min (cached afterwards).
- Flash-Next needs TP2 (ccchang's flags: `--attention-backend fa3 --linear-attn-verify-backend triton --speculative-draft-model-quantization unquant`).
