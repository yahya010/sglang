# HiDraft on B200: validation and benchmark report

Date: 2026-12-06. Hardware: 8x NVIDIA B200 (183 GB), one TP1 server per GPU. Everything here comes from the real SGLang engine (fork `yahya010/sglang`). Native and HiDraft arms use the same build and identical flags apart from `--enable-hidraft`. Every number is generated from the JSONs in this folder: `make_headline.py` builds the headline table, `summarize_b200.py` builds the detail tables and plots.

## 1. Summary

**What works**
- HiDraft runs on Blackwell (sm100) without kernel changes. All HiDraft unit and kernel tests pass on B200: 25 at the start, 33 after the fixes below. The end-to-end DFlash parity test passes too.
- Every planned row runs end to end, including the first-ever runs of 27B MTP, Flash-Next + DFlash2 and Flash-Next MTP. The last one uses HiDraft's QSA `sparse_index` mode.
- HiDraft is **lossless**:
  - **Byte-identical to native on cold prompts:** 27B DFlash2 and 27B MTP in default mode; 27B DSpark under `--enable-deterministic-inference`; RULER 64K 150/150 for 27B DFlash2, DSpark and MTP.
  - **Where byte parity is impossible** (8B, Flash-Next): native output itself changes when only the draft changes. A tie check shows every HiDraft token is the target's argmax or a near-tie, inside native's own variation.

**Where it helps**

| Drafter | Result |
|---|---|
| **DFlash / DFlash2** (sliding-window drafts) | Big far-context wins. 27B RULER 64K: τ 3.42 → 8.05, decode +35% to +265% per task. SPEED-Bench 32K: +12.7 ± 0.3% decode (code completion +11% to +20%). 8B 32K: +40% to +98%. Draft KV drops from 34.5 GB to a 2 GB ring, giving +59% target KV (27B) and +74% (Flash-Next). |
| **DSpark** (full-context draft) | A memory and concurrency win: +59% target KV, +50% concurrent long requests. Decode +3.9 ± 0.4% at 32K. Draft step stays flat; native's grows (up to 4.1x cheaper at 128K). Verify dominates the step, so end-to-end speed is near native. |
| **MTP** (27B) | Cheaper drafting at long context and high batch: draft step up to 2x cheaper at 64K–128K, +1.2 ± 0.2% aggregate at 32K / concurrency 16, −0.8% at concurrency 1. No memory change, no acceptance change. |
| **Flash-Next (QSA)** | DFlash2 gains acceptance (RULER 64K τ 3.21 → 3.64) and capacity (+74% KV, +62% concurrency). QSA's 4-token verify cap limits speedups. QSA MTP: neutral to slightly negative, since its native draft attention is already bounded. |

**What doesn't**
- **Short high-entropy prompts on Flash-Next DFlash2:** −5.5% decode at 1K–2K inputs, concurrency 1, confirmed over 3 runs (§7). Raising `recent` to 1,024–1,536 recovers most of it (appendix).
- **Concurrency above 32 long requests:** the default GPU staging pool has 32 groups, so further long requests fall back to the native window. This is the root cause of the DSpark τ dip under concurrency (§4).
- **The capacity gain doesn't become aggregate throughput** at 32K–64K on B200: decode there is KV-bandwidth-bound. It shows up as more concurrent requests and, in the decode-heavy test, lower queueing (§3.5).

**Recommended defaults** (documented in PR #11)

| Drafter | Recommendation |
|---|---|
| DFlash / DFlash2 | Enable for long context, especially code, RAG and quoting |
| DSpark | Enable for memory and concurrency |
| MTP | Optional at long context and high batch (27B-style heads); leave off for QSA MTP heads |
| EAGLE-3 | Far-context tasks only (H100 finding) |

## 2. Headline table

Native → HiDraft. "± " is the std over 3 runs for the repeated headline cells (SPEED-Bench 32K: concurrency 1 and 16; 8B is a single run). SPEED-Bench short is the mean over 11 categories at concurrency 1; ± is the spread across categories. RULER is the mean over 6 tasks; ± is the spread across tasks.

| Row | Draft KV ring (HiDraft) | Target KV tokens native → HiDraft | SPEED-Bench short: τ / decode Δ | SPEED-Bench 32K c1: τ / decode Δ | RULER 64K: τ / decode Δ | Draft GPU µs/step @32K bs8 | Agg tok/s @32K c16 | Max concurrent (capacity, 32K) |
|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B + DFlash2 | 2.04 GB (native draft KV 34.5 GB) | 1.81M → 2.87M (+59%) | 4.23 → 4.26 / +0.0 ± 0.6% | 3.67 → 4.13 / **+12.7 ± 0.3%** | **3.42 → 8.05 / +142 ± 96%** | 1264 → 1329 | 1608 ± 5 → 1659 ± 1 (+3.2 ± 0.3%) | 39 → 58 |
| Qwen3.8-27B + DSpark | 1.92 GB (native 35.1 GB) | 1.84M → 2.92M (+59%) | 3.85 → 3.80 / +0.9 ± 2.6% | 3.54 → 3.63 / +3.9 ± 0.4% | 5.29 → 5.38 / +8.9 ± 13.2% | **2036 → 1157** | 679 ± 7 → 686 ± 8 (+1.0 ± 2.2%) | 39 → 59 |
| Qwen3.8-27B + MTP | resident (11.2 GB, unchanged) | 2.95M → 2.95M | 2.88 → 2.87 / −1.1 ± 0.3% | 2.89 → 2.88 / −0.8 ± 0.3% | 3.68 → 3.67 / +1.3 ± 1.9% | 1962 → 1619* | 1862 ± 2 → 1884 ± 5 (+1.2 ± 0.2%) | n/a (no memory change) |
| Flash-Next + DFlash2 (QSA, 4 tok) | 2.04 GB (native 24.7 GB) | 1.30M → 2.26M (+74%) | 2.78 → 2.79 / −0.4 ± 1.5% | 2.60 ± 0.03 → 2.71 ± 0.03 / +2.5 ± 1.5% | 3.21 → 3.64 / +15.8 ± 15.3% | 767 → 782 | 1706 ± 11 → 1679 ± 34 (−1.6 ± 2.6%) | 26 → 42 |
| Flash-Next + MTP (QSA) | resident (3.2 GB, unchanged) | 1.69M → 1.69M | 2.84 → 2.83 / −0.8 ± 1.2% | 2.79 ± 0.04 → 2.75 ± 0.02 / −2.5 ± 0.8% | 3.69 → 3.64 / −2.5 ± 7.0% | 1980 → 1970* | 1681 ± 5 → 1665 ± 15 (−0.9 ± 0.6%) | n/a |
| Qwen3-8B + DFlash (supporting) | 2.04 GB (native 16.3 GB) | 0.85M → 0.96M (+12%) | 3.11 → 3.12 / −1.0 ± 0.2% | 1.55 → 2.53 / **+75.8%** (n=1) | not run (40K context) | not run | 894 → 1337 (+49.5%, n=1) | not run |

\* The EAGLE/MTP draft graph runs outside SGLang's `step[...]` profiler spans, so for MTP rows draft time is measured by elimination: GPU time between consecutive verifies that is not verify. That includes about 0.5–1 ms of inter-step overhead in both arms (`tools/between_verify.py`).

Target KV tokens are at `--context-length 131072 --mem-fraction-static 0.85` with default max running requests (from the smoke runs). The capacity runs use `--max-running-requests 128`, which reserves more per-request memory: 27B DFlash2 1.36M → 2.04M there.

## 3. Per-benchmark results

Full per-cell tables: [`report_tables.md`](report_tables.md). Plots: [`plots/`](plots/).

### 3.1 SPEED-Bench short (qualitative split, 11 categories, concurrency 1 and 8)

No short-context regression on any row. Per-user decode, HiDraft vs native, across all categories at concurrency 1 and 8:

| Row | Decode Δ mean | Range |
|---|---|---|
| 27B DFlash2 | −0.2% | −4.6% to +4.3% |
| 27B DSpark | +0.2% | −4.9% to +6.0% |
| 27B MTP | −1.3% | −3.4% to +0.8% |
| Flash-Next DFlash2 | −0.3% | −3.0% to +2.6% |
| Flash-Next MTP | −0.4% | −2.5% to +2.8% |
| 8B DFlash | −0.9% | −1.8% to +0.8% |

τ matches native within about ±0.1. Short prompts fit inside the 2,047-token budget, so the draft sees the same tokens.

### 3.2 SPEED-Bench throughput (1K–32K buckets × low/high entropy × concurrency)

Single runs except the repeated headline cells; single cells vary about ±5%.

| Row | Low entropy (code completion, sorting) | High entropy (books, writing) |
|---|---|---|
| 27B DFlash2 | +9% to +27% at 8K, +4% to +18% at 16K, +11% to +20% at 32K (every concurrency); aggregate +5% to +16% at 32K | −10% to +14% (noise) |
| 27B DSpark | about flat (−4% to +8%) | about flat |
| 27B MTP | about flat; +2.7% / +3.7% at 32K concurrency 16 | about flat |
| Flash-Next DFlash2 | +4% to +6% at 8K/16K, flat at 32K | **−5.5% at 1K/2K concurrency 1 (confirmed)**, flat elsewhere |
| Flash-Next MTP | −4% to +1% | −1% to +1% |
| 8B DFlash | +68% to +98% at 32K, +36% to +55% at 16K | +40% to +50% at 32K |

TTFT is 2–8% higher with HiDraft at long context: the prefill page pick runs during prefill.

Convention: AIPerf 0.13 SPEED-Bench loaders, dataset `sampling: shuffle`, seed `int(sha256("speedbench/<bucket>-<entropy>/c<conc>")[:8], 16)` (16K/low/c1 = 3772474077), greedy, `--osl 4096`, 16 requests at concurrency 1/4/8, 32 at 16, 64 at 32. The radix cache is flushed before every cell (all 479 flushes returned 200). τ = Δ`sglang:generation_tokens_total` / Δ`sglang:spec_verify_calls_total` from `/metrics`. The concurrency sweep was cut to 1/8/16 for 27B MTP HiDraft, 27B no-spec and all Flash-Next arms; every arm has 1/8/16.

![throughput vs concurrency 32K](plots/throughput_vs_concurrency_32k.png)
![tau vs context](plots/tau_vs_context.png)

### 3.3 RULER 64K (NIAH single / multi-key / multi-value, variable tracking, QA ×2; 25 samples each)

| Row | τ native → HiDraft | Decode Δ per task | Accuracy | Identical outputs |
|---|---|---|---|---|
| 27B DFlash2 | **3.42 → 8.05** | NIAH +130% to +265%, VT +121%, QA +35% / +52% | identical (1.00 ×4, 0.88, 0.64) | 150/150 |
| 27B DSpark | 5.29 → 5.38 | NIAH +2%, VT −4%, **QA +25% / +26%** | identical | 150/150 |
| 27B MTP | 3.68 → 3.67 | −1% to +3% | identical | 150/150 |
| Flash-Next DFlash2 | 3.21 → 3.64 | +3% to +39% | NIAH/VT identical; QA ±0.04–0.12 | 130/150 |
| Flash-Next MTP | 3.69 → 3.64 | −15% to +5% | QA ±0.04 | 136/150 |

For Flash-Next, a second **native** run differs from the first just as much: QA 0.84 vs 0.80 and 0.52 vs 0.56, with 12–25/25 identical outputs per task. HiDraft's τ is above both native runs on every task. RULER answers are short (about 10–50 tokens), so per-task decode speed is measured on few tokens; τ is the more robust figure. 8B was not run, since its context is 40K. RULER is greedy, so repeats give identical τ; the per-request spread is in the JSONs.

### 3.4 Draft-step / verify-step microbenchmark (torch profiler on the real server, 24 steps per cell)

![draft step vs context](plots/draft_step_vs_context.png)

| Drafter | Native draft step vs context | HiDraft |
|---|---|---|
| 27B DSpark | grows: batch 1 993 → 1,403 µs (4K → 128K); batch 8 1,248 → 4,760 µs; batch 32 1,767 → 4,890 µs at 32K | **flat**: ~945 / 1,157 / 1,548 µs; up to 4.1x cheaper |
| 27B MTP | grows: batch 8 1,577 → 3,247 µs at 128K; batch 32 3,352 → 6,570 µs at 64K | **flat**: ~1,090 / 1,615 / 3,410 µs; up to 2x cheaper. Whole step −6.5% at 64K batch 32, −7% at 128K batch 8 |
| 27B / Flash-Next DFlash2 | flat (2K sliding window) | flat, +1% to +5% (page gather) |
| Flash-Next MTP | flat (QSA sparse attention is bounded) | identical |

**Scorer overhead on the verify step:**

| Row | Overlap on (default) | Overlap off |
|---|---|---|
| 27B DFlash2 | +0.5% to +6.2% (128K batch 8) | +1.5% to +10.9% |
| 27B DSpark | ≤ +1.2% | ≤ +3.2% |
| Flash-Next DFlash2 | 0% to +4% | not run |
| 27B MTP | +0.5% to +7% | not run |

Capacity shows up here too: 64K at batch 32 runs only with HiDraft on 27B DFlash2/DSpark, and 32K at batch 32 runs only with HiDraft on Flash-Next DFlash2.

### 3.5 Capacity at equal GPU memory

N cold requests sent at once, sized at about 1.5x native's KV pool from the smoke runs (≈2x the `--max-running-requests 128` pool actually used). 3 runs each, with τ and throughput compared within each run.

| Row, input | N | KV pool native → HiDraft | Max running | Output tok/s Δ (paired) | TTFT p90 Δ | τ | Stage-pool fallback |
|---|---|---|---|---|---|---|---|
| 27B DFlash2, 32K + 2K out | 77 | 1.36M → 2.04M | 39 → 58 | +2.4 ± 1.9% | −2.8% | 3.94 → 4.00 | yes (58 > 32 groups) |
| 27B DFlash2, 64K + 2K | 40 | 1.36M → 2.04M | 20 → 30 | +2.8 ± 1.4% | −1.2% | 3.46 → 3.57 | no |
| 27B DSpark, 32K + 2K | 79 | 1.37M → 2.07M | 39 → 59 | 0.0 ± 1.7% | −0.6% | 3.14 → 3.04 | yes |
| 27B DSpark, 64K + 2K | 40 | 1.37M → 2.07M | 20 → 30 | +3.0 ± 0.5% | −1.0% | 3.00 → 3.08 | no |
| Flash-Next DFlash2, 32K + 2K | 55 | 0.94M → 1.47M | 26 → 42 | +4.6 ± 2.0% | +2.7% | 2.42 → 2.44 | yes |
| Flash-Next DFlash2, 64K + 2K | 28 | 0.94M → 1.47M | 13 → 21 | +4.8 ± 1.1% | +2.0% | 2.48 → 2.49 | no |
| **27B DFlash2, 32K + 8K out (decode-heavy, 2 runs)** | 77 | 1.36M → 2.04M | 36 → 55 (mean 28.7 → 39.5) | +0.4% / −2.7% | **−5% / −18%** | 5.04 → 5.00 | yes |
| **27B DSpark, 32K + 8K out (2 runs)** | 79 | 1.37M → 2.07M | 37 → 56 (mean 29 → 41) | −0.4% / −3.7% | **−10% / −12%** | 3.91 → 3.67 | yes |

No host-tier exhaustion occurred in any run; the only warnings are the GPU stage-pool fallback.

**What this shows.** HiDraft runs 50–62% more long requests at once in the same memory, and the decode-heavy runs show 38–43% more requests resident on average. But aggregate output throughput moves only 0–5%. At 32K–64K context on B200, decode is bound by reading every resident request's KV each step, so step time grows with batch and tokens/s saturates around 30 long requests. The capacity win shows up as headroom and lower queueing delay, not throughput. This differs from the H100 intuition and should be stated as such.

## 4. Investigation: DSpark τ drop under concurrency (H100 open issue)

**Root cause found: the default 32-group GPU staging pool.**

HiDraft gives each active long request one staging group, and the default is `min(max_running_requests, 32)` groups. Long requests beyond that fall back to the draft's native window, losslessly. For a full-context drafter like DSpark, that window is a big context loss, so τ drops.

27B DSpark, 32K, 79 requests, 59 running at once:

| Arm | Stage groups | τ (3 runs) | Output tok/s |
|---|---|---|---|
| Native | – | 2.47 / 4.07 / 2.87 | 461 / 588 / 497 |
| HiDraft, default | 32 | 2.39 / 3.90 / 2.82 (below native) | 463 / 577 / 504 |
| HiDraft, `stage_memory_mb: 3840` | 64 | **2.48 / 4.14 / 2.91 (≥ native)** | **469 / 593 / 517 (+1% to +4%)** |

The same test on 27B DFlash2 lifts τ slightly too (5.36 → 5.56 on run 2). The H100 runs logged stage pools of 16–17 groups with 20 requests running, which is the same mechanism.

**Fix: [PR #12](https://github.com/yahya010/sglang/pull/12).** The default now holds up to 64 long requests within a quarter of the free GPU memory, never fewer than 32 (≈60 MiB per group on 27B). Re-run with the new default, no override: 64 groups, no fallback, τ 2.55 / 4.05 / 2.91 (native 2.47 / 4.07 / 2.87), 479 / 584 / 513 tok/s (native 461 / 588 / 497). The KV pool is unchanged (2.04M tokens).

## 5. Parity

All parity results: [`results/parity_phase2.md`](results/parity_phase2.md) (byte comparisons) and [`tie/`](tie/) (tie checks).

| Row | Result |
|---|---|
| 27B DFlash2, 27B MTP | Byte-identical on 5 cold prompts (short, 16K/32K code and story) and on RULER 64K (150/150). |
| 27B DSpark | Native is run-to-run deterministic, but its variable-width verify isn't batch-invariant. Byte-identical under `--enable-deterministic-inference` (5/5) and on RULER 64K in default mode (150/150). The tie check is within native's spread. |
| 8B DFlash / DSpark | Native 8B DFlash isn't run-to-run deterministic. In deterministic mode, native output changes when only the draft length changes (16 vs 8), at the same positions where HiDraft's differs. Tie check: every token of every arm is within 0.5 nats of the no-spec argmax (bf16 ties), with no arm > 1 nat. |
| Flash-Next DFlash2 / MTP | Native isn't deterministic, and even in deterministic mode its output changes with draft length (4/3/2 tokens). Native spec ≠ no-spec. Tie check: HiDraft's margins sit inside native's own variants. |

The tie check teacher-forces each arm's output through a no-spec server and records margin = top-1 logprob − emitted-token logprob. Its 27B margins (≤ about 1.9 nats in all arms) reflect the NVFP4 + FP8-KV no-spec vs verify kernel difference, the same for native and HiDraft.

## 6. Memory overhead

| Row | GPU: draft KV native → HiDraft ring + stage | Pinned host per rank | Pin time at startup |
|---|---|---|---|
| 27B DFlash2 | 34.5 GB → 2.04 + 1.92 GB | 38.4 GiB | 15.0 s |
| 27B DSpark | 35.1 GB → 1.92 + 1.92 GB | 69.7 GiB | 3.8 s |
| Flash-Next DFlash2 | 24.7 GB → 2.04 + 1.92 GB | 26.5 GiB | 4.2 s |
| 8B DFlash | 16.3 GB → 2.04 + 1.92 GB | 22.8 GiB | 1.3 s |
| 27B / Flash-Next MTP | 11.2 / 3.2 GB, resident (unchanged) | – | – |

All at 128K context (8B at 40K). The host link is PCIe Gen5 x16 per GPU (no C2C). Host RAM is 3 TB; the host pool auto-sizes to the target KV capacity +25%, capped at a quarter of host RAM per rank.

## 7. Regressions and caveats

- **Flash-Next DFlash2, short high-entropy prompts:**
  - −5.5% decode at 1K and 2K inputs, concurrency 1, 3 runs each (τ about −0.1).
  - Hypothesis: HiDraft keeps a 512-token recent window, while this drafter natively attends to the last 2,048.
  - Confirmed by ablation: `recent` 1,024–1,536 recovers most of it (−1% to −3%) without losing the 32K gains on Flash-Next; see the appendix.
  - 27B DFlash2 doesn't show this.
- **Flash-Next DFlash2 at 32K, concurrency 16:** aggregate −1.6 ± 2.6%, within noise. Flash-Next MTP SPEED-Bench 32K: −2.5 ± 0.8%.
- **27B MTP at concurrency 1:** −0.8 ± 0.3% (32K) and −1.1% on short prompts. Drafting overhead isn't recovered at batch 1.
- **TTFT:** 2–8% higher at long context (prefill pick).
- **Stage-pool cap:** above 32 concurrent long requests, HiDraft falls back to the native window (§4).
- **Capacity doesn't raise throughput** at 32K–64K on B200 (§3.5).
- **Engine non-determinism:** 8B and Flash-Next native outputs aren't stable under draft changes, so byte parity can't be claimed there (§5).
- **DSpark is slow on B200 in both arms** (27B DSpark 32K capacity: 515 vs 1,315 tok/s for DFlash2), mostly in its prefill path. Not HiDraft-related.
- **27B MTP draft KV isn't small** (11.2 GB at 128K) and HiDraft keeps it resident. A ring for MTP heads could free about 10 GB (future work).
- **SPEED-Bench throughput cells are single runs except the headline cells,** with ±5% cell noise.

## 8. QSA / Flash-Next findings

- **Does it work?** Yes. Both QSA paths ran end to end for the first time:
  - **Flash-Next + DFlash2:** the scorer correctly picks full-attention layer 27 (`pick_layer=27 (24/2 heads x 256)`) on the hybrid QSA / linear-attention target.
  - **Flash-Next + MTP:** engages `sparse_index` mode, rewriting the MTP head's `topk_indices` from target-guided pages.
- **What had to be fixed:**
  - Native DFlash crashed on Qwen4-Exp during warmup: its decoder layers ignored the capture hook and the model never returned aux hidden states. PR #7 ports the capture patch shipped with `incoai/Qwen3.8-Flash-Next-DFlash2`.
  - Configuration: on B200, SGLang picks the QSA attention backend, which caps verify at 4 draft tokens. The H100 run used `fa3` (dense, bypassing QSA) with 8. B200 uses the model card's recipe: QSA, 4 tokens, `--linear-attn-verify-backend triton --mamba-ssm-dtype bfloat16`. HiDraft doesn't touch the target's QSA path.
- **Does it help?**
  - **DFlash2:** acceptance at long context (RULER 64K τ 3.21 → 3.64, decode up to +39%) and capacity (+74% KV, +62% concurrency). Small or neutral on SPEED-Bench; −5.5% on short prose.
  - **MTP:** no. The QSA head's draft attention is already bounded by its own indexer, so HiDraft has nothing to save; neutral to −2.5%.
- **Parity:** native Flash-Next isn't deterministic across draft changes (§5), so losslessness is shown by tie check.

## 9. Bugs found and fixed (all merged into `feat/hidraft` except #11)

| PR | Fix |
|---|---|
| [#6](https://github.com/yahya010/sglang/pull/6) | HiDraft refused to start with built-in MTP heads: NEXTN is aliased to EAGLE, so `compact_rope=auto` treated MTP as EAGLE-3. Plus an indirect-import cleanup. |
| [#7](https://github.com/yahya010/sglang/pull/7) | Native: Qwen4-Exp (Flash-Next) never returned DFlash target features. Capture fix and nightly B200 test. |
| [#8](https://github.com/yahya010/sglang/pull/8) | The silent fallback to the full draft KV pool when the draft backend has no ring path is now a warning naming the fix. |
| [#9](https://github.com/yahya010/sglang/pull/9) | Dropped EAGLE tree drafting (`BRANCH_MODE`); `--speculative-eagle-topk > 1` is rejected at launch. |
| [#10](https://github.com/yahya010/sglang/pull/10) | DSpark drafts automatically get a ring-capable draft backend (`fa4` on sm100, `fa3` on sm90). On B200 it inherited `triton` and HiDraft freed no memory. |
| [#11](https://github.com/yahya010/sglang/pull/11) (open) | Docs: when to enable HiDraft per drafter. |
| [#12](https://github.com/yahya010/sglang/pull/12) (open) | The default GPU stage pool holds up to 64 long requests (was 32); this fixes the DSpark τ drop under concurrency (§4). |

Harness bugs found along the way are documented in the commit history: the profiler endpoint needs an admin key on this build, the environment wasn't propagated by queue restarts, and a monitor false alarm.

## 10. Comparison with H100

| Item | H100 (80 GB, 64K ctx) | B200 (183 GB, 128K ctx) |
|---|---|---|
| 27B DFlash2 draft KV | 10.74 → 1.67 GB, KV +59% | 34.5 → 2.04 GB, KV +59% |
| 27B DSpark draft KV | 10.98 → 1.67 GB, KV +59% | 35.1 → 1.92 GB, KV +59% |
| 8B DFlash KV | +12% | +12% |
| 27B DFlash2 far-context | code edit 16K/32K: +82% / +90% (τ 4.3 → 7.8) | RULER 64K: τ 3.4 → 8.1, decode +35% to +265%; SPEED-Bench 32K code completion +11% to +20% |
| 27B DFlash2 short | ±0% | ±0% (SPEED-Bench short 0.0 ± 0.6%) |
| 8B DFlash 32K | +50% (τ 1.33 → 1.98) | +40% to +98% (τ 1.66 → 2.91 low entropy) |
| 27B DSpark | +1% to +28% | +1% to +4% at 32K; RULER QA +25% |
| 27B DFlash2 capacity | 13 → 19 concurrent (24 × 32K), +6% tok/s | 39 → 58 concurrent (77 × 32K), +2.4% tok/s |
| DSpark τ under concurrency | 4.67 → 4.37 (cause unknown) | same effect; **root cause: stage pool (16–17 groups on H100, 32 on B200)**; fixed by a larger pool |

Notes:
- The workloads differ: H100 used ad-hoc quote/code-edit prompts; B200 uses SPEED-Bench and RULER. Compare directions, not percentages.
- The NVFP4 targets are the same checkpoints. H100 ran them at 64K context, B200 at 128K.
- Flash-Next differs: H100 used `fa3` (dense) with 8 tokens; B200 uses QSA with 4.

## 11. Drafted replacement sections for PR #1 and RFC #2 (not published)

See [`DRAFT_PR1_RFC2.md`](DRAFT_PR1_RFC2.md). Generated from the JSONs. For you to review and paste.

## 12. Reproduction

**Versions:**
- Hardware: NVIDIA B200 ×8 (183 GB), driver 595.91.07 (CUDA 13.2 driver API), PCIe Gen5 x16, 2× AMD EPYC 9575F, 3 TB RAM, Linux 6.8.0-142.
- Software: Python 3.12.3, torch 2.14.1+cu130, Triton 3.8.0, flashinfer 0.7.5.post1, sglang-kernel 0.4.11, pip `nvidia-cuda-nvcc` 13.0.88, AIPerf 0.13.0.

**Code:**
- Benchmark build: `yahya010/sglang@b200/integration` = `132e0cd144` (`feat/hidraft` 7bcb561bba + #6, #7, #8; #9 and #10 don't change benchmarked behaviour because DSpark passes `fa4` explicitly).
- `feat/hidraft` after the merges: `097e019d31`.
- Harness: `hidraft-bench` (this folder).

**Environment:** `env.sh` (all caches and temp files on `/data`), `build_venv.sh` (venv with the CUDA 13 pip toolkit and a `CUDA_HOME` shim; Rust radix-tree extension only).

**Data:**
- SPEED-Bench v1.1: NVIDIA `Model-Optimizer/examples/specdec_bench/prepare_data.py --dataset speed --config all` (commit d63def4), then `tools/speedbench_to_jsonl.py`.
- RULER: `NVIDIA/RULER@db43f92`, `tools/ruler_gen.sh` (seed 42, 25 samples, HF tokenizer).

**Server flags (both arms; HiDraft adds `--enable-hidraft`):**

| Model | Flags |
|---|---|
| All | `--trust-remote-code --mem-fraction-static 0.85 --max-running-requests 64` (128 for capacity) |
| 27B / Flash-Next | `--context-length 131072` (139264 for the microbenchmark) |
| 8B | `--context-length 40960` |

| Drafter | Flags |
|---|---|
| 27B DFlash2 | `--speculative-algorithm DFLASH --speculative-draft-model-path incoai/Qwen3.8-27B-DFlash2 --speculative-num-draft-tokens 16` |
| 27B DSpark | `--speculative-algorithm DSPARK --speculative-draft-model-path RadixArk/Qwen3.8-27B-DSpark --speculative-draft-attention-backend fa4` |
| MTP | `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4` |
| Flash-Next (all arms) | `--linear-attn-verify-backend triton --mamba-ssm-dtype bfloat16` |
| Flash-Next DFlash2 | `--speculative-algorithm DFLASH --speculative-draft-model-path incoai/Qwen3.8-Flash-Next-DFlash2 --speculative-num-draft-tokens 4 --speculative-draft-model-quantization unquant --speculative-draft-attention-backend trtllm_mha` |
| 8B | `--speculative-algorithm DFLASH --speculative-draft-model-path z-lab/Qwen3-8B-DFlash-b16`, or `DSPARK … deepseek-ai/dspark_qwen3_8b_block7 --speculative-draft-attention-backend fa4` |

**Running it:**
- Exact commands are in `jobs_*.tsv`, run by `run_queue.py`. Runners: `smoke.py` / `parity.py` / `tie_check.py`, `bench_speed.py`, `bench_ruler.py`, `bench_micro.py`, `bench_capacity.py`.
- Regenerate: `python summarize_b200.py && python make_headline.py > headline.md`.

## 13. Not run, and why

- **LongBench code:** dropped by decision.
- **RULER below 64K:** cut to 64K only by decision.
- **8B DSpark matrix, 8B no-spec, 8B microbenchmark / capacity / RULER:** 8B was cut to the DFlash pair after the smoke stage, and RULER 64K exceeds its 40K context.
- **EAGLE-3:** excluded from the matrix by decision (supported; H100 caveat stands).
- **SPEED-Bench concurrency 4 and 32** for 27B MTP HiDraft, 27B / Flash-Next no-spec and all Flash-Next arms: cut to 1/8/16 for time.
- **Flash-Next DFlash2 at 8 draft tokens:** QSA allows at most 4; dense `fa3`/`trtllm` was rejected as unrepresentative.
- **3 repeats:** only for the headline cells (SPEED-Bench 32K at concurrency 1/16, short-prose recheck, capacity). Other throughput cells are single runs; RULER is greedy-deterministic (repeats identical) except on Flash-Next, which has a second native run.
- **Microbenchmark overlap-off:** only 27B DFlash2 and DSpark.
- **No-spec baseline for 8B; MTP capacity:** MTP has no memory change.
- **Tree drafting:** removed (#9).

## Appendix: recent-window ablation (Flash-Next DFlash2)

Hypothesis for the short high-entropy regression: HiDraft keeps a 512-token recent window, while this drafter natively attends to the last 2,048 tokens. Test: the same budget (auto = 2,047) with `--hidraft-config '{"recent": 1024}'` or `1536`, at concurrency 1. Default and native use 3 runs where repeated; the ablation uses 2 runs. The table shows per-user decode vs native.

| Input | Default `recent` 512 | `recent` 1,024 | `recent` 1,536 |
|---|---|---|---|
| 1K high entropy | −5.5% (τ 2.68 → 2.58) | −2.1% (τ 2.66) | −3.3% (τ 2.62) |
| 2K high entropy | −5.5% (τ 2.58 → 2.49) | −1.7% (τ 2.57) | −0.9% (τ 2.58) |
| 1K low entropy | −4.7% (n=1) | −5.4% | −3.1% |
| 2K low entropy | +3.6% (n=1) | −0.2% | −0.4% |
| 32K high entropy | +2.4% | +2.0% | +3.9% |
| 32K low entropy | +2.5% | +2.6% | +3.2% |

**Findings:**
- **Confirmed:** a larger recent window recovers most of the short-prose gap. τ returns to native level, and decode moves from −5.5% to −1% to −3%. On Flash-Next it keeps the 32K gains, or improves them slightly.
- **Default unchanged on purpose:** with the 2,047-token budget, `recent` 1,536 leaves only 511 far tokens. That's harmless here (QSA caps verify at 4 tokens), but it could cut the far-context gains on 27B DFlash2 (RULER 64K τ 3.4 → 8.1). That wasn't tested.

**Suggested next step:** run 27B DFlash2 RULER 64K and SPEED-Bench 32K with `recent` 1,024. If the far-context gains hold, make the default `recent` scale with the drafter's native window, or raise the budget for sliding-window drafts.

## 14. Multi-GPU (tensor parallelism) check

Run on `feat/hidraft@4c5e63d763` (all of #6–#12 merged): smoke and parity on the same 5 cold prompts, native vs HiDraft at the same TP size. TP1 vs TP2 native outputs differ from each other, because the reduction order changes, so parity is compared within a TP size.

| Row | TP | Parity | τ native → HiDraft (short / 16K code / 16K story / 32K code / 32K story) | Per-GPU memory (HiDraft) |
|---|---|---|---|---|
| 27B + DFlash2 | 2 | **OK 5/5 byte-identical** | 4.74→4.79 / 4.16→5.69 / 2.78→2.93 / 4.03→5.95 / 3.07→3.46 | ring 1.02 GB, stage 49 groups (1.47 GiB), host 61.3 GiB |
| 27B + DFlash2 | 4 | **OK 5/5 byte-identical** | 6.10→6.02 / 3.33→3.88 / 2.99→3.39 / 4.23→6.74 / 3.22→3.68 | ring 0.51 GB, stage 49 groups (735 MiB), host 30.7 GiB |
| Flash-Next + DFlash2 (QSA) | 2 | diverges from token 7–192 (Flash-Next native non-determinism, as at TP1) | 3.01→3.35 / 2.55→2.96 / 2.28→2.33 / 3.01→3.44 / 2.47→2.54 | ring 1.02 GB, stage 49 groups |
| Flash-Next + MTP (QSA, `sparse_index`) | 2 | diverges (as at TP1) | 3.26→3.41 / 3.26→3.51 / 2.39→2.32 / 3.44→3.08 / 2.50→2.37 | resident |

On every TP run the scorer used the tensor-parallel symmetric-memory reduction (`tp=N (symm=True)`), and every rank picked the same layer and budget. Per-GPU draft memory scales as 1/TP. The auto stage pool (#12) picked 49 groups, capped by max running requests (48, plus one).

## 15. `recent` window on 27B DFlash2 (follow-up to the Flash-Next ablation)

Same budget (2,047) with `recent` 1,024 instead of 512:
- **RULER 64K:** all 150 outputs byte-identical, accuracy identical. Overall τ is 8.05 with the default vs **7.76** with 1,024, mostly from variable tracking (decode +121% → +81% vs native). NIAH and QA are about unchanged.
- **SPEED-Bench 16K/32K** (concurrency 1 and 16, single runs): the same as the default within noise (e.g. 32K low entropy, concurrency 1: +19.8% vs +20.2%).

**Decision:** keep the default `recent` at 512. It protects far-context gains, the main reason to enable HiDraft. `recent` 1,024 is a per-deployment option for mostly short, high-entropy chat; it recovers Flash-Next DFlash2's short-prose dip, −5.5% to about −2%.

## 16. Parallelism compatibility (feat/hidraft@9c90580d9a)

| Mode | HiDraft | Evidence |
|---|---|---|
| Tensor parallelism (`--tp-size`) | ✅ supported | TP2 / TP4 27B DFlash2 byte-identical to native (5/5); Flash-Next DFlash2 / MTP at TP2 run normally. The scorer reduces across ranks with symmetric memory (`tp=N (symm=True)`). Per-GPU draft memory scales as 1/TP. |
| Expert parallelism (`--ep-size`, MoE) | ✅ supported | Flash-Next DFlash2 TP2 + EP2: HiDraft attaches and runs all prompts with no errors. Outputs diverge as at TP1 (Flash-Next native non-determinism). |
| Data-parallel replicas (`--dp-size`, no DP attention) | ✅ supported | 27B DFlash2 `--dp-size 2`: byte-identical to native (5/5); τ gains as at TP1 (32K code 4.79 → 6.56). |
| DP attention (`--attn-dp-size`) | ❌ rejected at launch | "--enable-hidraft does not support DP attention yet." Ranks hold different requests, so the scorer's cross-rank reduction and per-request tables would need per-attention-group handling. |
| PD disaggregation (`--disaggregation-mode prefill/decode`) | ❌ rejected at launch | "...does not support PD disaggregation yet." The prefill pick and the host-tier draft pages are built on the prefill node and not transferred. |
| Decode / attention context parallelism (`--dcp-size`, `--attn-cp-size`) | ❌ rejected at launch | One request's sequence is sharded across ranks; the scorer reads the whole context locally. |
| Pipeline parallelism (`--pp-size`) | ❌ rejected at launch | HiDraft's guard covers all drafters; for DFlash, native SGLang already refuses PP outside PD prefill. |
| EAGLE tree drafting (`--speculative-eagle-topk > 1`) | ❌ rejected at launch | Removed in #9; MTP, DFlash and DSpark draft chains. |

Every unsupported mode fails fast with a clear error at argument resolution, before any model loads. The logs are in `parallel/reject_*.log`.

## 17. HiCache (`--enable-hierarchical-cache`) compatibility

Qwen3-8B + DFlash (z-lab b16), B200 TP1, `--mem-fraction-static 0.2 --max-running-requests 8 --enable-hierarchical-cache --hicache-ratio 4 --hicache-write-policy write_through`. `hicache_check.py`: 8 distinct 30K-token prompts (more than the GPU KV pool holds), then the first 4 again, each reloading 29,952 cached tokens from HiCache's host pool. Greedy, 128 tokens. Results in `hicache/`.

| Arm | First-pass τ (req 0–3) | Repeat τ (host reload) |
|---|---|---|
| Native DFlash + HiCache | 1.29 / 1.25 / 1.23 / 1.14 | 1.27 / 1.20 / 1.22 / 1.14 |
| HiDraft + HiCache, feat/hidraft@97529d9a42 (2,528 draft host pages) | 1.66 / 1.56 / 1.66 / 1.64 | 1.52 / 1.36 / 1.52 / 1.62 |
| HiDraft + HiCache, `host_memory_gb: 12` (5,778 pages) | same | 1.58 / 1.52 / 1.58 / 1.62 |
| HiDraft + HiCache, PR #15 default (10,110 pages) | same | 1.58 / 1.52 / 1.58 / 1.62 |
| HiDraft, GPU-resident prefix hit (no HiCache) | same | 1.58 / 1.52 |

- Correct and stable in every arm: output text identical to native, servers alive, 0 CUDA errors or tracebacks. With HiDraft on, HiCache skips its SIDECAR draft host pool (native allocates 9.5 GB for it), so nothing is allocated twice.
- The gap before #15: HiDraft's draft prefix cache was sized from the GPU KV pool and capped at the live requests' pages, so it evicted draft pages of prefixes HiCache still held. #15 sizes it from HiCache's host capacity (ratio 4: 517,632 estimated vs 517,696 allocated tokens; `--hicache-size 30`: ~203.4K vs 203,456).
- The small remaining dip on a prefix hit also happens natively, so it is not caused by HiDraft or HiCache.
- Test pitfall: a first version sent 16 × 30K prompts, which overflowed HiCache's host pool (ratio 2), so nothing was reusable and every arm showed 0 cached tokens.
- Not covered: HiCache storage backends (file / Mooncake / 3FS) do not hold HiDraft draft pages; see the RFC follow-up on HiCache integration.
