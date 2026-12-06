# HiDraft benchmark harness (not for merge)

This folder lives only on the `hidraft-bench` branch. It holds the ad-hoc harness and raw results behind
the tables in PR #1 / RFC #2. Do not merge it into `feat/hidraft`.

Paths inside the scripts are from the original H100 node (`/ephemeral/hidraft/...`, `~/venv-sgl`,
`~/models/vp_longtext.txt`); adapt them to your machine.

| File | What it does |
|---|---|
| `bench.py` | Launches one sglang server arm and runs a workload suite (`WORKLOADS` unset = base suite, `far`, `capacity`). Streams greedy generations; decode tok/s excludes time to first token; τ = completion tokens / `spec_verify_ct`. Writes `<name>.json`. |
| `run_matrix.py` | Queues all arms (no-spec, native, `orig` = PR #1's first commit 75e9e355, `new` = current) over a GPU pool, one TP1 server per GPU. |
| `summarize.py`, `summarize_far.py` | Markdown tables from the JSONs. |
| `results_md.py` | Renders the results section used in PR #1 / RFC #2. |
| `repeat_bs8.py` | Repeats the short bs=8 aggregate 5x on one arm (mean ± std). |
| `smoke_e2e.py` | Quick server on/off check: short / 6K / 12K prompts, radix repeat, multi-turn turn 2; greedy text and τ. |
| `PLAN.md` | The remaining work plan. |
| `h100_results/` | Raw H100 JSONs: `results` (base suite), `results_far` (quote/code/capacity), `results_capacity` (decode-heavy overload, auto-sized tier), `results_bs8` (5x repeats), `results_ablation` (EAGLE-3 compact_rope off), `*_v1` (runs before the auto-sizing change). |

Base suite: short bs1 (3 prompts), short bs8 (8 concurrent), 16K x2, 32K x1, 16K radix repeat, multi-turn
(turn 1 prompt + output + question), 16 concurrent long prompts. Long prompts are cut by token count from a
book-length text file; code prompts are concatenated SGLang source.
