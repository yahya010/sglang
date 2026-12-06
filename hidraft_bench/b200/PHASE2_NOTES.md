# B200 Phase 2: smoke and parity (2026-12-06)

Hardware: 8x NVIDIA B200 (183 GB), driver 595.91.07, TP1 per server. Fork: `b200/integration`
(`feat/hidraft` 7bcb561 + PR #6 + `fix/qwen4-exp-dflash-capture`). torch 2.14.1+cu130, triton 3.8.0,
flashinfer 0.7.5.post1, sglang-kernel 0.4.11. All arms: `--context-length 131072 --mem-fraction-static 0.85`.
Greedy, 512 new tokens, cold prompts from SPEED-Bench (short coding; 16K/32K code and story). Reproduce:
`smoke.py` per arm, then `parity_phase2.sh` (output: `results/parity_phase2.md`).

| Row | Parity vs native | Notes |
|---|---|---|
| 27B DFlash2 (16 draft tokens) | OK 5/5 | 32K code tau 4.74 -> 6.56 |
| 27B MTP (NEXTN 3/1/4) | OK 5/5 (after PR #6) | no tau gain |
| 27B DSpark | OK 5/5 under `--enable-deterministic-inference`; default mode diverges | native is run-to-run deterministic but its variable-width verify is not batch invariant, so different drafts give different verify shapes and numerics |
| Flash-Next MTP (QSA, sparse_index) | short prompt matches; long prompts diverge | native output changes with draft length alone (4 vs 3 vs 2 draft tokens, deterministic mode), at the same positions HiDraft diverges; native spec != no-spec too |
| Flash-Next DFlash2 (QSA, 4 tokens) | diverges (same cause as MTP) | needed the Qwen4-Exp capture fix to run at all |

Fixes: PR #6 (MTP compact_rope), `fix/qwen4-exp-dflash-capture` (Qwen4-Exp DFlash features).
B200 backend note: DSpark's draft backend auto-resolves to `triton`, which has no ring path, so HiDraft
silently fell back to the full resident draft pool. Pass `--speculative-draft-attention-backend fa4`
(both arms) to get the ring.
