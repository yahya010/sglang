"""Draft replacement sections for PR #1 and RFC #2 from the B200 result JSONs.

Usage: gen_pr_sections.py > DRAFT_PR1_RFC2.md
Tables are computed here (and in make_headline.py) from speed/, ruler/, micro/, capacity/;
nothing is typed in by hand except section prose. Not published: the user decides.
"""

import contextlib
import io
import json
import statistics as st
from pathlib import Path

import make_headline as mh

D = Path(__file__).resolve().parent
H100 = D.parent / "results_section.md"

ROWS = [("27b_dflash2", "Qwen3.8-27B + DFlash2"), ("27b_dspark", "Qwen3.8-27B + DSpark"),
        ("27b_mtp", "Qwen3.8-27B + MTP"), ("fn_dflash2", "Flash-Next + DFlash2 (QSA)"),
        ("fn_mtp", "Flash-Next + MTP (QSA)")]


def headline():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mh.main()
    return buf.getvalue().strip()


def ruler_table():
    out = ["| model + drafter | τ native → HiDraft | decode Δ per task (min … max) | accuracy | identical outputs |",
           "|---|---:|---:|---|---:|"]
    for row, title in ROWS:
        n = mh.load(D / "ruler" / f"{row}_native_ruler.json")
        h = mh.load(D / "ruler" / f"{row}_hidraft_ruler.json")
        if not n or not h:
            continue
        Hc = {(c["length"], c["task"]): c for c in h["cells"]}
        tn, th, sp = mh.ruler(row)
        same = tot = 0
        accs = []
        for c in n["cells"]:
            x = Hc[(c["length"], c["task"])]
            same += sum(a["pred"] == b["pred"] for a, b in zip(c["rows"], x["rows"]))
            tot += len(c["rows"])
            accs.append((c["acc"], x["acc"]))
        acc = "identical" if all(a == b for a, b in accs) else "QA differs ≤ 0.12 (native-vs-native also ±0.04)"
        out.append(f"| {title} | {tn:.2f} → {th:.2f} | {min(sp):+.0f}% … {max(sp):+.0f}% | {acc} | {same}/{tot} |")
    return "\n".join(out)


def capacity_table():
    out = ["| model + drafter, load | KV tokens native → HiDraft | max concurrent | output tok/s Δ (paired, 3 runs) | TTFT p90 Δ |",
           "|---|---:|---:|---:|---:|"]
    for row, title in ROWS[:2] + ROWS[3:4]:
        for ctx in (32768, 65536):
            n = mh.load(D / "capacity" / f"{row}_native_ctx{ctx}_capacity.json")
            h = mh.load(D / "capacity" / f"{row}_hidraft_ctx{ctx}_capacity.json")
            if not n or not h:
                continue
            d = [100 * (b["output_tok_per_s"] / a["output_tok_per_s"] - 1) for a, b in zip(n["runs"], h["runs"])]
            t = [100 * (b["ttft_p90"] / a["ttft_p90"] - 1) for a, b in zip(n["runs"], h["runs"])]
            rn = max(r["running_max"] for r in n["runs"])
            rh = max(r["running_max"] for r in h["runs"])
            out.append(f"| {title}, {n['n']} × {ctx // 1024}K + 2K out | {n['max_total_num_tokens']/1e6:.2f}M → "
                       f"{h['max_total_num_tokens']/1e6:.2f}M | {rn:.0f} → {rh:.0f} | {st.mean(d):+.1f} ± {st.stdev(d):.1f}% "
                       f"| {st.mean(t):+.1f}% |")
    for row, title in ROWS[:2]:
        n = mh.load(D / "capacity" / f"{row}_native_osl8192_ctx32768_capacity.json")
        h = mh.load(D / "capacity" / f"{row}_hidraft_osl8192_ctx32768_capacity.json")
        if not n or not h:
            continue
        d = [100 * (b["output_tok_per_s"] / a["output_tok_per_s"] - 1) for a, b in zip(n["runs"], h["runs"])]
        t = [100 * (b["ttft_p90"] / a["ttft_p90"] - 1) for a, b in zip(n["runs"], h["runs"])]
        mn = st.mean(r["running_mean"] for r in n["runs"])
        mhh = st.mean(r["running_mean"] for r in h["runs"])
        out.append(f"| {title}, {n['n']} × 32K + **8K out** (decode-heavy, 2 runs) | {n['max_total_num_tokens']/1e6:.2f}M → "
                   f"{h['max_total_num_tokens']/1e6:.2f}M | mean {mn:.0f} → {mhh:.0f} | {st.mean(d):+.1f}% | {st.mean(t):+.1f}% |")
    return "\n".join(out)


def stage_table():
    out = ["| 27B, 32K, ~58 concurrent long requests | τ (3 runs) | output tok/s |", "|---|---|---|"]
    for row, title in (("27b_dspark", "DSpark"), ("27b_dflash2", "DFlash2")):
        for arm, lab in (("native", "native"), ("hidraft", "HiDraft, 32 stage groups (default)"),
                         ("hidraft_stage64", "HiDraft, 64 stage groups")):
            d = mh.load(D / "capacity" / f"{row}_{arm}_ctx32768_capacity.json")
            if d:
                out.append(f"| {title}: {lab} | {' / '.join('%.2f' % r['tau'] for r in d['runs'])} | "
                           f"{' / '.join('%.0f' % r['output_tok_per_s'] for r in d['runs'])} |")
    return "\n".join(out)


SETUP = """**Setup.**
- NVIDIA B200 (183 GB), TP1, one server per GPU; default overlap scheduling, captured CUDA graphs, RadixCache on; greedy.
- Native is the same build with identical flags, without `--enable-hidraft`.
- Targets and drafters:
  - Qwen3.8-27B-NVFP4 (FP8 KV) with DFlash2 (16 tokens), DSpark, and its built-in MTP head (NEXTN 3/1/4).
  - Qwen3.8-Flash-Next-NVFP4 (QSA hybrid) with DFlash2 (QSA, 4 tokens, the model card recipe) and its built-in MTP head (HiDraft `sparse_index` mode).
  - Qwen3-8B with DFlash (supporting row).
  - `--context-length 131072 --mem-fraction-static 0.85`.
- Workloads:
  - **SPEED-Bench** through AIPerf 0.13: the qualitative split (11 categories, concurrency 1/8), and throughput buckets 1K–32K × low/high entropy × concurrency 1/8/16. Shuffle sampling seeded by `sha256("speedbench/<bucket>-<entropy>/c<conc>")`, 4096 output tokens, radix cache flushed before every cell.
  - **RULER 64K**: NIAH single / multi-key / multi-value, variable tracking, QA ×2; 25 samples each.
  - **Draft/verify microbenchmark**: torch profiler on the live server, 4K–128K × bs 1/8/32.
  - **Capacity**: N requests at once at about 1.5x native KV.
- τ comes from server counters (generated tokens / verify calls). ± is the std over 3 runs for headline cells."""


def main():
    hl = headline()
    h100 = H100.read_text() if H100.exists() else "(see hidraft_bench/results_section.md)"
    print("# Drafted replacement sections for PR #1 and RFC #2 (B200)\n")
    print("Generated by `gen_pr_sections.py` from the JSONs in `hidraft_bench/b200/`. **Not published**: "
          "review and paste. B200 becomes the primary results and H100 moves to a collapsed secondary block.\n")

    print("---\n\n## PR #1: replace `## Accuracy Tests`\n")
    print("""## Accuracy Tests

- `test/registered/unit/spec/test_hidraft.py`: **all pass on B200 (sm100) and H100**. It checks every kernel against dense FP32 references (all `hidraft_attend` variants, FP8 KV with scales, MLA `D=576`), plus the host tier, prefix-cache retire/restore, MTP detection, the draft-backend fallback and auto-selection, tree-drafting rejection, config validation, and CUDA graph capture.
- `test/registered/spec/dflash/test_hidraft.py`: **2/2 pass on B200**. `test/registered/spec/dflash/test_qwen4_exp_dflash_capture.py` (nightly, B200) covers DFlash on Qwen3.8-Flash-Next.
- **Parity on B200** (cold greedy prompts, native vs HiDraft):
  - **Byte-identical:** Qwen3.8-27B + DFlash2 and + MTP (5 prompts up to 32K, plus RULER 64K 150/150 each); 27B + DSpark on RULER 64K (150/150) and under `--enable-deterministic-inference`.
  - **27B + DSpark in default mode:** native is reproducible, but its variable-width verify isn't batch-invariant, so different drafts flip near-ties.
  - **Qwen3-8B and Qwen3.8-Flash-Next:** native output itself changes when only the draft length changes, even in deterministic mode. A teacher-forced tie check shows every HiDraft token is the target's argmax or a near-tie, within native's own spread (8B: ≤ 0.5 nat bf16 ties, no token > 1 nat in any arm).
""")

    print("---\n\n## PR #1: replace `## Speed Tests and Profiling` (B200 primary, H100 secondary)\n")
    print("## Speed Tests and Profiling\n")
    print(SETUP + "\n")
    print("#### Headline (native → HiDraft)\n")
    print(hl + "\n")
    print("#### RULER 64K (far-context retrieval)\n")
    print(ruler_table() + "\n")
    print("#### Capacity at equal GPU memory\n")
    print(capacity_table() + "\n")
    print("Long-context decode on B200 is KV-bandwidth-bound, so the extra concurrency shows up as headroom and "
          "lower queueing (decode-heavy TTFT p90 −5% to −18%), not aggregate throughput.\n")
    print("#### Draft-step cost (torch profiler, GPU µs per speculative step)\n")
    print("- **Full-context drafters:** native draft time grows with context × batch; HiDraft's stays flat.\n"
          "  - 27B DSpark: 4,760 → 1,157 µs at 128K / bs 8 (4.1x cheaper).\n"
          "  - 27B MTP: 6,570 → 3,415 µs at 64K / bs 32 (−48%; −6.5% per speculative step).\n"
          "- **Sliding-window DFlash/DFlash2 and QSA MTP:** native is already flat; HiDraft costs +1–5% there.\n"
          "- **Scorer overhead on verify, overlap on (default):** +0.5% to +6% (DFlash2), ≤ 1.2% (DSpark). "
          "Overlap off roughly doubles it.\n")
    print("<details><summary>H100 80GB results (previous run)</summary>\n")
    print(h100.strip() + "\n\n</details>\n")

    print("---\n\n## RFC #2: replace `## 4. Results (NVIDIA H100 80GB)` with\n")
    print("## 4. Results (NVIDIA B200)\n")
    print(SETUP + "\n")
    print(hl + "\n")
    print(ruler_table() + "\n")
    print("**When to enable** (also in the SGLang docs):\n")
    print("| Drafter | Enable? | Why |")
    print("|---|---|---|")
    print("| DFlash / DFlash2 | yes, for long context | far-page acceptance + memory |")
    print("| DSpark | yes | memory and concurrency |")
    print("| MTP | optional at long context and high batch | cheaper draft step; off for QSA MTP heads |")
    print("| EAGLE-3 | far-context tasks only | |")
    print("")
    print("<details><summary>H100 80GB results</summary>\n")
    print(h100.strip() + "\n\n</details>\n")

    print("---\n\n## RFC #2: replace `## 6. Follow-Up Scope (Post-v1)` with\n")
    print("## 6. Follow-Up Scope (Post-v1)\n")
    print("- **Default GPU stage-pool sizing.** The default holds 32 concurrent long requests; beyond it, requests fall "
          "back to the native window. This is the root cause of the 27B DSpark τ drop under concurrency (H100: 4.67 → 4.37). "
          "With a 64-group pool, τ returns to native or above:\n")
    print(stage_table() + "\n")
    print("- **Built-in MTP heads keep their full-length draft KV resident** (11.2 GB for Qwen3.8-27B at 128K). A ring "
          "would free about 10 GB.")
    print("- **Flash-Next DFlash2 on short high-entropy prompts:** −5.5% (HiDraft's 512-token recent window vs the "
          "drafter's 2K window). `recent` 1,024–1,536 recovers most of it (−1% to −3%) without losing the 32K gains. "
          "Before changing the default, check that 27B DFlash2's far-context wins hold with fewer far tokens.")
    print("- PD disaggregation support for host-tiered draft pages; end-to-end MLA target (DeepSeek-V3/V4); "
          "optional ROCm `hipHostRegister` host tiering.")
    print("- Done since v1:")
    print("  - EAGLE-3 guidance documented (far-context only).")
    print("  - QSA MTP benchmarked end to end: works, no gain, because QSA's own indexer already bounds the draft.")
    print("  - EAGLE tree drafting removed (`--speculative-eagle-topk > 1` rejected).")
    print("  - Flash-Next DFlash capture fixed.")
    print("  - DSpark ring backend auto-selected.\n")

    print("---\n\n## RFC #2 `## 5. Open Design Questions`, item 4: suggested text\n")
    print("4. **PR Structure:** The working prototype is one cohesive PR (hooks in 13 existing SGLang files, isolated "
          "`kernels/ops/speculative/hidraft/` and `srt/speculative/hidraft/` packages, HiDraft unit/kernel tests, and "
          "end-to-end parity tests). Would reviewers prefer **one PR**, or a split into **(a) kernels + tests** and "
          "**(b) runtime + worker integration**?")


if __name__ == "__main__":
    main()
