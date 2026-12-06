"""Aggregate B200 benchmark JSONs into markdown tables and PNG plots.

Usage: summarize_b200.py [--out report_tables.md] [--plots plots/]
Reads speed/*_{thr,qual}.json, ruler/*_ruler.json, micro/*_micro.json, capacity/*_capacity.json
next to this script. Missing files are reported as "not run". Repeated cells (rep > 0) are
reported as mean ± std.
"""

import argparse
import glob
import json
import math
import os
from collections import defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent
ROWS = [("27b_dflash2", "27b_nospec", "27B + DFlash2"), ("27b_dspark", "27b_nospec", "27B + DSpark"),
        ("27b_mtp", "27b_nospec", "27B + MTP"), ("fn_dflash2", "fn_nospec", "Flash-Next + DFlash2"),
        ("fn_mtp", "fn_nospec", "Flash-Next + MTP"), ("8b_dflash", "8b_nospec", "8B + DFlash"),
        ("8b_dspark", "8b_nospec", "8B + DSpark")]
BUCKETS = ["1k", "2k", "8k", "16k", "32k"]


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def ms(xs, nd=2, pct=False):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    m = sum(xs) / len(xs)
    f = f"{{:.{nd}f}}"
    if len(xs) == 1:
        return (f + ("%" if pct else "")).format(m)
    s = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return (f + " ± " + f + ("%" if pct else "")).format(m, s)


def speed_cells(name, suite):
    d = load(D / "speed" / f"{name}_{suite}.json")
    if not d:
        return {}
    # Extra repeats of headline cells live in {name}_rep*_{suite}.json.
    cells = list(d["cells"])
    for p in sorted(glob.glob(str(D / "speed" / f"{name}_rep*_{suite}.json"))):
        rep = load(p)
        cells += rep["cells"] if rep else []
    out = defaultdict(list)
    for c in cells:
        if c.get("rc") != 0:
            continue
        key = (c["bucket"], c["entropy"], c["conc"]) if suite == "thr" else (c["category"], c["conc"])
        a = c["aiperf"]
        out[key].append({
            "tau": c["tau"],
            "user": (a.get("output_token_throughput_per_user") or {}).get("avg"),
            "agg": (a.get("output_token_throughput") or {}).get("avg"),
            "ttft": (a.get("time_to_first_token") or {}).get("avg"),
        })
    return out


def pct(a, b):
    return None if (a is None or b in (None, 0)) else 100.0 * (a / b - 1)


def speed_tables(lines):
    lines.append("## SPEED-Bench throughput split (bucket x entropy x concurrency)\n")
    lines.append("Per-user decode = AIPerf output_token_throughput_per_user (tok/s per request); "
                 "aggregate = output_token_throughput; tau from server counters; vs no-spec = "
                 "HiDraft per-user decode over the no-spec baseline.\n")
    for row, base, title in ROWS:
        nat, hid, ns = (speed_cells(f"{row}_native", "thr"), speed_cells(f"{row}_hidraft", "thr"),
                        speed_cells(base, "thr"))
        lines.append(f"### {title}\n")
        if not nat and not hid:
            lines.append("not run\n")
            continue
        lines.append("| bucket | entropy | conc | tau native | tau HiDraft | decode/user native | decode/user HiDraft "
                     "| Δ decode | agg native | agg HiDraft | Δ agg | TTFT ms native | TTFT ms HiDraft | HiDraft vs no-spec |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for key in sorted(set(nat) | set(hid), key=lambda k: (BUCKETS.index(k[0]), k[1], k[2])):
            n, h, b = nat.get(key, []), hid.get(key, []), ns.get(key, [])
            mn = lambda v, f: [x[f] for x in v]
            nu = sum(mn(n, "user")) / len(n) if n else None
            hu = sum(mn(h, "user")) / len(h) if h else None
            na = sum(mn(n, "agg")) / len(n) if n else None
            ha = sum(mn(h, "agg")) / len(h) if h else None
            bu = sum(mn(b, "user")) / len(b) if b else None
            dd = pct(hu, nu)
            da = pct(ha, na)
            db = pct(hu, bu)
            lines.append(f"| {key[0]} | {key[1].replace('_entropy', '')} | {key[2]} | {ms(mn(n, 'tau'))} | {ms(mn(h, 'tau'))} "
                         f"| {ms(mn(n, 'user'), 1)} | {ms(mn(h, 'user'), 1)} | {'–' if dd is None else f'{dd:+.1f}%'} "
                         f"| {ms(mn(n, 'agg'), 0)} | {ms(mn(h, 'agg'), 0)} | {'–' if da is None else f'{da:+.1f}%'} "
                         f"| {ms(mn(n, 'ttft'), 0)} | {ms(mn(h, 'ttft'), 0)} | {'–' if db is None else f'{db:+.1f}%'} |")
        lines.append("")


def qual_tables(lines):
    lines.append("## SPEED-Bench qualitative split (short prompts by category)\n")
    for row, base, title in ROWS:
        nat, hid = speed_cells(f"{row}_native", "qual"), speed_cells(f"{row}_hidraft", "qual")
        lines.append(f"### {title}\n")
        if not nat and not hid:
            lines.append("not run\n")
            continue
        lines.append("| category | conc | tau native | tau HiDraft | decode/user native | decode/user HiDraft | Δ decode |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for key in sorted(set(nat) | set(hid)):
            n, h = nat.get(key, []), hid.get(key, [])
            nu = sum(x["user"] for x in n) / len(n) if n else None
            hu = sum(x["user"] for x in h) / len(h) if h else None
            dd = pct(hu, nu)
            lines.append(f"| {key[0]} | {key[1]} | {ms([x['tau'] for x in n])} | {ms([x['tau'] for x in h])} "
                         f"| {ms([x['user'] for x in n], 1)} | {ms([x['user'] for x in h], 1)} "
                         f"| {'–' if dd is None else f'{dd:+.1f}%'} |")
        lines.append("")


def ruler_tables(lines):
    lines.append("## RULER (greedy, chat template, thinking off, 25 samples per task)\n")
    for row, base, title in ROWS:
        nat, hid = load(D / "ruler" / f"{row}_native_ruler.json"), load(D / "ruler" / f"{row}_hidraft_ruler.json")
        lines.append(f"### {title}\n")
        if not nat or not hid:
            lines.append("not run\n")
            continue
        hmap = {(c["length"], c["task"]): c for c in hid["cells"]}
        lines.append("| length | task | acc native | acc HiDraft | tau native | tau HiDraft | decode tok/s native | decode tok/s HiDraft | Δ decode |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for c in nat["cells"]:
            h = hmap.get((c["length"], c["task"]))
            if not h:
                continue
            dd = pct(h["decode_tps_mean"], c["decode_tps_mean"])
            lines.append(f"| {c['length']} | {c['task']} | {c['acc']:.3f} | {h['acc']:.3f} | {c['tau'] or 0:.2f} | {h['tau'] or 0:.2f} "
                         f"| {c['decode_tps_mean'] or 0:.1f} | {h['decode_tps_mean'] or 0:.1f} | {'–' if dd is None else f'{dd:+.1f}%'} |")
        lines.append("")


def micro_tables(lines):
    lines.append("## Draft-step / verify-step GPU time (median over profiled steps, µs)\n")
    lines.append("draft/step = all draft-side GPU busy time per speculative step; verify = target verify busy "
                 "time (HiDraft's scorer side stream runs inside it).\n")
    for row, base, title in ROWS:
        arms = {v: load(D / "micro" / f"{row}_{v}_micro.json") for v in ("native", "hidraft", "hidraft_nooverlap")}
        lines.append(f"### {title}\n")
        if not arms["native"] or not arms["hidraft"]:
            lines.append("not run\n")
            continue
        idx = {v: {(c["ctx"], c["bs"]): c for c in a["cells"]} for v, a in arms.items() if a}
        lines.append("| ctx | bs | draft/step native | draft/step HiDraft | verify native | verify HiDraft | verify HiDraft (overlap off) |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for key in sorted(idx["native"]):
            n, h = idx["native"][key], idx["hidraft"].get(key, {})
            o = idx.get("hidraft_nooverlap", {}).get(key, {})
            if n.get("skipped"):
                lines.append(f"| {key[0]} | {key[1]} | {n['skipped']} | | | | |")
                continue
            f = lambda c, k: "–" if c.get(k) is None else f"{c[k]:.0f}"
            lines.append(f"| {key[0]} | {key[1]} | {f(n, 'draft_busy_us_per_step')} | {f(h, 'draft_busy_us_per_step')} "
                         f"| {f(n, 'verify_busy_us_med')} | {f(h, 'verify_busy_us_med')} | {f(o, 'verify_busy_us_med')} |")
        lines.append("")


def capacity_tables(lines):
    lines.append("## Capacity at equal GPU memory (decode-heavy, N requests at once, 2048 output tokens)\n")
    lines.append("| row | ctx | N | KV tokens native | KV tokens HiDraft | out tok/s native | out tok/s HiDraft | Δ | max running native | max running HiDraft "
                 "| TTFT p90 s native | TTFT p90 s HiDraft | wall s native | wall s HiDraft | tau native | tau HiDraft | host tier exhausted |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row, base, title in ROWS:
        for ctx in (32768, 65536):
            n = load(D / "capacity" / f"{row}_native_ctx{ctx}_capacity.json")
            h = load(D / "capacity" / f"{row}_hidraft_ctx{ctx}_capacity.json")
            if not n or not h or not n["runs"] or not h["runs"]:
                continue
            g = lambda d, k: [r[k] for r in d["runs"]]
            d = pct(sum(g(h, "output_tok_per_s")) / len(h["runs"]), sum(g(n, "output_tok_per_s")) / len(n["runs"]))
            lines.append(f"| {title} | {ctx} | {n['n']} | {n['max_total_num_tokens']} | {h['max_total_num_tokens']} "
                         f"| {ms(g(n, 'output_tok_per_s'), 0)} | {ms(g(h, 'output_tok_per_s'), 0)} | {'–' if d is None else f'{d:+.1f}%'} "
                         f"| {ms(g(n, 'running_max'), 0)} | {ms(g(h, 'running_max'), 0)} | {ms(g(n, 'ttft_p90'), 1)} | {ms(g(h, 'ttft_p90'), 1)} "
                         f"| {ms(g(n, 'wall_sec'), 0)} | {ms(g(h, 'wall_sec'), 0)} | {ms(g(n, 'tau'))} | {ms(g(h, 'tau'))} | {h.get('exhausted_warnings', '?')} |")
    lines.append("")


def plots(pdir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pdir.mkdir(parents=True, exist_ok=True)
    # Draft-side GPU time per speculative step vs context, one panel per row. DFlash/DSpark
    # use the DRAFT step spans; EAGLE/MTP drafts run outside them, so those rows use the
    # between-verify estimate (micro/<row>_between_verify.txt, includes inter-step overhead).
    import re as _re

    def draft_points(row, arm, bs):
        d = load(D / "micro" / f"{row}_{arm}_micro.json")
        pts = {}
        for c in (d or {}).get("cells", []):
            if c["bs"] == bs and c.get("draft_steps"):
                pts[c["ctx"]] = c["draft_busy_us_per_step"] / 1000
        bv = D / "micro" / f"{row}_between_verify.txt"
        if not pts and bv.exists():
            for line in open(bv):
                a, cell, val, _ = line.split()
                m = _re.match(r"ctx(\d+)_bs(\d+)", cell)
                if a == arm and int(m.group(2)) == bs:
                    pts[int(m.group(1))] = float(val.strip("(,")) / 1000
        return sorted(pts.items())

    rows = [r for r in ROWS if load(D / "micro" / f"{r[0]}_native_micro.json")]
    if rows:
        fig, axes = plt.subplots(1, len(rows), figsize=(4.2 * len(rows), 3.6), squeeze=False)
        for ax, (row, _, title) in zip(axes[0], rows):
            for arm, ls in (("native", "-"), ("hidraft", "--")):
                for bs, color in ((1, "#1f77b4"), (8, "#ff7f0e"), (32, "#2ca02c")):
                    pts = draft_points(row, arm, bs)
                    if pts:
                        ax.plot(*zip(*pts), ls, marker="o", color=color,
                                label=f"{'HiDraft' if arm == 'hidraft' else 'native'} bs={bs}")
            ax.set_xscale("log", base=2)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("context tokens")
            ax.set_ylabel("draft GPU ms / spec step")
            ax.grid(alpha=0.3)
        axes[0][0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(pdir / "draft_step_vs_context.png", dpi=150)
        plt.close(fig)
    # Aggregate throughput vs concurrency at 16K and 32K (mean over entropy tiers).
    for bucket in ("16k", "32k"):
        fig, axes = plt.subplots(1, len(ROWS), figsize=(3.6 * len(ROWS), 3.4), squeeze=False)
        for ax, (row, base, title) in zip(axes[0], ROWS):
            for name, ls, lab in ((f"{row}_native", "-", "native"), (f"{row}_hidraft", "--", "HiDraft"), (base, ":", "no-spec")):
                cells = speed_cells(name, "thr")
                pts = defaultdict(list)
                for (b, e, c), v in cells.items():
                    if b == bucket:
                        pts[c] += [x["agg"] for x in v]
                if pts:
                    xs = sorted(pts)
                    ax.plot(xs, [sum(pts[x]) / len(pts[x]) for x in xs], ls, marker="o", label=lab)
            ax.set_title(f"{title} @{bucket}", fontsize=9)
            ax.set_xlabel("concurrency")
            ax.set_ylabel("output tok/s")
            ax.grid(alpha=0.3)
        axes[0][0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(pdir / f"throughput_vs_concurrency_{bucket}.png", dpi=150)
        plt.close(fig)
    # tau vs context length (SPEED-Bench c1, low+high entropy mean).
    fig, axes = plt.subplots(1, len(ROWS), figsize=(3.6 * len(ROWS), 3.4), squeeze=False)
    xmap = {"1k": 1024, "2k": 2048, "8k": 8192, "16k": 16384, "32k": 32768}
    for ax, (row, _, title) in zip(axes[0], ROWS):
        for v, ls in (("native", "-"), ("hidraft", "--")):
            cells = speed_cells(f"{row}_{v}", "thr")
            pts = defaultdict(list)
            for (b, e, c), vals in cells.items():
                if c == 1:
                    pts[xmap[b]] += [x["tau"] for x in vals if x["tau"]]
            if pts:
                xs = sorted(pts)
                ax.plot(xs, [sum(pts[x]) / len(pts[x]) for x in xs], ls, marker="o", label=v)
        ax.set_xscale("log", base=2)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("input tokens")
        ax.set_ylabel("tau (accept length)")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(pdir / "tau_vs_context.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(D / "report_tables.md"))
    ap.add_argument("--plots", default=str(D / "plots"))
    a = ap.parse_args()
    lines = ["# HiDraft on B200: benchmark tables (generated by summarize_b200.py)\n"]
    speed_tables(lines)
    qual_tables(lines)
    ruler_tables(lines)
    micro_tables(lines)
    capacity_tables(lines)
    Path(a.out).write_text("\n".join(lines))
    plots(Path(a.plots))
    print("wrote", a.out, a.plots)


if __name__ == "__main__":
    main()
