"""Headline table for REPORT.md, computed from the result JSONs.

Usage: make_headline.py > headline.md
Every number is derived here from hidraft_bench/b200/{speed,ruler,micro,capacity,results}.
Repeated cells (rep > 0, *_rep*_thr.json) are reported as mean ± std over repeats.
"""

import glob
import json
import math
import re
from pathlib import Path

D = Path(__file__).resolve().parent
ROWS = [  # key, smoke native/hidraft names, title
    ("27b_dflash2", "27b_dflash2", "Qwen3.8-27B + DFlash2"),
    ("27b_dspark", "27b_dspark_fa4", "Qwen3.8-27B + DSpark"),
    ("27b_mtp", "27b_mtp", "Qwen3.8-27B + MTP"),
    ("fn_dflash2", "fn_dflash2q4", "Flash-Next + DFlash2 (QSA)"),
    ("fn_mtp", "fn_mtp", "Flash-Next + MTP (QSA)"),
    ("8b_dflash", "8b_dflash", "Qwen3-8B + DFlash"),
]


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
    u = "%" if pct else ""
    sign = "+" if pct and m >= 0 else ""
    if len(xs) == 1:
        return f"{sign}{m:.{nd}f}{u}"
    s = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return f"{sign}{m:.{nd}f} ± {s:.{nd}f}{u}"


def cells(name, suite):
    out = []
    for p in [D / "speed" / f"{name}_{suite}.json"] + sorted(
            Path(x) for x in glob.glob(str(D / "speed" / f"{name}_rep*_{suite}.json"))):
        d = load(p)
        if d:
            # Repeat files restart rep at 0: key runs by (file, rep).
            out += [dict(c, _run=f"{Path(p).name.replace(name, '')}:{c['rep']}") for c in d["cells"]
                    if c.get("rc") == 0]
    return out


def user(c):
    return c["aiperf"]["output_token_throughput_per_user"]["avg"]


def agg(c):
    return c["aiperf"]["output_token_throughput"]["avg"]


def per_rep(n_cells, h_cells, sel, metric):
    """Per repeat: mean over the selected cells (entropy tiers) of metric, native and HiDraft."""
    out = {}
    for arm, cs in (("n", n_cells), ("h", h_cells)):
        for c in cs:
            if sel(c):
                out.setdefault(c["_run"], {}).setdefault(arm, []).append(metric(c))
    return {r: {a: sum(v) / len(v) for a, v in d.items()} for r, d in out.items() if "n" in d and "h" in d}


def smoke_mem(name):
    d = load(D / "results" / f"smoke_{name}.json")
    if not d:
        return None, None
    cap = None
    for ln in d["log"]:
        m = re.search(r"max_total_num_tokens=(\d+)", ln)
        if m:
            cap = int(m.group(1))
    ring = [float(m.group(1)) for ln in d["log"] for m in [re.search(r"draft KV ring: \d+ rows, ([\d.]+) GB", ln)] if m]
    return cap, (ring[0] if ring else None)


def micro_step(row, ctx, bs):
    out = []
    for arm in ("native", "hidraft"):
        d = load(D / "micro" / f"{row}_{arm}_micro.json")
        c = next((c for c in (d or {}).get("cells", []) if c["ctx"] == ctx and c["bs"] == bs), None)
        v = c.get("draft_busy_us_per_step") if c and c.get("draft_steps") else None
        if not v:  # EAGLE/MTP draft runs outside step spans: use the between-verify estimate
            p = D / "micro" / f"{row}_between_verify.txt"
            if p.exists():
                for line in open(p):
                    a, cell, val, _ = line.split()
                    if a == arm and cell == f"ctx{ctx}_bs{bs}":
                        v = float(val.strip("(,"))
        out.append(v)
    return out


def capacity(row):
    out = []
    for arm in ("native", "hidraft"):
        d = load(D / "capacity" / f"{row}_{arm}_ctx32768_capacity.json")
        out.append(max((r["running_max"] for r in d["runs"]), default=None) if d and d["runs"] else None)
    return out


def ruler(row):
    n, h = load(D / "ruler" / f"{row}_native_ruler.json"), load(D / "ruler" / f"{row}_hidraft_ruler.json")
    if not n or not h:
        return None
    H = {(c["length"], c["task"]): c for c in h["cells"]}
    tn = tv = hn = hv = 0
    sp = []
    for c in n["cells"]:
        x = H.get((c["length"], c["task"]))
        if not x:
            continue
        tn += c["tokens"]; tv += sum(r["verify"] for r in c["rows"])
        hn += x["tokens"]; hv += sum(r["verify"] for r in x["rows"])
        sp.append(100 * (x["decode_tps_mean"] / c["decode_tps_mean"] - 1))
    return tn / tv, hn / hv, sp


def main():
    hdr = ("| Row | Draft KV ring (HiDraft) | Target KV tokens native → HiDraft | SPEED-Bench short: τ / decode Δ "
           "| SPEED-Bench 32K c1: τ / decode Δ | RULER 64K: τ / decode Δ (mean over tasks) "
           "| Draft GPU µs/step @32K bs8 native → HiDraft | Agg tok/s @32K c16 native → HiDraft "
           "| Max concurrent (capacity, 32K) native → HiDraft |")
    print(hdr)
    print("|" + "---|" * 9)
    for row, smoke, title in ROWS:
        capn, _ = smoke_mem(f"{smoke}_native")
        caph, ring = smoke_mem(f"{smoke}_hidraft")
        kv = f"{capn/1e6:.2f}M → {caph/1e6:.2f}M ({100*(caph/capn-1):+.0f}%)" if capn and caph else "–"
        # SPEED-Bench short: concurrency 1, every category.
        qn, qh = cells(f"{row}_native", "qual"), cells(f"{row}_hidraft", "qual")
        H = {(c["category"], c["conc"], c["rep"]): c for c in qh}
        pairs = [(c, H[(c["category"], c["conc"], c["rep"])]) for c in qn
                 if c["conc"] == 1 and (c["category"], c["conc"], c["rep"]) in H]
        short = "–"
        if pairs:
            tn = sum(a["tau"] for a, _ in pairs) / len(pairs)
            th = sum(b["tau"] for _, b in pairs) / len(pairs)
            dd = [100 * (user(b) / user(a) - 1) for a, b in pairs]
            short = f"{tn:.2f} → {th:.2f} / {ms(dd, 1, True)} (mean of 11 cat.)"
        # SPEED-Bench 32K, c1, mean of low/high entropy, per repeat.
        tn_, th_ = cells(f"{row}_native", "thr"), cells(f"{row}_hidraft", "thr")
        sel = lambda c: c["bucket"] == "32k" and c["conc"] == 1
        dec = per_rep(tn_, th_, sel, user)
        tau = per_rep(tn_, th_, sel, lambda c: c["tau"])
        s32 = "–"
        if dec:
            s32 = (f"{ms([v['n'] for v in tau.values()])} → {ms([v['h'] for v in tau.values()])} / "
                   f"{ms([100*(v['h']/v['n']-1) for v in dec.values()], 1, True)} (n={len(dec)})")
        r = ruler(row)
        rul = f"{r[0]:.2f} → {r[1]:.2f} / {ms(r[2], 1, True)}" if r else "not run"
        dn, dh = micro_step(row, 32768, 8)
        dstep = f"{dn:.0f} → {dh:.0f}" if dn and dh else "–"
        sel16 = lambda c: c["bucket"] == "32k" and c["conc"] == 16
        ag = per_rep(tn_, th_, sel16, agg)
        a16 = (f"{ms([v['n'] for v in ag.values()], 0)} → {ms([v['h'] for v in ag.values()], 0)} "
               f"({ms([100*(v['h']/v['n']-1) for v in ag.values()], 1, True)}, n={len(ag)})") if ag else "–"
        cn, ch = capacity(row)
        cap = f"{cn:.0f} → {ch:.0f}" if cn and ch else "not run (no memory change)" if row.endswith("mtp") else "–"
        print(f"| {title} | {f'{ring:.2f} GB' if ring else 'n/a (resident)'} | {kv} | {short} | {s32} | {rul} | {dstep} | {a16} | {cap} |")


if __name__ == "__main__":
    main()
