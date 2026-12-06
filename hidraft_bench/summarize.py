"""Summarize the HiDraft matrix into markdown tables."""

import json
import os
import re
import sys
from statistics import mean

R = sys.argv[1] if len(sys.argv) > 1 else "/ephemeral/hidraft/bench/results"


def load(n):
    p = f"{R}/{n}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def reqs(v):
    return v["reqs"] if isinstance(v, dict) else v


def tps(d, k):
    rs = reqs(d[k])
    return mean(r["decode_tps"] for r in rs if r["decode_tps"])


def tau(d, k):
    t = [r["tau"] for r in reqs(d[k]) if r["tau"]]
    return mean(t) if t else None


def mem(d):
    s = "\n".join(d["mem"])
    cap = re.findall(r"max_total_num_tokens=(\d+)", s)
    kv = re.findall(r"KV Cache is allocated\.[^#]*#tokens: (\d+), K size: ([\d.]+) GB, V size: ([\d.]+) GB", s)
    ring = re.findall(r"draft KV ring: \d+ rows, ([\d.]+) GB", s)
    tier = re.findall(r"GPU stage \d+ groups x \d+ slots \(([\d.]+) MiB\)", s)
    target = int(cap[0]) if cap else (int(kv[0][0]) if kv else None)
    draft_gb = None
    if ring:
        draft_gb = float(ring[0]) + (float(tier[0]) / 1024 if tier else 0)
    elif len(kv) > 1:
        draft_gb = float(kv[1][1]) + float(kv[1][2])
    return target, draft_gb


COLD = ["short_bs1", "long16k", "long32k"]


def parity(d, ref):
    if ref is None or d is ref:
        return "—"
    ok = all(
        a["text"] == b["text"] for k in COLD for a, b in zip(reqs(d[k]), reqs(ref[k]))
    )
    return "yes" if ok else "NO"


def fmt(x, t=None, base=None):
    if x is None:
        return "—"
    s = f"{x:.1f}"
    if t is not None:
        s += f" ({t:.2f})"
    if base:
        s += f" {100 * (x / base - 1):+.0f}%"
    return s


for suite, drafters in (("27b", ["dflash2", "dspark"]), ("8b", ["eagle3", "eagle3tree", "dflash", "dspark"])):
    ns = load(f"{suite}_nospec")
    conc = [k for k in ns if k.startswith("conc")][0]
    print(f"\n### {suite.upper()}  (decode tok/s (τ); % vs native)\n")
    print(f"| drafter | arm | target KV tok | draft KV GB | short bs1 | short bs8 agg | 16K | 32K | 16K repeat | multi-turn | {conc} agg (wall s) | parity |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:-:|")
    cap, _ = mem(ns)
    print(f"| none | no-spec | {cap} | — | {fmt(tps(ns,'short_bs1'))} | {fmt(ns['short_bs8']['agg_tps'])} | {fmt(tps(ns,'long16k'))} | {fmt(tps(ns,'long32k'))} | {fmt(tps(ns,'radix16k'))} | {fmt(tps(ns,'multiturn'))} | {fmt(ns[conc]['agg_tps'])} ({ns[conc]['wall']:.0f}) | — |")
    for dr in drafters:
        nat = load(f"{suite}_{dr}_native")
        for arm in ("native", "orig", "new"):
            d = load(f"{suite}_{dr}_{arm}")
            if d is None:
                continue
            b = None if arm == "native" else nat
            cap, dgb = mem(d)
            cells = []
            for k in ("short_bs1", "long16k", "long32k", "radix16k", "multiturn"):
                cells.append(fmt(tps(d, k), tau(d, k), tps(b, k) if b else None))
            bs8 = fmt(d["short_bs8"]["agg_tps"], None, b["short_bs8"]["agg_tps"] if b else None)
            cc = fmt(d[conc]["agg_tps"], None, b[conc]["agg_tps"] if b else None) + f" ({d[conc]['wall']:.0f})"
            label = {"native": "native", "orig": "HiDraft #1", "new": "HiDraft now"}[arm]
            print(f"| {dr} | {label} | {cap} | {dgb if dgb is None else f'{dgb:.2f}'} | {cells[0]} | {bs8} | {cells[1]} | {cells[2]} | {cells[3]} | {cells[4]} | {cc} | {parity(d, nat)} |")
