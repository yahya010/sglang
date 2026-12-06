"""Summarize the far-context / capacity matrix."""

import json
import os
import sys
from statistics import mean

R = sys.argv[1] if len(sys.argv) > 1 else "/ephemeral/hidraft/bench/results_far"


def load(n):
    p = f"{R}/{n}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def cell(d, k, base=None):
    rs = d[k]
    t = mean(r["decode_tps"] for r in rs if r["decode_tps"])
    taus = [r["tau"] for r in rs if r["tau"]]
    s = f"{t:.1f}" + (f" ({mean(taus):.2f})" if taus else "")
    if base:
        b = mean(r["decode_tps"] for r in base[k] if r["decode_tps"])
        s += f" {100 * (t / b - 1):+.0f}%"
    return s


for suite, drafters in (("27b", ["dflash2", "dspark"]), ("8b", ["eagle3", "eagle3tree", "dflash", "dspark"])):
    ns = load(f"{suite}_nospec")
    if ns is None:
        continue
    cap = [k for k in ns if k.startswith("capacity")][0]
    keys = ["quote16k", "quote32k", "code16k", "code32k"]
    print(f"\n### {suite.upper()} far-context  (decode tok/s (τ); % vs native)\n")
    print(f"| drafter | arm | {' | '.join(keys)} | {cap}: wall s / agg tok/s |")
    print("|---|---|" + "---:|" * (len(keys) + 1))
    print(f"| none | no-spec | {' | '.join(cell(ns, k) for k in keys)} | {ns[cap]['wall']:.0f} / {ns[cap]['agg_tps']:.0f} |")
    for dr in drafters:
        nat = load(f"{suite}_{dr}_native")
        for arm in ("native", "orig", "new"):
            d = load(f"{suite}_{dr}_{arm}")
            if d is None:
                continue
            b = None if arm == "native" else nat
            label = {"native": "native", "orig": "HiDraft #1", "new": "HiDraft now"}[arm]
            capc = f"{d[cap]['wall']:.0f} / {d[cap]['agg_tps']:.0f}"
            if b:
                capc += f" ({100 * (b[cap]['wall'] / d[cap]['wall'] - 1):+.0f}% speed)"
            print(f"| {dr} | {label} | {' | '.join(cell(d, k, b) for k in keys)} | {capc} |")
