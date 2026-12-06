"""Render the PR/RFC results section from the benchmark JSONs."""

import json
import re
from statistics import mean

B = "/ephemeral/hidraft/bench"


def load(d, n):
    return json.load(open(f"{B}/{d}/{n}.json"))


def reqs(v):
    return v["reqs"] if isinstance(v, dict) else v


def tps(d, k):
    return mean(r["decode_tps"] for r in reqs(d[k]) if r["decode_tps"])


def tau(d, k):
    return mean(r["tau"] for r in reqs(d[k]) if r["tau"])


def mem(d):
    s = "\n".join(d["mem"])
    cap = int(re.findall(r"max_total_num_tokens=(\d+)", s)[0])
    kv = re.findall(r"#tokens: (\d+), K size: ([\d.]+) GB, V size: ([\d.]+) GB", s)
    ring = re.findall(r"draft KV ring: \d+ rows, ([\d.]+) GB", s)
    tier = re.findall(r"GPU stage \d+ groups x \d+ slots \(([\d.]+) MiB\)", s)
    if ring:
        return cap, float(ring[0]) + (float(tier[0]) / 1024 if tier else 0)
    return cap, (float(kv[1][1]) + float(kv[1][2])) if len(kv) > 1 else None


NAMES = {
    ("27b", "dflash2"): "27B + DFlash2",
    ("27b", "dspark"): "27B + DSpark",
    ("8b", "dflash"): "8B + DFlash (b16)",
    ("8b", "dspark"): "8B + DSpark",
    ("8b", "eagle3"): "8B + EAGLE-3 chain",
    ("8b", "eagle3tree"): "8B + EAGLE-3 tree (topk 4)",
}
BASE_COLS = [("short_bs1", "short"), ("long16k", "16K"), ("long32k", "32K"),
             ("radix16k", "16K repeat"), ("multiturn", "multi-turn")]
FAR_COLS = [("quote16k", "quote 16K"), ("quote32k", "quote 32K"),
            ("code16k", "code 16K"), ("code32k", "code 32K")]
out = []
w = out.append

w("#### Memory (H100 80GB, `--mem-fraction-static 0.85`)\n")
w("| model + drafter | draft KV on GPU, native → HiDraft | target KV capacity, native → HiDraft |")
w("|---|---:|---:|")
for (s, d), label in NAMES.items():
    nc, ng = mem(load("results", f"{s}_{d}_native"))
    hc, hg = mem(load("results", f"{s}_{d}_new"))
    w(f"| {label} | {ng:.2f} GB → {hg:.2f} GB | {nc:,} → {hc:,} tok ({100 * (hc / nc - 1):+.0f}%) |")

w("\n#### Decode throughput vs native: Δ tok/s (τ native → HiDraft)\n")
w("| model + drafter | " + " | ".join(c for _, c in BASE_COLS + FAR_COLS) + " |")
w("|---|" + "---:|" * (len(BASE_COLS) + len(FAR_COLS)))
for (s, d), label in NAMES.items():
    cells = []
    for src, cols in (("results", BASE_COLS), ("results_far", FAR_COLS)):
        n, h = load(src, f"{s}_{d}_native"), load(src, f"{s}_{d}_new")
        for k, _ in cols:
            cells.append(f"{100 * (tps(h, k) / tps(n, k) - 1):+.0f}% ({tau(n, k):.2f}→{tau(h, k):.2f})")
    w(f"| {label} | " + " | ".join(cells) + " |")

w("\n#### Long-context capacity (`--max-running-requests 32`, 2048 output tokens each)\n")
w("| model + drafter, load | arm | max concurrent | τ | aggregate tok/s | wall |")
w("|---|---|---:|---:|---:|---:|")
for s, d, load_s in (("27b", "dflash2", "24 × 32K"), ("27b", "dspark", "24 × 32K"), ("8b", "dflash", "18 × 16K")):
    for arm in ("native", "new"):
        r = load("results_capacity", f"{s}_{d}_{arm}")
        c = r["capacity_decode"]
        t = mean(x["tau"] for x in c["reqs"] if x["tau"])
        w(f"| {NAMES[(s, d)]}, {load_s} | {'native' if arm == 'native' else 'HiDraft'} | {r['max_running']} | {t:.2f} | {c['agg_tps']:.0f} | {c['wall']:.0f} s |")

for src, title in (("results", "base workloads"), ("results_far", "far-context workloads")):
    w(f"\n<details><summary>Absolute decode tok/s (τ), {title}</summary>\n")
    keys = BASE_COLS if src == "results" else FAR_COLS
    w("| model + drafter | arm | " + " | ".join(c for _, c in keys) + " |")
    w("|---|---|" + "---:|" * len(keys))
    for suite in ("27b", "8b"):
        ns = load(src, f"{suite}_nospec")
        w(f"| {suite.upper()} | no speculation | " + " | ".join(f"{tps(ns, k):.0f}" for k, _ in keys) + " |")
    for (s, d), label in NAMES.items():
        for arm in ("native", "new"):
            r = load(src, f"{s}_{d}_{arm}")
            w(f"| {label} | {'native' if arm == 'native' else 'HiDraft'} | "
              + " | ".join(f"{tps(r, k):.0f} ({tau(r, k):.2f})" for k, _ in keys) + " |")
    w("\n</details>")
print("\n".join(out))
