"""Draft-side GPU time from a torch-profiler trace by elimination: busy time of all GPU kernels
that run between the end of one VERIFY step and the start of the next and are not part of a
VERIFY step. Needed for EAGLE/MTP, whose draft CUDA graph launches outside SGLang's
step[...] spans. Usage: between_verify.py TRACE.json[.gz] -> median draft-side us per step."""

import bisect
import gzip
import json
import sys


def union(iv):
    iv.sort()
    tot, s, e = 0.0, None, None
    for a, b in iv:
        if e is None or a > e:
            if e is not None:
                tot += e - s
            s, e = a, b
        else:
            e = max(e, b)
    return tot + ((e - s) if e is not None else 0)


def draft_side(path):
    op = gzip.open if path.endswith(".gz") else open
    ev = json.load(op(path, "rt"))["traceEvents"]
    launches = {e["args"]["correlation"]: e for e in ev
                if e.get("ph") == "X" and e.get("cat") == "cuda_runtime" and "correlation" in e.get("args", {})}
    spans = sorted((e for e in ev if e.get("ph") == "X" and e.get("cat") == "user_annotation"
                    and str(e.get("name", "")).startswith("step[VERIFY")), key=lambda s: s["ts"])
    starts = [s["ts"] for s in spans]
    kern = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    vk = {i: [] for i in range(len(spans))}
    other = []
    for k in kern:
        L = launches.get(k.get("args", {}).get("correlation"))
        j = bisect.bisect_right(starts, L["ts"]) - 1 if L else -1
        if L and j >= 0 and L["ts"] <= spans[j]["ts"] + spans[j]["dur"]:
            vk[j].append((k["ts"], k["ts"] + k["dur"]))
        else:
            other.append((k["ts"], k["ts"] + k["dur"]))
    other.sort()
    per = []
    for i in range(len(spans) - 1):
        if not vk[i] or not vk[i + 1]:
            continue
        lo, hi = max(b for _, b in vk[i]), min(a for a, _ in vk[i + 1])
        sel = [(max(a, lo), min(b, hi)) for a, b in other if b > lo and a < hi]
        per.append(union(sel))
    per.sort()
    return per[len(per) // 2] if per else None, len(per)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, draft_side(p))
