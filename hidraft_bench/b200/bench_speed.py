"""SPEED-Bench through AIPerf against one server arm of this SGLang fork.

Usage:
  bench_speed.py --name ARM --gpus 0 --port P --model PATH --out DIR --suite thr|qual
                 [--buckets 1k,2k,8k,16k,32k] [--entropy low_entropy,high_entropy]
                 [--conc 1,4,8,16,32] [--repeats 1] [--osl 4096] -- <server args...>

One server launch per call. Every cell flushes the radix cache first, so each repeat is
cold. tau per cell = delta(sglang:generation_tokens_total) / delta(sglang:spec_verify_calls_total)
scraped from /metrics around the AIPerf run (token weighted over the cell). Sampling follows
the team convention: shuffle with seed int(sha256("speedbench/<bucket>-<entropy>/c<conc>")[:8], 16),
16 requests at c1 (more at higher concurrency, see REQS).
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

H = "/data/ml4/hidraft"
DATA = f"{H}/datasets/speedbench/aiperf"
AIPERF = f"{H}/venv-bench/bin/aiperf"
CATEGORIES = ["coding", "humanities", "math", "multilingual", "qa", "rag", "reasoning",
              "roleplay", "stem", "summarization", "writing"]
# Requests per cell: the team's 16 at c1, and at least two waves at higher concurrency.
REQS = {1: 16, 4: 16, 8: 16, 16: 32, 32: 64}
QUAL_REQS = {1: 16, 8: 32}
LOG_PATTERNS = [r"max_total_num_tokens=\d+", r"KV Cache is allocated.*", r"draft KV ring.*",
                r"DraftPageTier.*", r"HiDraft.*", r"exhausted.*"]


def seed_for(tag: str) -> int:
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)


def scrape(base: str) -> dict:
    txt = requests.get(base + "/metrics", timeout=30).text
    out = {"gen": 0.0, "verify": 0.0, "prompt": 0.0}
    for line in txt.splitlines():
        if line.startswith("#"):
            continue
        for key, name in (("gen", "sglang:generation_tokens_total"),
                          ("verify", "sglang:spec_verify_calls_total"),
                          ("prompt", "sglang:prompt_tokens_total")):
            if line.startswith(name + "{") or line.startswith(name + " "):
                out[key] += float(line.rsplit(" ", 1)[1])
    return out


def aiperf_metrics(art: Path) -> dict:
    f = next(art.rglob("profile_export_aiperf.json"), None)
    if f is None:
        return {}
    d = json.load(open(f))
    keep = {}
    for k, v in d.items():
        if isinstance(v, dict) and ("avg" in v or "p50" in v):
            keep[k] = {s: v.get(s) for s in ("avg", "p50", "p90", "p99", "std", "min", "max", "unit")}
    return keep


def tokenizer_id(model: str) -> str:
    """AIPerf wants a hub repo id; map an HF-cache snapshot path back to it."""
    m = re.search(r"models--([^/]+)--([^/]+)/snapshots", model)
    return f"{m.group(1)}/{m.group(2)}" if m else model


def run_cell(a, base, cell, art_root):
    split, dtype, conc, n, seed = cell["split"], cell["dtype"], cell["conc"], cell["n"], cell["seed"]
    art = art_root / cell["id"]
    art.mkdir(parents=True, exist_ok=True)
    requests.post(base + "/flush_cache", timeout=120)
    m0 = scrape(base)
    cmd = [AIPERF, "profile", "--model", "arm", "--tokenizer", tokenizer_id(a.model), "--url", base,
           "--endpoint-type", "chat", "--streaming", "--use-server-token-count",
           "--custom-dataset-type", dtype, "--input-file", f"{DATA}/{split}.jsonl",
           "--dataset-sampling-strategy", "shuffle", "--random-seed", str(seed),
           "--concurrency", str(conc), "--request-count", str(n), "--osl", str(a.osl),
           "--extra-inputs", "temperature:0", "--artifact-dir", str(art),
           "--request-timeout-seconds", "7200", "--ui-type", "none"]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True,
                       env=dict(os.environ, TMPDIR=f"{H}/tmp", HF_HUB_OFFLINE="1"))
    wall = time.time() - t0
    m1 = scrape(base)
    (art / "aiperf.log").write_text(p.stdout[-20000:] + "\n" + p.stderr[-20000:])
    dg, dv = m1["gen"] - m0["gen"], m1["verify"] - m0["verify"]
    return {**cell, "rc": p.returncode, "wall_sec": wall, "gen_tokens": dg, "verify_calls": dv,
            "prompt_tokens": m1["prompt"] - m0["prompt"], "tau": dg / dv if dv else None,
            "aiperf": aiperf_metrics(art), "cmd": cmd}


def cells(a):
    out = []
    for rep in range(a.repeats):
        if a.suite == "thr":
            for b in a.buckets.split(","):
                for e in a.entropy.split(","):
                    for c in (int(x) for x in a.conc.split(",")):
                        tag = f"speedbench/{b}-{e}/c{c}"
                        out.append({"id": f"thr_{b}_{e}_c{c}_r{rep}", "suite": "thr", "bucket": b,
                                    "entropy": e, "conc": c, "rep": rep, "n": REQS[c],
                                    "split": f"throughput_{b}",
                                    "dtype": f"speed-bench-throughput-{b}-{e.replace('_', '-')}",
                                    "seed": seed_for(tag), "seed_tag": tag})
        else:
            for cat in a.categories.split(","):
                for c in (int(x) for x in a.conc.split(",")):
                    tag = f"speedbench/qualitative-{cat}/c{c}"
                    out.append({"id": f"qual_{cat}_c{c}_r{rep}", "suite": "qual", "category": cat,
                                "conc": c, "rep": rep, "n": QUAL_REQS.get(c, 16),
                                "split": "qualitative", "dtype": f"speed-bench-{cat}",
                                "seed": seed_for(tag), "seed_tag": tag})
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("--name", "--gpus", "--model", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--suite", choices=["thr", "qual"], required=True)
    ap.add_argument("--buckets", default="1k,2k,8k,16k,32k")
    ap.add_argument("--entropy", default="low_entropy,high_entropy")
    ap.add_argument("--categories", default=",".join(CATEGORIES))
    ap.add_argument("--conc", default="1,4,8,16,32")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--osl", type=int, default=4096)
    i = sys.argv.index("--")
    a = ap.parse_args(sys.argv[1:i])
    server_args = sys.argv[i + 1:]
    if a.suite == "qual" and a.conc == "1,4,8,16,32":
        a.conc = "1,8"

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / f"{a.name}_{a.suite}.json"
    logp = out / f"{a.name}_{a.suite}.server.log"
    cmd = [f"{H}/venv-sgl/bin/python", "-m", "sglang.launch_server", "--model-path", a.model,
           "--served-model-name", "arm", "--port", str(a.port), "--host", "127.0.0.1",
           "--enable-metrics", *server_args]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpus, HF_HUB_OFFLINE="1")
    log = open(logp, "w")
    log.write("CMD: " + " ".join(cmd) + "\n")
    log.flush()
    t_launch = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{a.port}"
    res = {"name": a.name, "suite": a.suite, "server_cmd": cmd, "gpus": a.gpus, "cells": []}
    try:
        while True:
            if proc.poll() is not None:
                raise SystemExit(f"{a.name}: server exited rc={proc.returncode}")
            try:
                if requests.get(base + "/health_generate", timeout=5).ok:
                    break
            except Exception:
                pass
            if time.time() - t_launch > 3 * 3600:
                raise SystemExit("server start timeout")
            time.sleep(3)
        res["startup_sec"] = time.time() - t_launch
        # Warm the kernels once (not measured).
        requests.post(base + "/generate", json={"text": "Hello", "sampling_params": {
            "temperature": 0, "max_new_tokens": 32}}, timeout=600)
        for cell in cells(a):
            r = run_cell(a, base, cell, out / f"{a.name}_{a.suite}_artifacts")
            res["cells"].append(r)
            otp = (r["aiperf"].get("output_token_throughput") or {}).get("avg")
            print(a.name, r["id"], "rc", r["rc"], "tau", r["tau"] and round(r["tau"], 3),
                  "otps", otp and round(otp, 1), "wall", round(r["wall_sec"], 1), flush=True)
            json.dump(res, open(res_path, "w"), indent=1)
    finally:
        proc.terminate()
        try:
            proc.wait(120)
        except Exception:
            proc.kill()
        log.close()
        lines = open(logp, errors="replace").read().splitlines()
        res["log"] = [m.group(0)[:400] for ln in lines for pat in LOG_PATTERNS
                      for m in [re.search(pat, ln)] if m]
        json.dump(res, open(res_path, "w"), indent=1)


if __name__ == "__main__":
    main()
