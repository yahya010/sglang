"""Draft-step / verify-step GPU time vs context length on the real server.

Usage:
  bench_micro.py --name ARM --gpus 0 --port P --model PATH --out DIR
                 [--ctx 4096,8192,16384,32768,65536,131072] [--bs 1,8,32] [--steps 24]
                 -- <server args...>

For each (ctx, bs) that fits the server's KV pool: send bs cold requests of ctx prompt tokens
(distinct SPEED-Bench throughput_100k documents, truncated), wait until all are decoding, then
torch-profile `--steps` scheduler steps via /start_profile. In the trace, every GPU kernel is
mapped to the CPU launch that issued it (CUDA-graph launches included) and from there to the
enclosing `step[DRAFT ...]` / `step[VERIFY ...]` span that SGLang's model runner emits. Per
span we record busy GPU time (union of kernel intervals) and GPU wall (first start to last
end); the JSON keeps per-span samples and medians.
"""

import argparse
import bisect
import glob
import gzip
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import secrets

import pyarrow.parquet as pq
import requests
from transformers import AutoTokenizer

H = "/data/ml4/hidraft"


def docs(tok, n_tokens: int, count: int, offset: int) -> list[list[int]]:
    rows = pq.read_table(f"{H}/datasets/speedbench/speed/throughput_100k/test.parquet").to_pylist()
    out = []
    i = offset
    while len(out) < count:
        r = rows[i % len(rows)]
        i += 1
        ids = tok(r["turns"][0], add_special_tokens=False)["input_ids"]
        while len(ids) < n_tokens:  # 128K: append another document
            r2 = rows[i % len(rows)]
            i += 1
            ids += tok(r2["turns"][0], add_special_tokens=False)["input_ids"]
        out.append(ids[:n_tokens])
    return out


def parse_trace(path: str) -> dict:
    op = gzip.open if path.endswith(".gz") else open
    ev = json.load(op(path, "rt"))["traceEvents"]
    spans = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "user_annotation"
             and str(e.get("name", "")).startswith("step[")]
    launches = {}
    for e in ev:
        if e.get("ph") == "X" and e.get("cat") == "cuda_runtime" and "correlation" in e.get("args", {}):
            launches[e["args"]["correlation"]] = e
    kern = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    by_tid = {}
    for s in spans:
        by_tid.setdefault((s["pid"], s["tid"]), []).append(s)
    for v in by_tid.values():
        v.sort(key=lambda s: s["ts"])
    starts = {k: [s["ts"] for s in v] for k, v in by_tid.items()}
    per_span: dict[int, list] = {}
    for k in kern:
        c = k.get("args", {}).get("correlation")
        L = launches.get(c)
        if L is None:
            continue
        key = (L["pid"], L["tid"])
        if key not in by_tid:
            continue
        j = bisect.bisect_right(starts[key], L["ts"]) - 1
        if j < 0:
            continue
        s = by_tid[key][j]
        if L["ts"] > s["ts"] + s["dur"]:
            continue
        per_span.setdefault(id(s), [s, []])[1].append((k["ts"], k["ts"] + k["dur"]))
    out = {"DRAFT": [], "VERIFY": [], "OTHER": []}
    for s, iv in per_span.values():
        iv.sort()
        busy, cur_s, cur_e = 0.0, None, None
        for a, b in iv:
            if cur_e is None or a > cur_e:
                if cur_e is not None:
                    busy += cur_e - cur_s
                cur_s, cur_e = a, b
            else:
                cur_e = max(cur_e, b)
        busy += (cur_e - cur_s) if cur_e is not None else 0
        name = s["name"]
        kind = "DRAFT" if name.startswith("step[DRAFT") else "VERIFY" if name.startswith("step[VERIFY") else "OTHER"
        out[kind].append({"name": name, "busy_us": busy, "wall_us": iv[-1][1] - iv[0][0], "kernels": len(iv)})
    return out


def med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else None


def main():
    ap = argparse.ArgumentParser()
    for k in ("--name", "--gpus", "--model", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--ctx", default="4096,8192,16384,32768,65536,131072")
    ap.add_argument("--bs", default="1,8,32")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--max-new", type=int, default=6000)
    i = sys.argv.index("--")
    a = ap.parse_args(sys.argv[1:i])
    server_args = sys.argv[i + 1:]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    prof_root = out / f"{a.name}_traces"
    logp = out / f"{a.name}_micro.server.log"
    # /start_profile and /abort_request are admin endpoints on this build.
    admin_key = secrets.token_hex(16)
    auth = {"Authorization": f"Bearer {admin_key}"}
    cmd = [f"{H}/venv-sgl/bin/python", "-m", "sglang.launch_server", "--model-path", a.model,
           "--port", str(a.port), "--host", "127.0.0.1", "--admin-api-key", admin_key,
           # Exporting a profiler trace blocks the scheduler; keep the watchdog off it.
           "--watchdog-timeout", "1800", *server_args]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpus, HF_HUB_OFFLINE="1",
               SGLANG_TORCH_PROFILER_DIR=str(prof_root))
    log = open(logp, "w")
    log.write("CMD: " + " ".join(cmd).replace(admin_key, "<admin-key>") + "\n")
    log.flush()
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{a.port}"
    res = {"name": a.name, "server_cmd": [x if x != admin_key else "<admin-key>" for x in cmd], "cells": []}
    res_path = out / f"{a.name}_micro.json"
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                raise SystemExit(f"server exited rc={proc.returncode}")
            try:
                if requests.get(base + "/health_generate", timeout=5).ok:
                    break
            except Exception:
                pass
            if time.time() - t0 > 3 * 3600:
                raise SystemExit("server start timeout")
            time.sleep(3)
        cap = int(re.search(r"max_total_num_tokens=(\d+)", logp.read_text()).group(1))
        res["max_total_num_tokens"] = cap
        offset = 0
        for ctx in (int(x) for x in a.ctx.split(",")):
            for bs in (int(x) for x in a.bs.split(",")):
                need = bs * (ctx + a.max_new)
                cell = {"ctx": ctx, "bs": bs}
                if need > 0.95 * cap:
                    cell["skipped"] = f"needs {need} tokens > 95% of KV pool {cap}"
                    res["cells"].append(cell)
                    continue
                requests.post(base + "/flush_cache", timeout=120, headers=auth).raise_for_status()
                prompts = docs(tok, ctx, bs, offset)
                offset += bs * 2
                first = [threading.Event() for _ in range(bs)]

                def go(j):
                    try:
                        with requests.post(base + "/generate", stream=True, timeout=7200, json={
                                "input_ids": prompts[j], "stream": True,
                                "sampling_params": {"temperature": 0, "max_new_tokens": a.max_new,
                                                    "ignore_eos": True}}) as r:
                            for _ in r.iter_lines():
                                first[j].set()
                    except requests.RequestException:
                        pass  # aborted after profiling
                    finally:
                        first[j].set()

                th = [threading.Thread(target=go, args=(j,), daemon=True) for j in range(bs)]
                for t in th:
                    t.start()
                for e in first:
                    e.wait(3600)
                time.sleep(1.0)  # all requests in steady decode
                pdir = prof_root / f"ctx{ctx}_bs{bs}"
                before = set(glob.glob(str(pdir / "*")))
                pr = requests.post(base + "/start_profile", timeout=600, headers=auth, json={
                    "output_dir": str(pdir), "num_steps": a.steps, "activities": ["CPU", "GPU"]})
                if not pr.ok:
                    raise SystemExit(f"/start_profile failed: {pr.status_code} {pr.text[:300]}")
                deadline = time.time() + 900
                trace = None
                while time.time() < deadline and trace is None:
                    new = [p for p in glob.glob(str(pdir / "*.json*")) if p not in before]
                    if new:
                        time.sleep(5)
                        trace = max(new, key=os.path.getmtime)
                    else:
                        time.sleep(2)
                requests.post(base + "/abort_request", json={"abort_all": True}, timeout=60, headers=auth)
                for t in th:
                    t.join(600)
                if trace is None:
                    cell["error"] = "no trace"
                else:
                    p = parse_trace(trace)
                    cell.update({
                        "trace": trace,
                        "draft_steps": len(p["DRAFT"]), "verify_steps": len(p["VERIFY"]),
                        "draft_busy_us_med": med([x["busy_us"] for x in p["DRAFT"]]),
                        "draft_wall_us_med": med([x["wall_us"] for x in p["DRAFT"]]),
                        "verify_busy_us_med": med([x["busy_us"] for x in p["VERIFY"]]),
                        "verify_wall_us_med": med([x["wall_us"] for x in p["VERIFY"]]),
                        # All draft-side GPU time (proposal steps plus draft KV extends)
                        # per speculative step, i.e. per verify.
                        "draft_busy_us_per_step": (
                            sum(x["busy_us"] for x in p["DRAFT"]) / len(p["VERIFY"])
                            if p["VERIFY"] else None),
                        "spans": p,
                    })
                res["cells"].append(cell)
                print(a.name, ctx, bs, {k: cell.get(k) for k in ("draft_busy_us_med", "verify_busy_us_med",
                                                                  "draft_steps", "verify_steps", "skipped", "error")},
                      flush=True)
                json.dump(res, open(res_path, "w"), indent=1)
    finally:
        proc.terminate()
        try:
            proc.wait(120)
        except Exception:
            proc.kill()
        log.close()
        json.dump(res, open(res_path, "w"), indent=1)


if __name__ == "__main__":
    main()
