"""HiDraft + HiCache (hierarchical KV cache) interaction check.

Usage: hicache_check.py --name ARM --gpus 4 --port P --model PATH --out OUT.json -- <server args>

Sends N distinct ~30K-token prompts (enough to evict the first ones from a small GPU KV pool
into HiCache's host pool), then re-sends the first K so their prefix is loaded back from host
memory. Records per request: output text, cached_tokens, completion tokens / verify calls (tau),
and whether the server stayed alive. Greedy, 128 new tokens.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import pyarrow.parquet as pq
import requests
from transformers import AutoTokenizer

H = "/data/ml4/hidraft"


def main():
    ap = argparse.ArgumentParser()
    for k in ("--name", "--gpus", "--model", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=30000)
    i = sys.argv.index("--")
    a = ap.parse_args(sys.argv[1:i])
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = pq.read_table(f"{H}/datasets/speedbench/speed/throughput_32k/test.parquet").to_pylist()
    prompts = []
    for r in rows:
        if len(prompts) == a.n:
            break
        ids = tok(r["turns"][0], add_special_tokens=False)["input_ids"]
        if len(ids) >= a.ctx:
            prompts.append(ids[: a.ctx])
    logp = a.out.replace(".json", ".server.log")
    cmd = [f"{H}/venv-sgl/bin/python", "-m", "sglang.launch_server", "--model-path", a.model,
           "--port", str(a.port), "--host", "127.0.0.1", *sys.argv[i + 1:]]
    proc = subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpus, HF_HUB_OFFLINE="1"),
                            stdout=open(logp, "w"), stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{a.port}"
    res = {"name": a.name, "cmd": cmd, "requests": []}
    try:
        t0 = time.time()
        while not _up(base):
            if proc.poll() is not None or time.time() - t0 > 3600:
                raise SystemExit("server did not start")
            time.sleep(3)
        order = [("first", j) for j in range(a.n)] + [("repeat", j) for j in range(a.k)]
        for phase, j in order:
            r = requests.post(base + "/generate", timeout=1800, json={
                "input_ids": prompts[j], "sampling_params": {"temperature": 0, "max_new_tokens": 128}})
            alive = proc.poll() is None
            if not r.ok:
                res["requests"].append({"phase": phase, "idx": j, "error": r.text[:300], "alive": alive})
                break
            mi = r.json()["meta_info"]
            res["requests"].append({
                "phase": phase, "idx": j, "text": r.json()["text"], "cached": mi.get("cached_tokens"),
                "tok": mi["completion_tokens"], "verify": mi.get("spec_verify_ct") or 0, "alive": alive})
            print(a.name, phase, j, "cached", mi.get("cached_tokens"), "tau",
                  round(mi["completion_tokens"] / max(1, mi.get("spec_verify_ct") or 1), 2), flush=True)
        res["server_alive_at_end"] = proc.poll() is None
    finally:
        proc.terminate()
        try:
            proc.wait(120)
        except Exception:
            proc.kill()
        json.dump(res, open(a.out, "w"), indent=1)


def _up(base):
    try:
        return requests.get(base + "/health_generate", timeout=5).ok
    except Exception:
        return False


if __name__ == "__main__":
    main()
