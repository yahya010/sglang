"""RULER (NVIDIA/RULER synthetic) against one server arm.

Usage:
  bench_ruler.py --name ARM --gpus 0 --port P --model PATH --out DIR --data DIR
                 [--lengths 8192,16384,32768,65536] [--tasks ...] [--conc 1] [--max-new 128]
                 -- <server args...>

Each sample: chat template with thinking disabled, user turn = RULER input, assistant turn
pre-filled with RULER's answer prefix; greedy, `--max-new` tokens (RULER's own budget is 128
for NIAH/QA, 30 for VT). Streaming /generate gives TTFT and the decode time per request.
Per (length, task): tau = completion tokens / verify calls (token weighted), decode tok/s
(= completion tokens / (latency - TTFT), per request then averaged), and RULER's
string-match accuracy (all-match for NIAH/VT, any-match for QA). Radix cache is flushed
before every length so each prompt is cold.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from transformers import AutoTokenizer

H = "/data/ml4/hidraft"
TASKS = "niah_single_2,niah_multikey_1,niah_multivalue,vt,qa_1,qa_2"


def score(task: str, pred: str, refs: list[str]) -> float:
    pred = pred.lower()
    hits = [r.lower() in pred for r in refs]
    return float(any(hits)) if task.startswith("qa") else sum(hits) / len(refs)


def one(base, tok, row, max_new):
    msgs = [{"role": "user", "content": row["input"]}]
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    text += row.get("answer_prefix", "")
    t0 = time.time()
    ttft = None
    last = None
    with requests.post(base + "/generate", stream=True, timeout=7200, json={
            "text": text, "stream": True,
            "sampling_params": {"temperature": 0, "max_new_tokens": max_new}}) as r:
        for line in r.iter_lines():
            if not line or not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            if ttft is None:
                ttft = time.time() - t0
            last = json.loads(line[5:])
    lat = time.time() - t0
    mi = last["meta_info"]
    ct = mi["completion_tokens"]
    dec = lat - (ttft or 0)
    return {"index": row["index"], "pred": last["text"], "refs": row["outputs"],
            "prompt_tok": mi["prompt_tokens"], "tok": ct, "verify": mi.get("spec_verify_ct") or 0,
            "ttft": ttft, "latency": lat,
            "decode_tps": (ct - 1) / dec if dec > 0 and ct > 1 else None}


def main():
    ap = argparse.ArgumentParser()
    for k in ("--name", "--gpus", "--model", "--out", "--data"):
        ap.add_argument(k, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--lengths", default="8192,16384,32768,65536")
    ap.add_argument("--tasks", default=TASKS)
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=128)
    i = sys.argv.index("--")
    a = ap.parse_args(sys.argv[1:i])
    server_args = sys.argv[i + 1:]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    logp = out / f"{a.name}_ruler.server.log"
    cmd = [f"{H}/venv-sgl/bin/python", "-m", "sglang.launch_server", "--model-path", a.model,
           "--port", str(a.port), "--host", "127.0.0.1", *server_args]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpus, HF_HUB_OFFLINE="1")
    log = open(logp, "w")
    log.write("CMD: " + " ".join(cmd) + "\n")
    log.flush()
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{a.port}"
    res = {"name": a.name, "server_cmd": cmd, "cells": []}
    res_path = out / f"{a.name}_ruler.json"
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
        requests.post(base + "/generate", json={"text": "Hi", "sampling_params": {
            "temperature": 0, "max_new_tokens": 16}}, timeout=600)
        for L in a.lengths.split(","):
            requests.post(base + "/flush_cache", timeout=120)
            for task in a.tasks.split(","):
                rows = [json.loads(x) for x in open(Path(a.data) / L / task / "validation.jsonl")]
                with ThreadPoolExecutor(a.conc) as ex:
                    rs = list(ex.map(lambda r: one(base, tok, r, a.max_new), rows))
                tk, vf = sum(r["tok"] for r in rs), sum(r["verify"] for r in rs)
                dts = [r["decode_tps"] for r in rs if r["decode_tps"]]
                cell = {"length": int(L), "task": task, "n": len(rs),
                        "acc": sum(score(task, r["pred"], r["refs"]) for r in rs) / len(rs),
                        "tau": tk / vf if vf else None, "tokens": tk,
                        "decode_tps_mean": sum(dts) / len(dts) if dts else None,
                        "ttft_mean": sum(r["ttft"] for r in rs) / len(rs),
                        "latency_mean": sum(r["latency"] for r in rs) / len(rs), "rows": rs}
                res["cells"].append(cell)
                print(a.name, L, task, "acc", round(cell["acc"], 3), "tau",
                      cell["tau"] and round(cell["tau"], 3), "dtps",
                      cell["decode_tps_mean"] and round(cell["decode_tps_mean"], 1), flush=True)
                json.dump(res, open(res_path, "w"), indent=1)
    finally:
        proc.terminate()
        try:
            proc.wait(120)
        except Exception:
            proc.kill()
        log.close()
        lines = open(logp, errors="replace").read().splitlines()
        res["log"] = [m.group(0)[:300] for ln in lines for pat in
                      (r"max_total_num_tokens=\d+", r"HiDraft.*", r"draft KV ring.*")
                      for m in [re.search(pat, ln)] if m]
        json.dump(res, open(res_path, "w"), indent=1)


if __name__ == "__main__":
    main()
