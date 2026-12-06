"""B200 smoke + greedy parity probe for one server arm.

Usage:
  smoke.py --name NAME --gpus 0[,1] --port P --model PATH --out OUT.json [--max-new 512] -- <server args...>

Launches this fork's server, sends cold greedy prompts (short, 16K code, 16K story, 32K code,
32K story; taken from SPEED-Bench rows), records output ids/text, tau (completion / verify
count) and timing, and greps the server log for memory / HiDraft lines. Arms are compared
afterwards with parity.py. Each prompt is sent once to a fresh server, so every request is cold.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

import pyarrow.parquet as pq
import requests
from transformers import AutoTokenizer

H = "/data/ml4/hidraft"
SB = f"{H}/datasets/speedbench_raw"


def pick(split, sub, idx=0, min_chars=1000):
    rows = pq.read_table(f"{SB}/{split}/test-00000-of-00001.parquet").to_pylist()
    rows = [r for r in rows if r["sub_category"] == sub and len(r["turns"][0]) > min_chars]
    return rows[idx]


def prompts():
    q = pq.read_table(f"{SB}/qualitative/test-00000-of-00001.parquet").to_pylist()
    short = next(r for r in q if r["category"] == "coding" and len(r["turns"][0]) > 200)
    return {
        "short_code": short,
        "16k_code": pick("throughput_16k", "code_completion"),
        "16k_story": pick("throughput_16k", "open_books"),
        "32k_code": pick("throughput_32k", "code_debug"),
        "32k_story": pick("throughput_32k", "open_books"),
    }


LOG_PATTERNS = [
    r"max_total_num_tokens=\d+",
    r"KV Cache is allocated.*",
    r"draft KV ring.*",
    r"DraftPageTier.*",
    r"HiDraft.*",
    r"Capture cuda graph end.*",
    r"exhausted.*",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--only", default="")
    i = sys.argv.index("--")
    a = ap.parse_args(sys.argv[1:i])
    server_args = sys.argv[i + 1 :]

    tok = AutoTokenizer.from_pretrained(a.model)
    ps = prompts()
    if a.only:
        ps = {k: v for k, v in ps.items() if k in a.only.split(",")}

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpus, HF_HUB_OFFLINE="1")
    logp = a.out.replace(".json", ".log")
    log = open(logp, "w")
    cmd = [f"{H}/venv-sgl/bin/python", "-m", "sglang.launch_server", "--model-path", a.model,
           "--port", str(a.port), "--host", "127.0.0.1", *server_args]
    log.write("CMD: " + " ".join(cmd) + "\n"); log.flush()
    t_launch = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{a.port}"
    res = {"name": a.name, "cmd": cmd, "gpus": a.gpus, "prompts": {}}
    try:
        while True:
            if proc.poll() is not None:
                raise SystemExit(f"{a.name}: server exited rc={proc.returncode}, see {logp}")
            try:
                if requests.get(base + "/health_generate", timeout=5).ok:
                    break
            except Exception:
                pass
            if time.time() - t_launch > 3 * 3600:
                raise SystemExit("server start timeout")
            time.sleep(3)
        res["startup_sec"] = time.time() - t_launch
        for key, row in ps.items():
            msgs = [{"role": "user", "content": row["turns"][0]}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            t0 = time.time()
            r = requests.post(base + "/generate", json={
                "text": text,
                "sampling_params": {"temperature": 0, "max_new_tokens": a.max_new},
            }, timeout=3600).json()
            dt = time.time() - t0
            mi = r["meta_info"]
            ct, vc = mi["completion_tokens"], mi.get("spec_verify_ct") or 0
            res["prompts"][key] = {
                "question_id": row["question_id"], "prompt_tok": mi["prompt_tokens"],
                "cached_tok": mi.get("cached_tokens"), "tok": ct, "verify_ct": vc,
                "tau": ct / vc if vc else None, "sec": dt, "text": r["text"],
                "output_ids": r.get("output_ids"), "e2e_latency": mi.get("e2e_latency"),
            }
            p = res["prompts"][key]
            print(a.name, key, p["prompt_tok"], ct, None if p["tau"] is None else round(p["tau"], 3),
                  round(dt, 2), flush=True)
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
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
