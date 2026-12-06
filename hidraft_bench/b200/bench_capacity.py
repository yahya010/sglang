"""Decode-heavy capacity test at equal GPU memory.

Usage:
  bench_capacity.py --name ARM --gpus 0 --port P --model PATH --out DIR
                    --ctx 32768 --n 78 [--osl 2048] [--repeats 3] -- <server args...>

Sends N distinct cold requests of ctx prompt tokens (SPEED-Bench throughput_100k documents,
truncated) all at once, each decoding exactly osl tokens (ignore_eos). N is chosen by the
caller as ~1.5x what the *native* arm's KV pool holds, and is identical for both arms.
Records wall time, aggregate output tok/s, tau, TTFT (queueing + prefill) distribution, and
the peak/mean number of running requests sampled from /metrics every second. Also greps the
server log for HiDraft host-tier exhaustion warnings.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests
from transformers import AutoTokenizer

H = "/data/ml4/hidraft"


def gauge(txt: str, name: str) -> float:
    v = 0.0
    for line in txt.splitlines():
        if line.startswith(name + "{") or line.startswith(name + " "):
            v += float(line.rsplit(" ", 1)[1])
    return v


def main():
    ap = argparse.ArgumentParser()
    for k in ("--name", "--gpus", "--model", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--osl", type=int, default=2048)
    ap.add_argument("--repeats", type=int, default=3)
    i = sys.argv.index("--")
    a = ap.parse_args(sys.argv[1:i])
    server_args = sys.argv[i + 1:]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = pq.read_table(f"{H}/datasets/speedbench/speed/throughput_100k/test.parquet").to_pylist()

    def prompts(rep):
        ps, j = [], rep * 1000
        while len(ps) < a.n:
            ids = tok(rows[j % len(rows)]["turns"][0], add_special_tokens=False)["input_ids"]
            j += 1
            while len(ids) < a.ctx:
                ids += tok(rows[j % len(rows)]["turns"][0], add_special_tokens=False)["input_ids"]
                j += 1
            # Make every prompt unique so the radix cache never shares a prefix.
            ps.append(tok(f"[request {rep}-{len(ps)}]\n", add_special_tokens=False)["input_ids"]
                      + ids[: a.ctx - 16])
        return ps

    tag = f"{a.name}_ctx{a.ctx}"
    logp = out / f"{tag}_capacity.server.log"
    cmd = [f"{H}/venv-sgl/bin/python", "-m", "sglang.launch_server", "--model-path", a.model,
           "--port", str(a.port), "--host", "127.0.0.1", "--enable-metrics", *server_args]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpus, HF_HUB_OFFLINE="1")
    log = open(logp, "w")
    log.write("CMD: " + " ".join(cmd) + "\n")
    log.flush()
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{a.port}"
    res = {"name": a.name, "ctx": a.ctx, "n": a.n, "osl": a.osl, "server_cmd": cmd, "runs": []}
    res_path = out / f"{tag}_capacity.json"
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
        res["max_total_num_tokens"] = int(
            re.search(r"max_total_num_tokens=(\d+)", logp.read_text()).group(1))
        for rep in range(a.repeats):
            requests.post(base + "/flush_cache", timeout=120)
            ps = prompts(rep)
            samples, stop = [], threading.Event()

            def sampler():
                while not stop.is_set():
                    try:
                        txt = requests.get(base + "/metrics", timeout=10).text
                        samples.append((time.time(), gauge(txt, "sglang:num_running_reqs"),
                                        gauge(txt, "sglang:num_queue_reqs")))
                    except Exception:
                        pass
                    time.sleep(1)

            def one(ids):
                t = time.time()
                ttft = None
                last = None
                with requests.post(base + "/generate", stream=True, timeout=14400, json={
                        "input_ids": ids, "stream": True, "sampling_params": {
                            "temperature": 0, "max_new_tokens": a.osl, "ignore_eos": True}}) as r:
                    for line in r.iter_lines():
                        if not line or not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                            continue
                        if ttft is None:
                            ttft = time.time() - t
                        last = json.loads(line[5:])
                mi = last["meta_info"]
                return {"ttft": ttft, "latency": time.time() - t, "tok": mi["completion_tokens"],
                        "verify": mi.get("spec_verify_ct") or 0}

            th = threading.Thread(target=sampler, daemon=True)
            th.start()
            t_start = time.time()
            with ThreadPoolExecutor(a.n) as ex:
                rs = list(ex.map(one, ps))
            wall = time.time() - t_start
            stop.set()
            th.join(5)
            tk, vf = sum(r["tok"] for r in rs), sum(r["verify"] for r in rs)
            ttfts = sorted(r["ttft"] for r in rs)
            run = {"rep": rep, "wall_sec": wall, "output_tok_per_s": tk / wall,
                   "tau": tk / vf if vf else None,
                   "ttft_mean": sum(ttfts) / len(ttfts), "ttft_p50": ttfts[len(ttfts) // 2],
                   "ttft_p90": ttfts[int(0.9 * (len(ttfts) - 1))], "ttft_max": ttfts[-1],
                   "running_max": max((s[1] for s in samples), default=None),
                   "running_mean": (sum(s[1] for s in samples) / len(samples)) if samples else None,
                   "queue_max": max((s[2] for s in samples), default=None),
                   "requests": rs, "samples": samples}
            res["runs"].append(run)
            print(tag, "rep", rep, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in run.items()
                                    if k not in ("requests", "samples")}, flush=True)
            json.dump(res, open(res_path, "w"), indent=1)
    finally:
        proc.terminate()
        try:
            proc.wait(120)
        except Exception:
            proc.kill()
        log.close()
        txt = open(logp, errors="replace").read()
        res["exhausted_warnings"] = len(re.findall(r"HiDraft.*exhausted", txt))
        res["log"] = [m.group(0)[:300] for ln in txt.splitlines() for pat in
                      (r"max_total_num_tokens=\d+", r"HiDraft.*", r"draft KV ring.*",
                       r"KV Cache is allocated.*") for m in [re.search(pat, ln)] if m]
        json.dump(res, open(res_path, "w"), indent=1)


if __name__ == "__main__":
    main()
