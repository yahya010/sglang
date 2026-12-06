"""HiDraft throughput matrix: one server arm, a fixed workload suite, JSON out.

bench.py <name> <port> <out_dir> <suite:8b|27b> -- <server args...>
Env: SRC (sglang python dir), CUDA_VISIBLE_DEVICES.
"""

import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from transformers import AutoTokenizer

name, port, out_dir, suite = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
server_args = sys.argv[sys.argv.index("--") + 1 :]
model = server_args[server_args.index("--model-path") + 1]
os.makedirs(out_dir, exist_ok=True)
log_path = f"{out_dir}/{name}.log"

tok = AutoTokenizer.from_pretrained(model)
corpus = tok(open(os.path.expanduser("~/models/vp_longtext.txt")).read())["input_ids"]
CONT = tok("\n\nContinue the text above in the same style, with new events:")["input_ids"]
QUOTE = tok("\n\nQuote the first three paragraphs of the text above exactly, word for word:\n")["input_ids"]
CODE_TASK = tok(
    "\n\n# Task: rewrite the first class defined above, adding a docstring to "
    "every method. Output only code.\n"
)["input_ids"]
_src = sorted(
    os.path.join(dp, f)
    for dp, _, fs in os.walk("/ephemeral/hidraft/orig/python/sglang/srt")
    for f in fs
    if f.endswith(".py")
)
code_corpus = tok("\n\n".join(open(f).read() for f in _src[:600]))["input_ids"]
QUESTION = tok("\n\nNow list the five most important people above and why:")["input_ids"]
SHORT = [
    "Write a detailed essay on the history of the printing press and its effects on Europe.",
    "Explain, step by step and with code, how to implement a B-tree in Python.",
    "Describe the water cycle in depth for a high-school textbook chapter.",
    "Write a long story about a lighthouse keeper who finds a mysterious map.",
    "Explain how TCP congestion control works, covering slow start and AIMD.",
    "Write a travel guide for three days in Kyoto with food recommendations.",
    "Explain the causes and consequences of the French Revolution in detail.",
    "Write a tutorial on gradient descent with worked numerical examples.",
]


def long_prompt(i: int, n: int) -> list[int]:
    start = (i * 37_000) % (len(corpus) - n - 1)
    return corpus[start : start + n - len(CONT)] + CONT


def doc(corpus_ids, i: int, n: int, task: list[int]) -> list[int]:
    start = (i * 53_000) % (len(corpus_ids) - n - 1)
    return corpus_ids[start : start + n - len(task)] + task


env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONPATH=os.environ["SRC"])
log = open(log_path, "w")
proc = subprocess.Popen(
    [os.path.expanduser("~/venv-sgl/bin/python"), "-m", "sglang.launch_server",
     "--port", str(port), "--host", "127.0.0.1", *server_args],
    env=env, stdout=log, stderr=subprocess.STDOUT,
)
base = f"http://127.0.0.1:{port}"


def gen(ids_or_text, max_new: int) -> dict:
    """Streamed greedy generation; decode tok/s excludes time to first token."""
    payload = {"sampling_params": {"temperature": 0, "max_new_tokens": max_new}, "stream": True}
    payload["text" if isinstance(ids_or_text, str) else "input_ids"] = ids_or_text
    t0 = time.perf_counter()
    t_first = t_last = None
    meta, text = None, ""
    with requests.post(base + "/generate", json=payload, stream=True, timeout=3600) as r:
        for line in r.iter_lines():
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            now = time.perf_counter()
            t_first = t_first or now
            t_last = now
            meta, text = d["meta_info"], d.get("text", text)
    n = meta["completion_tokens"]
    vc = meta.get("spec_verify_ct") or 0
    return {
        "n": n, "prompt": meta["prompt_tokens"], "cached": meta.get("cached_tokens"),
        "ttft": t_first - t0, "e2e": t_last - t0,
        "decode_tps": (n - 1) / (t_last - t_first) if n > 1 and t_last > t_first else None,
        "tau": n / vc if vc else None, "text": text,
    }


def batch(items, max_new):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(len(items)) as ex:
        outs = list(ex.map(lambda x: gen(x, max_new), items))
    wall = time.perf_counter() - t0
    return {"wall": wall, "agg_tps": sum(o["n"] for o in outs) / wall, "reqs": outs}


try:
    for _ in range(1800):
        if proc.poll() is not None:
            raise SystemExit(f"{name}: server exited")
        try:
            if requests.get(base + "/health_generate", timeout=5).ok:
                break
        except Exception:
            pass
        time.sleep(2)
    gen("Hello", 8)  # warm up
    L = 16384 if suite == "8b" else 32768
    res = {"name": name, "args": server_args}
    if os.environ.get("WORKLOADS") == "capacity":
        n_req, n_len = (24, 32768) if suite == "27b" else (18, 16384)
        res["capacity_decode"] = batch(
            [long_prompt(60 + i, n_len) for i in range(n_req)], 2048
        )
        with open(log_path) as f:
            logtxt = f.read()
        res["mem"] = re.findall(r"(max_total_num_tokens=\d+|KV Cache is allocated[^\n]*)", logtxt)
        res["max_running"] = max(
            (int(x) for x in re.findall(r"#running-req: (\d+)", logtxt)), default=None
        )
        json.dump(res, open(f"{out_dir}/{name}.json", "w"), indent=1)
        print(name, "done")
        raise SystemExit(0)
    if os.environ.get("WORKLOADS") == "far":
        for n in (16384, 32768):
            k = n // 1024
            res[f"quote{k}k"] = [gen(doc(corpus, i, n, QUOTE), 512) for i in (4, 5)]
            res[f"code{k}k"] = [gen(doc(code_corpus, i, n, CODE_TASK), 512) for i in (0, 1)]
        n_req = 24 if suite == "27b" else 20
        res[f"capacity{n_req}x{L // 1024}k"] = batch(
            [long_prompt(40 + i, L) for i in range(n_req)], 512
        )
        with open(log_path) as f:
            logtxt = f.read()
        res["mem"] = re.findall(r"(max_total_num_tokens=\d+|KV Cache is allocated[^\n]*)", logtxt)
        json.dump(res, open(f"{out_dir}/{name}.json", "w"), indent=1)
        print(name, "done")
        raise SystemExit(0)
    res["short_bs1"] = [gen(p, 512) for p in SHORT[:3]]
    res["short_bs8"] = batch(SHORT, 512)
    res["long16k"] = [gen(long_prompt(i, 16384), 512) for i in (1, 2)]
    res["long32k"] = [gen(long_prompt(3, 32768), 512)]
    res["radix16k"] = [gen(long_prompt(1, 16384), 512)]
    turn1 = long_prompt(1, 16384) + tok(res["long16k"][0]["text"])["input_ids"]
    res["multiturn"] = [gen(turn1 + QUESTION, 512)]
    n_conc = 16
    res[f"conc{n_conc}x{L // 1024}k"] = batch(
        [long_prompt(10 + i, L) for i in range(n_conc)], 256
    )
    with open(log_path) as f:
        logtxt = f.read()
    res["mem"] = re.findall(
        r"(max_total_num_tokens=\d+|KV Cache is allocated[^\n]*|draft KV ring: \d+ rows[^\n]*"
        r"|DraftPageTier[^\n]*)", logtxt
    )
    json.dump(res, open(f"{out_dir}/{name}.json", "w"), indent=1)
    print(name, "done")
finally:
    proc.terminate()
    try:
        proc.wait(90)
    except Exception:
        proc.kill()
