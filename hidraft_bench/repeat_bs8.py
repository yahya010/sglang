"""Repeat the short bs=8 aggregate measurement N times on one server arm."""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, stdev

import requests

name, port = sys.argv[1], int(sys.argv[2])
args = sys.argv[sys.argv.index("--") + 1 :]
env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONPATH=os.environ["SRC"])
log = open(f"/ephemeral/hidraft/bench/results_bs8/{name}.log", "w")
proc = subprocess.Popen(
    [os.path.expanduser("~/venv-sgl/bin/python"), "-m", "sglang.launch_server",
     "--port", str(port), "--host", "127.0.0.1", *args],
    env=env, stdout=log, stderr=subprocess.STDOUT,
)
base = f"http://127.0.0.1:{port}"
sys.path.insert(0, "/ephemeral/hidraft/bench")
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


def gen(p):
    r = requests.post(base + "/generate", json={
        "text": p, "sampling_params": {"temperature": 0, "max_new_tokens": 512}}, timeout=600).json()
    return r["meta_info"]["completion_tokens"]


try:
    for _ in range(1800):
        try:
            if requests.get(base + "/health_generate", timeout=5).ok:
                break
        except Exception:
            pass
        time.sleep(2)
    gen("Hello")
    aggs = []
    for _ in range(6):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(8) as ex:
            n = sum(ex.map(gen, SHORT))
        aggs.append(n / (time.perf_counter() - t0))
    aggs = aggs[1:]  # first round warms the batch shapes
    out = {"name": name, "aggs": aggs, "mean": mean(aggs), "std": stdev(aggs)}
    json.dump(out, open(f"/ephemeral/hidraft/bench/results_bs8/{name}.json", "w"))
    print(name, f"{mean(aggs):.1f} ± {stdev(aggs):.1f}", [round(a) for a in aggs])
finally:
    proc.terminate()
    proc.wait(90)
