"""Run the HiDraft benchmark matrix over a GPU pool (one TP1 server per GPU)."""

import os
import subprocess
import sys
import threading
import time
from queue import Queue

OUT = sys.argv[1] if len(sys.argv) > 1 else "/ephemeral/hidraft/bench/results"
GPUS = [int(g) for g in os.environ.get("GPUS", "0,1,2,3,6,7").split(",")]
ONLY = os.environ.get("ONLY")
SRC = {
    "native": "/ephemeral/hidraft/sglang/python",
    "new": "/ephemeral/hidraft/sglang/python",
    "orig": "/ephemeral/hidraft/orig/python",
}
M8 = "--model-path Qwen/Qwen3-8B --context-length 40960 --mem-fraction-static 0.85 --max-running-requests 16"
M27 = (
    "--model-path RadixArk/Qwen3.8-27B-NVFP4 --context-length 65536 "
    "--mem-fraction-static 0.85 --max-running-requests 16"
)
DRAFTS = {
    "8b": {
        "eagle3": "--speculative-algorithm EAGLE3 --speculative-draft-model-path AngelSlim/Qwen3-8B_eagle3 "
        "--speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4",
        "eagle3tree": "--speculative-algorithm EAGLE3 --speculative-draft-model-path AngelSlim/Qwen3-8B_eagle3 "
        "--speculative-num-steps 4 --speculative-eagle-topk 4 --speculative-num-draft-tokens 16",
        "dflash": "--speculative-algorithm DFLASH --speculative-draft-model-path z-lab/Qwen3-8B-DFlash-b16",
        "dspark": "--speculative-algorithm DSPARK --speculative-draft-model-path deepseek-ai/dspark_qwen3_8b_block7",
    },
    "27b": {
        "dflash2": "--speculative-algorithm DFLASH --speculative-draft-model-path incoai/Qwen3.8-27B-DFlash2 "
        "--speculative-num-draft-tokens 16",
        "dspark": "--speculative-algorithm DSPARK --speculative-draft-model-path RadixArk/Qwen3.8-27B-DSpark",
    },
}

if os.environ.get("WORKLOADS") == "far":
    M8 = M8.replace("--max-running-requests 16", "--max-running-requests 32")
    M27 = M27.replace("--max-running-requests 16", "--max-running-requests 32")
jobs = []  # 27B first: they take longest.
for suite, base in (("27b", M27), ("8b", M8)):
    jobs.append((f"{suite}_nospec", suite, "native", base))
    for d, dargs in DRAFTS[suite].items():
        for arm in ("native", "orig", "new"):
            extra = "" if arm == "native" else " --enable-hidraft"
            jobs.append((f"{suite}_{d}_{arm}", suite, arm, f"{base} {dargs}{extra}"))
if ONLY:
    jobs = [j for j in jobs if any(k in j[0] for k in ONLY.split(","))]

os.makedirs(OUT, exist_ok=True)
q: Queue = Queue()
for j in jobs:
    if not os.path.exists(f"{OUT}/{j[0]}.json"):
        q.put(j)
launch_lock = threading.Lock()


def worker(gpu: int) -> None:
    while not q.empty():
        try:
            name, suite, arm, args = q.get_nowait()
        except Exception:
            return
        with launch_lock:  # Stagger launches so JIT caches build once.
            time.sleep(20)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), SRC=SRC[arm])
        t0 = time.time()
        r = subprocess.run(
            [os.path.expanduser("~/venv-sgl/bin/python"), "/ephemeral/hidraft/bench/bench.py",
             name, str(32000 + gpu), OUT, suite, "--", *args.split()],
            env=env, capture_output=True, text=True,
        )
        status = "ok" if r.returncode == 0 else f"FAIL rc={r.returncode} {r.stderr[-300:]!r}"
        print(f"[gpu{gpu}] {name}: {status} ({time.time() - t0:.0f}s)", flush=True)


threads = [threading.Thread(target=worker, args=(g,)) for g in GPUS]
for t in threads:
    t.start()
for t in threads:
    t.join()
print("ALL DONE", flush=True)
