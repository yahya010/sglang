"""Run benchmark jobs over a pool of GPUs, one TP1 server per GPU.

Usage: run_queue.py JOBS_FILE --gpus 2,3,4,5 [--log DIR]
JOBS_FILE: one job per line, `name<TAB>command`, where the command may use {gpu} and {port}.
Lines starting with # are skipped; a job whose `<name>.done` marker exists in --log is skipped,
so the queue can be restarted. Each job's stdout/stderr goes to <log>/<name>.out.
"""

import argparse
import queue
import subprocess
import threading
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("jobs")
ap.add_argument("--gpus", required=True)
ap.add_argument("--log", default="queue_logs")
ap.add_argument("--wait-free", action="store_true",
                help="before each job, wait until the GPU has been idle for --quiet seconds")
ap.add_argument("--quiet", type=int, default=90)
a = ap.parse_args()
ENV_SH = "/data/ml4/hidraft/env.sh"
log = Path(a.log)
log.mkdir(parents=True, exist_ok=True)

q: "queue.Queue[tuple[str, str]]" = queue.Queue()
for line in Path(a.jobs).read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    name, cmd = line.split("\t", 1)
    if not (log / f"{name}.done").exists():
        q.put((name, cmd))


def gpu_used_mib(gpu: int) -> int:
    out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return int(out.strip() or 0)


def wait_free(gpu: int, quiet_sec: int = 90) -> None:
    """Block until nothing else (e.g. another queue) has used this GPU for quiet_sec."""
    import time

    free_since = None
    while True:
        if gpu_used_mib(gpu) < 2000:
            free_since = free_since or time.time()
            if time.time() - free_since >= quiet_sec:
                return
        else:
            free_since = None
        time.sleep(5)


def worker(gpu: int) -> None:
    while True:
        if a.wait_free:
            wait_free(gpu, a.quiet)
        try:
            name, cmd = q.get_nowait()
        except queue.Empty:
            return
        cmd = cmd.replace("{gpu}", str(gpu)).replace("{port}", str(32000 + gpu))
        # Every job gets the project environment (caches/tmp on /data, CUDA_HOME),
        # whatever shell started the queue.
        cmd = f"source {ENV_SH} && {cmd}"
        print(f"[gpu {gpu}] start {name}", flush=True)
        with open(log / f"{name}.out", "w") as f:
            rc = subprocess.call(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT)
        if rc == 0:
            (log / f"{name}.done").touch()
        print(f"[gpu {gpu}] end {name} rc={rc}", flush=True)


threads = [threading.Thread(target=worker, args=(int(g),)) for g in a.gpus.split(",")]
for t in threads:
    t.start()
for t in threads:
    t.join()
print("QUEUE DONE", flush=True)
