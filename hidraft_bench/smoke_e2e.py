"""E2E greedy parity + acceptance for HiDraft on/off. Usage: e2e.py <name> <port> <out.json> -- <server args...>"""

import json
import os
import subprocess
import sys
import time

import requests

name, port, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
server_args = sys.argv[sys.argv.index("--") + 1 :]
text = open(os.path.expanduser("~/models/vp_longtext.txt")).read()

env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONPATH=os.environ.get("HIDRAFT_SRC", "/ephemeral/hidraft/sglang/python"))
log = open(out_path.replace(".json", ".log"), "w")
proc = subprocess.Popen(
    [os.path.expanduser("~/venv-sgl/bin/python"), "-m", "sglang.launch_server",
     "--port", str(port), "--host", "127.0.0.1", *server_args],
    env=env, stdout=log, stderr=subprocess.STDOUT,
)
base = f"http://127.0.0.1:{port}"
try:
    for _ in range(900):
        if proc.poll() is not None:
            raise SystemExit(f"{name}: server exited, see log")
        try:
            if requests.get(base + "/health_generate", timeout=5).ok:
                break
        except Exception:
            pass
        time.sleep(2)
    else:
        raise SystemExit("server timeout")

    # Prompts: short, ~6K and ~12K tokens (chars/4 heuristic), each asking for a continuation.
    prompts = {
        "short": "Explain how a hash map handles collisions, with a short code example.",
        "6k": text[:24000] + "\n\nSummarize the text above in detail, quoting specific names and numbers:",
        "12k": text[50000:98000] + "\n\nList every person and place mentioned above, with one line each:",
    }
    res = {}
    for key, p in prompts.items():
        outs = []
        for rep in range(2):  # second call is a radix-cache prefix hit
            t0 = time.time()
            r = requests.post(base + "/generate", json={
                "text": p, "sampling_params": {"temperature": 0, "max_new_tokens": 384},
            }, timeout=1200).json()
            dt = time.time() - t0
            mi = r["meta_info"]
            ct = mi["completion_tokens"]
            vc = mi.get("spec_verify_ct") or 0
            outs.append({"text": r["text"], "tok": ct, "prompt_tok": mi["prompt_tokens"],
                         "accept_len": (ct / vc) if vc else None, "sec": dt})
        res[key] = outs
    # Multi-turn: turn 2 extends turn 1's prompt + output (prefix hit covers decode pages).
    turn1 = prompts["6k"] + res["6k"][0]["text"]
    r = requests.post(base + "/generate", json={
        "text": turn1 + "\n\nNow name the three most important people above, one line each:",
        "sampling_params": {"temperature": 0, "max_new_tokens": 256},
    }, timeout=1200).json()
    mi = r["meta_info"]
    vc = mi.get("spec_verify_ct") or 0
    res["turn2"] = [{"text": r["text"], "tok": mi["completion_tokens"], "prompt_tok": mi["prompt_tokens"],
                     "cached_tok": mi.get("cached_tokens"),
                     "accept_len": (mi["completion_tokens"] / vc) if vc else None, "sec": 0}]
    json.dump(res, open(out_path, "w"), indent=1)
    for k, v in res.items():
        print(name, k, [(o["prompt_tok"], o["tok"], round(o["accept_len"] or 0, 3), round(o["sec"], 2)) for o in v])
finally:
    proc.terminate()
    try:
        proc.wait(60)
    except Exception:
        proc.kill()
