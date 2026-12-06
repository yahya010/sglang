"""Lossless check that tolerates numerical near-ties.

Where native speculative decoding is not bit-stable against changes in the accept
pattern (8B and Flash-Next on B200), byte parity between arms cannot be expected. Instead
teacher-force each arm's greedy output through a no-spec server of the same target and
measure, at every output position, margin = top-1 logprob - logprob of the emitted token.
A lossless arm only ever emits the argmax or a near-tie (margin ~0); a lossy arm would emit
clearly sub-optimal tokens. Native spec output is the baseline.

Usage: tie_check.py --port P --model PATH SMOKE.json [SMOKE.json ...] > out.json
(the no-spec server must already be running on P).
"""

import argparse
import json

import requests
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--model", required=True)
ap.add_argument("files", nargs="+")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
base = f"http://127.0.0.1:{a.port}"


def prompt_ids(question_id: str) -> list[int]:
    import pyarrow.parquet as pq

    for split in ("qualitative", "throughput_16k", "throughput_32k"):
        p = f"/data/ml4/hidraft/datasets/speedbench_raw/{split}/test-00000-of-00001.parquet"
        for r in pq.read_table(p).to_pylist():
            if r["question_id"] == question_id:
                text = tok.apply_chat_template([{"role": "user", "content": r["turns"][0]}],
                                               tokenize=False, add_generation_prompt=True)
                return tok(text, add_special_tokens=False)["input_ids"]
    raise KeyError(question_id)


out = {}
for f in a.files:
    d = json.load(open(f))
    rows = {}
    for key, p in d["prompts"].items():
        pids = prompt_ids(p["question_id"])
        assert len(pids) == p["prompt_tok"], (key, len(pids), p["prompt_tok"])
        ids = pids + p["output_ids"]
        r = requests.post(base + "/generate", json={
            "input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": 1},
            "return_logprob": True, "logprob_start_len": len(pids), "top_logprobs_num": 1,
        }, timeout=3600).json()
        mi = r["meta_info"]
        chosen = mi["input_token_logprobs"]
        top = mi["input_top_logprobs"]
        margins = []
        for i in range(len(p["output_ids"])):
            lp = chosen[i][0]
            if lp is None or not top[i]:
                continue
            margins.append(max(0.0, top[i][0][0] - lp))
        s = sorted(margins)
        rows[key] = {"n": len(margins), "max": s[-1], "p99": s[int(0.99 * (len(s) - 1))],
                     "n_gt_0.01": sum(m > 0.01 for m in s), "n_gt_0.1": sum(m > 0.1 for m in s),
                     "n_gt_1": sum(m > 1.0 for m in s)}
    out[d["name"]] = rows
print(json.dumps(out, indent=1))
