"""Convert NVIDIA specdec_bench prepare_data.py output (SPEED-Bench v1.1 parquet) into the
JSONL layout AIPerf 0.13's SPEED-Bench loaders read: one file per split
(qualitative.jsonl, throughput_{1k,2k,8k,16k,32k}.jsonl) with
{question_id, category, messages:[{role:user, content}...]} per line."""

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for split in ("qualitative", "throughput_1k", "throughput_2k", "throughput_8k", "throughput_16k", "throughput_32k"):
    rows = pq.read_table(src / split / "test.parquet").to_pylist()
    with open(dst / f"{split}.jsonl", "w") as f:
        for r in rows:
            turns = r["turns"] if isinstance(r["turns"], list) else [r["turns"]]
            f.write(json.dumps({"question_id": r["question_id"], "category": r["category"],
                                "messages": [{"role": "user", "content": t} for t in turns]}) + "\n")
    print(split, len(rows))
