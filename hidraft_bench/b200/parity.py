"""Compare greedy outputs of two smoke.py arms. Usage: parity.py A.json B.json"""

import json
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
ok_all = True
n_cmp = 0
for k in a["prompts"]:
    if k not in b["prompts"]:
        continue
    pa, pb = a["prompts"][k], b["prompts"][k]
    n_cmp += 1
    ia, ib = pa.get("output_ids") or [], pb.get("output_ids") or []
    same = pa["text"] == pb["text"] and ia == ib
    first = next((i for i, (x, y) in enumerate(zip(ia, ib)) if x != y), None)
    ok_all &= same
    print(f"{k:12s} {'MATCH' if same else 'DIFF '} tok {pa['tok']}/{pb['tok']} first_diff={first} "
          f"tau {pa['tau'] and round(pa['tau'], 3)} -> {pb['tau'] and round(pb['tau'], 3)}")
ok_all &= n_cmp > 0
print("PARITY", "OK" if ok_all else "FAIL", a["name"], "vs", b["name"])
sys.exit(0 if ok_all else 1)
