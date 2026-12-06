import json, sys
row = sys.argv[1]
n = json.load(open(f"ruler/{row}_native_ruler.json")); h = json.load(open(f"ruler/{row}_hidraft_ruler.json"))
H = {(c["length"], c["task"]): c for c in h["cells"]}
tn = tv = hn = hv = 0
for c in n["cells"]:
    x = H.get((c["length"], c["task"]))
    if not x:
        continue
    same = sum(a["pred"] == b["pred"] for a, b in zip(c["rows"], x["rows"]))
    print(f"{c['task']:16} acc {c['acc']:.2f}->{x['acc']:.2f} tau {c['tau']:.2f}->{x['tau']:.2f} "
          f"decode {c['decode_tps_mean']:.0f}->{x['decode_tps_mean']:.0f} "
          f"({100*(x['decode_tps_mean']/c['decode_tps_mean']-1):+.1f}%) identical {same}/{len(c['rows'])}")
    tn += c["tokens"]; tv += sum(r["verify"] for r in c["rows"]); hn += x["tokens"]; hv += sum(r["verify"] for r in x["rows"])
print("overall tau %.2f -> %.2f" % (tn / tv, hn / hv))
