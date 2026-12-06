import json, sys
row = sys.argv[1]
def load(v):
    try:
        d = json.load(open(f"micro/{row}_{v}_micro.json"))
        return d, {(c["ctx"], c["bs"]): c for c in d["cells"]}
    except Exception:
        return None, {}
dn, N = load("native"); dh, Hh = load("hidraft")
print(row, "KV native", dn and dn.get("max_total_num_tokens"), "hidraft", dh and dh.get("max_total_num_tokens"))
for k in sorted(set(N) | set(Hh)):
    n, h = N.get(k, {}), Hh.get(k, {})
    f = lambda d, key: ("%6.0f" % d[key]) if d.get(key) else ("  skip" if d.get("skipped") else "     -")
    print(k, "draft/step n %s h %s | verify n %s h %s" % (f(n, "draft_busy_us_per_step"), f(h, "draft_busy_us_per_step"),
                                                        f(n, "verify_busy_us_med"), f(h, "verify_busy_us_med")))
