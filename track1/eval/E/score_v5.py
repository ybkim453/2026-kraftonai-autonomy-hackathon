import sys, os, copy
import numpy as np
import score_E as E
from usvnav.contest import WEIGHTS

base, tag, cond = sys.argv[1], sys.argv[2], sys.argv[3]
EXPECT = {"1-1": 86, "1-3": 86, "1-2": 8, "1-4": 8}
raw = E.load_raw()
names = [n for n in E.courses_of(raw, cond) if E.get(raw, base, cond, n) and not (cond == "1-2" and n == "practice-04")]
miss = [n for n in names if E.get(raw, tag, cond, n) is None]
assert not miss, f"{tag} missing {len(miss)}: {miss[:5]}"
assert len(names) == EXPECT[cond], f"{len(names)} pairs, expected {EXPECT[cond]}"
bad = [n for n in names if E.get(raw, base, cond, n)["seed"] != E.get(raw, tag, cond, n)["seed"]]
assert not bad, f"seed mismatch: {bad}"
R0 = copy.deepcopy(E.REFS)


def scores(k_f, cm, nm=None):
    E.REFS = {k: dict(v, C_star=v["C_star"] * cm) for k, v in R0.items()}
    rs, per = E.ref_scores(raw, cond, [base, tag], k_f, nm or names)
    E.REFS = R0
    return rs, per


print(f"## {cond}: {base} -> {tag}, {len(names)} pairs")
print("| k_f | C* x0.85 | C* x1 | C* x1.15 |")
for k_f in (0.01, 0.02, 0.03, 0.05):
    row = []
    for cm in (0.85, 1.0, 1.15):
        rs, _ = scores(k_f, cm)
        row.append(f"{100 * rs[base]['total']:.2f} -> {100 * rs[tag]['total']:.2f} ({100 * (rs[tag]['total'] - rs[base]['total']):+.2f})")
    print(f"| {k_f} | " + " | ".join(row) + " |")

A = {n: E.get(raw, base, cond, n) for n in names}
B = {n: E.get(raw, tag, cond, n) for n in names}
KNOWN = ("goal", "dynamic_collision", "static_collision", "out_of_bounds", "timeout", "crash", "invalid_action", "time_overrun")
oc = lambda d: dict({o: sum(1 for r in d.values() if r["outcome"] == o) for o in KNOWN},
                    other=sum(1 for r in d.values() if r["outcome"] not in KNOWN))
print("outcomes base", oc(A), "\noutcomes tag ", oc(B))
for n in names:
    if A[n]["outcome"] != B[n]["outcome"]:
        tagw = "rescued" if B[n]["outcome"] == "goal" else "lost" if A[n]["outcome"] == "goal" else "swap"
        print(f"  {tagw}: {n} {A[n]['outcome']} -> {B[n]['outcome']} (wp {B[n]['wp']}/{B[n]['of']}, ticks {B[n]['ticks']})")
com = [n for n in names if A[n]["outcome"] == "goal" and B[n]["outcome"] == "goal"]
if com:
    fr = np.array([B[n]["fuel"] / A[n]["fuel"] if A[n]["fuel"] > 0 else np.nan for n in com])
    cr = np.array([(B[n]["clearance"] - A[n]["clearance"]) / A[n]["clearance"] for n in com])
    tr = np.array([(B[n]["ticks"] - A[n]["ticks"]) / A[n]["ticks"] for n in com])
    pa = np.percentile([A[n]["clearance"] for n in com], 10); pb = np.percentile([B[n]["clearance"] for n in com], 10)
    print(f"common completions {len(com)}: fuel ratio median {np.nanmedian(fr):.3f}; clearance change median {100 * np.median(cr):+.1f} %, "
          f"p10 {pa:.3f} -> {pb:.3f} ({100 * (pb - pa) / pa:+.1f} %), worst {100 * cr.min():+.1f} % ({com[int(cr.argmin())]}); "
          f"ticks change median {100 * np.median(tr):+.2f} %")
if cond in ("1-2", "1-4"):
    _, per = scores(0.03, 1.0)
    es = lambda v, n: sum(WEIGHTS[i] * per[v][n][i] for i in ("fuel", "clearance", "time"))
    if com:
        print(f"episode score improved on {sum(es(tag, n) > es(base, n) for n in com)}/{len(com)} common completions")
    loo = []
    for n in names:
        rs, _ = scores(0.03, 1.0, [m for m in names if m != n])
        loo.append(100 * (rs[tag]["total"] - rs[base]["total"]))
    print(f"leave-one-out delta (k_f 0.03): mean {np.mean(loo):+.2f}, min {min(loo):+.2f}, max {max(loo):+.2f}")
