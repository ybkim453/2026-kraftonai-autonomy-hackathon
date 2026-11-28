import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import sys, json, glob, os, math
import numpy as np
from usvnav import coursefile as cf
from usvnav.score import episode_ratios, condition_score
from usvnav.contest import WEIGHTS
from usvnav.geometry import Rect, body_distance, polygon_distance

L1 = str(HERE)
RAW = str(output("E") / "raw")
REFS = {os.path.basename(k): v for k, v in json.load(open(f"{L1}/ref.json")).items()}


SAME = {"1-1": {"v2": "v3", "v4": "v3"}, "1-3": {"v3b": "v3", "v4b": "v4", "v3": "v4"},
        "1-2": {"v2": "v3", "v3b": "v3", "v4b": "v4"}, "1-4": {"v2": "v3", "v3b": "v3", "v4b": "v4"}}
VERS = ["v2", "v3", "v3b", "v4", "v4b"]


def load_raw():
    out = {}
    for p in glob.glob(f"{RAW}/*.json"):
        v, c, n = os.path.basename(p)[:-5].split("__")
        out[(v, c, n)] = json.load(open(p))
        out[(v, c, n)]["course"] = str(resolve(out[(v, c, n)]["course"], pathlib.Path(p).parent))
    return out



EXCLUDE = {"e09-h-outback", "e14-m-outback"}
GROUP = os.environ.get("E_GROUP", "")


def courses_of(raw, cond):
    import re
    return sorted({n for (v, c, n) in raw if c == cond and n not in EXCLUDE and (not GROUP or re.search(GROUP, n))})


def get(raw, v, cond, n):
    seen = set()
    r = raw.get((v, cond, n))
    while r is None and v in SAME.get(cond, {}) and v not in seen:
        seen.add(v); v = SAME[cond][v]
        r = raw.get((v, cond, n))
    return r


def entry(r):
    return {"outcome": r["outcome"], "fuel": r["fuel"], "clearance": r["clearance"], "time": r["ticks"], "waypoints": r["wp"], "of": r["of"]}


def ref_entry(n, cpath, k_f):
    rf = REFS[os.path.basename(cpath)]
    return {"outcome": "goal", "fuel": k_f * rf["n_wp"], "clearance": max(rf["C_star"], 1e-3), "time": rf["T_star"] * 10.0,
            "waypoints": rf["n_wp"], "of": rf["n_wp"]}


def worst_entry(ref):
    return {"outcome": "goal", "fuel": ref["fuel"] / 0.2, "clearance": ref["clearance"] * 0.2, "time": ref["time"] / 0.2,
            "waypoints": ref["of"], "of": ref["of"]}


def ref_scores(raw, cond, vers, k_f, names=None):
    """per version: condition score vs {REF, WORST}, and per-episode {name: (score, item ratios)}."""
    names = names or courses_of(raw, cond)
    res, per = {}, {}
    for v in vers:
        eps, pe = [], {}
        for n in names:
            r = get(raw, v, cond, n)
            if r is None: continue
            ref = ref_entry(n, r["course"], k_f)
            er = episode_ratios({v: entry(r), "REF": ref, "WORST": worst_entry(ref)}, WEIGHTS)
            eps.append({v: er[v]})
            pe[n] = er[v]
        if not eps: continue
        res[v] = condition_score(eps, WEIGHTS)[v]
        per[v] = pe
    return res, per


def field_scores(raw, cond, vers, names=None):
    names = names or courses_of(raw, cond)
    eps = []
    for n in names:
        ent = {v: entry(get(raw, v, cond, n)) for v in vers if get(raw, v, cond, n)}
        eps.append(episode_ratios(ent, WEIGHTS))
    return condition_score(eps, WEIGHTS)



_courses = {}
def course(p):
    if p not in _courses: _courses[p] = cf.load(p)
    return _courses[p]


def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi


def classify(r):
    o = r["outcome"]
    if o == "goal": return "goal", ""
    c = course(r["course"])
    tr = r["trace"]
    pose = r["pose"] or tr[-1][1:4]
    full = [row for row in tr if row[0] >= tr[-1][0] - 59]
    sp = 0.0
    if len(full) > 10:
        a, b = full[-11], full[-1]
        sp = math.dist(a[1:3], b[1:3]) / ((b[0] - a[0]) * 0.1)
    vcmd = tr[-1][4]
    if o == "dynamic_collision":
        t = r["ticks"] * 0.1
        best = None
        for L in c.lanes:
            for rect, vel in L.moving_at(t):
                d = math.dist((rect.x, rect.y), pose[:2])
                if best is None or d < best[0]: best = (d, rect, vel)
        if best is None: return "dyn:unknown", ""
        _, rect, vel = best
        vh = math.atan2(vel[1], vel[0])
        rel = abs(wrap(vh - pose[2]))
        brg = abs(wrap(math.atan2(rect.y - pose[1], rect.x - pose[0]) - pose[2]))
        kind = "head-on" if rel > 3 * math.pi / 4 else "crossing" if rel > math.pi / 4 else "same-dir"
        where = "bow" if brg < math.pi / 4 else "side" if brg < 3 * math.pi / 4 else "stern"
        state = "ego-stopped" if sp < 0.25 else "ego-reversing" if vcmd < 0 else "ego-moving"
        return f"dyn:{kind}", f"{where},{state},v_ego={sp:.2f},v_ship={math.hypot(*vel):.2f}"
    if o == "static_collision":
        hull = Rect(pose[0], pose[1], 3.0, 2.0, pose[2])
        best = min(((body_distance(hull, b.shape), b.cls) for b in c.bodies), default=(9e9, "?"))
        state = "reversing" if vcmd < 0 else "stopped" if sp < 0.25 else "moving"
        return f"static:{best[1]}", f"{state},v={sp:.2f}"
    if o == "out_of_bounds":
        return "oob", f"{'reversing' if vcmd < 0 else 'moving'},v={sp:.2f}"
    if o == "timeout":

        xs = [(row[0], row[1], row[2]) for row in tr if row[0] % 5 == 0]
        win = 300
        stuck_ticks = 0
        for i in range(len(xs)):
            j = i
            while j + 1 < len(xs) and math.dist(xs[i][1:], xs[j + 1][1:]) < 2.0: j += 1
            stuck_ticks = max(stuck_ticks, xs[j][0] - xs[i][0])
        nxt = c.waypoints[min(r["wp"], c.n_waypoints - 1)]
        dn = math.dist(pose[:2], nxt)
        kind = "timeout:stuck" if stuck_ticks >= 600 else "timeout:slow/loop"
        return kind, f"wp {r['wp']}/{r['of']},longest_still={stuck_ticks / 10:.0f}s,d_next={dn:.0f}m"
    return o, r.get("detail", "")[:80]



LB = {"1-1": {"v2": 39.14, "v3": 39.13, "v3b": 37.92, "v4": 39.17, "v4b": 40.71}, "1-2": {"v3": 32.11, "v4": 32.12},
      "1-3": {"v2": 3.99, "v3": 14.72, "v4": 14.72}, "1-4": {"v3": 30.40, "v4": 30.06}}
BEST = {"1-1": "v4b", "1-2": "v4", "1-3": "v4", "1-4": "v4"}


def decompose(raw, cond, v, k_f, names):
    _, per = ref_scores(raw, cond, [v], k_f, names)
    pe = per[v]
    N = len(names)
    sc = {n: sum(WEIGHTS[i] * pe[n][i] for i in ("fuel", "clearance", "time")) for n in names}
    done = [n for n in names if get(raw, v, cond, n)["outcome"] == "goal"]
    qbar = np.mean([sc[n] for n in done]) if done else 0.0
    loss = {}
    rows = []
    for n in names:
        r = get(raw, v, cond, n)
        k, det = classify(r)
        if k == "goal":
            for i in ("fuel", "clearance", "time"):
                loss.setdefault(f"quality:{i}", [0.0, 0.0, 0])
                loss[f"quality:{i}"][0] += WEIGHTS[i] * (1 - pe[n][i]); loss[f"quality:{i}"][1] += WEIGHTS[i] * (1 - pe[n][i]); loss[f"quality:{i}"][2] += 1
        else:
            loss.setdefault(k, [0.0, 0.0, 0])
            loss[k][0] += 1 - sc[n]; loss[k][1] += max(0.0, qbar - sc[n]); loss[k][2] += 1
            rows.append((n, k, det, r["ticks"], r["wp"], r["of"]))
    return {k: (100 * a / N, 100 * b / N, c) for k, (a, b, c) in loss.items()}, rows, qbar, sc


def stalls(r, v_still=0.05, min_s=5.0):
    """total seconds spent in still periods (>= min_s) before the end, from the thinned trace (every 5th tick)"""
    tr = [row for row in r["trace"] if row[0] % 5 == 0]
    tot, run = 0.0, 0.0
    for a, b in zip(tr, tr[1:]):
        if math.dist(a[1:3], b[1:3]) < v_still * 0.5:
            run += 0.5
        else:
            if run >= min_s: tot += run
            run = 0.0
    return tot + (run if run >= min_s else 0.0)


def full(k_f):
    raw = load_raw()
    for cond in ("1-1", "1-2", "1-3", "1-4"):
        names = courses_of(raw, cond)
        if not names: continue
        v = BEST[cond]
        if not all(get(raw, v, cond, n) for n in names): continue
        loss, rows, qbar, sc = decompose(raw, cond, v, k_f, names)
        tot = 100 * np.mean([sc[n] for n in names])
        print(f"\n### {cond} loss decomposition, {v}, {len(names)} courses: E score {tot:.2f}, mean completed-episode score {qbar:.3f}")
        print("| loss item | episodes | points lost (vs 1.0) | points lost (vs completing at mean quality) |")
        for k, (a, b, c) in sorted(loss.items(), key=lambda kv: -kv[1][0]):
            print(f"| {k} | {c} | {a:.2f} | {b:.2f} |" if not k.startswith("quality") else f"| {k} | {c} | {a:.2f} | - |")
        print("failures:")
        for row in rows: print("  ", row)
        done = [n for n in names if get(raw, v, cond, n)["outcome"] == "goal"]
        tq = [get(raw, v, cond, n)["ticks"] / (10 * REFS[os.path.basename(get(raw, v, cond, n)["course"])]["T_star"]) for n in done]
        cq = [get(raw, v, cond, n)["clearance"] / max(REFS[os.path.basename(get(raw, v, cond, n)["course"])]["C_star"], 1e-3) for n in done]
        fq = [get(raw, v, cond, n)["fuel"] for n in done]
        st = [stalls(get(raw, v, cond, n)) for n in done]
        print(f"completed {len(done)}: time/T* median {np.median(tq):.3f} (p90 {np.percentile(tq, 90):.3f}); clearance/C* median {np.median(cq):.3f} "
              f"(p10 {np.percentile(cq, 10):.3f}); fuel median {np.median(fq):.2f} (p90 {np.percentile(fq, 90):.2f}); "
              f"still>=5s total per episode median {np.median(st):.1f}s, mean {np.mean(st):.1f}s, episodes with >=20 s still {sum(1 for x in st if x >= 20)}")


def whatif(k_f):
    """lever estimates on E: recompute the REF-field score of the current best version per condition with one change applied
    to its episode entries (each scenario stated in its label)."""
    raw = load_raw()
    for cond in ("1-1", "1-2", "1-3", "1-4"):
        names = courses_of(raw, cond)
        v = BEST[cond]
        if not names or not all(get(raw, v, cond, n) for n in names): continue
        base = {n: entry(get(raw, v, cond, n)) for n in names}
        done = [n for n in names if base[n]["outcome"] == "goal"]
        mean_done = {i: float(np.mean([base[n][i] for n in done])) for i in ("fuel", "clearance", "time")}
        def score(mod):
            eps = []
            for n in names:
                r = get(raw, v, cond, n)
                ref = ref_entry(n, r["course"], k_f)
                e = mod(n, dict(base[n]), r, ref)
                eps.append({v: episode_ratios({v: e, "REF": ref, "WORST": worst_entry(ref)}, WEIGHTS)[v]})
            return 100 * condition_score(eps, WEIGHTS)[v]["total"]
        s0 = score(lambda n, e, r, ref: e)
        sc = []
        def fuelx(f):
            return lambda n, e, r, ref: dict(e, fuel=e["fuel"] * f)
        sc.append(("fuel x0.2 (1-1 smoothing ratio v4b/v4, all completed)", fuelx(0.2)))
        sc.append(("fuel x0.05 (fuel ~0.1-0.3 per course: tiny per-tick command steps)", fuelx(0.05)))
        sc.append(("clearance -> max(own, 0.7 C*), time +5 %", lambda n, e, r, ref: dict(e, clearance=max(e["clearance"], 0.7 * ref["clearance"]), time=e["time"] * 1.05) if e["outcome"] == "goal" else e))
        def fix(kinds):
            def m(n, e, r, ref):
                k, _ = classify(r)
                if any(k.startswith(x) for x in kinds):
                    T = max(ref["time"] * 1.06, 1.0)
                    return {"outcome": "goal", "fuel": mean_done["fuel"], "clearance": min(mean_done["clearance"], ref["clearance"]), "time": T, "waypoints": e["of"], "of": e["of"]}
                return e
            return m
        sc.append(("all timeouts:stuck completed at mean quality", fix(["timeout"])))
        sc.append(("all dynamic collisions completed at mean quality", fix(["dyn"])))
        sc.append(("all failures completed at mean quality", fix(["timeout", "dyn", "static", "oob"])))
        print(f"\n### {cond} what-if, {v}: base {s0:.2f}")
        print("| scenario | E score | gain |")
        for lab, m in sc:
            x = score(m)
            print(f"| {lab} | {x:.2f} | {x - s0:+.2f} |")


def report(k_f):
    raw = load_raw()
    print(f"k_f = {k_f}")
    for cond in ("1-1", "1-2", "1-3", "1-4"):
        names = courses_of(raw, cond)
        if not names: continue
        vers = [v for v in VERS if all(get(raw, v, cond, n) for n in names)]
        rs, _ = ref_scores(raw, cond, vers, k_f, names)
        print(f"\n### {cond} calibration ({len(names)} courses)")
        print("| ver | E REF-field | leaderboard | E delta vs v3 | LB delta vs v3 |")
        for v in vers:
            if v not in LB[cond]: continue
            d = 100 * (rs[v]["total"] - rs["v3"]["total"]); dl = LB[cond][v] - LB[cond]["v3"]
            print(f"| {v} | {100 * rs[v]['total']:.2f} | {LB[cond][v]:.2f} | {d:+.2f} | {dl:+.2f} |")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "whatif":
        whatif(float(sys.argv[2])); sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "full":
        full(float(sys.argv[2])); sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        report(float(sys.argv[2])); sys.exit()
    k_f = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
    raw = load_raw()
    for cond in ("1-1", "1-2", "1-3", "1-4"):
        names = courses_of(raw, cond)
        if not names: continue
        vers = [v for v in VERS if all(get(raw, v, cond, n) for n in names)]
        print(f"\n## {cond}  ({len(names)} courses)  versions {vers}")
        rs, _ = ref_scores(raw, cond, vers, k_f, names)
        fs = field_scores(raw, cond, vers, names)
        common = [n for n in names if all(get(raw, v, cond, n)["outcome"] == "goal" for v in vers)]
        print(f"| ver | goal | dyn | static | oob | timeout | REF-field score | fuel r | clr r | time r | versions-field score | mean fuel (common {len(common)}) | mean clr | mean ticks |")
        for v in vers:
            rr = [get(raw, v, cond, n) for n in names]
            oc = [x["outcome"] for x in rr]
            cm = [get(raw, v, cond, n) for n in common]
            print(f"| {v} | {oc.count('goal')} | {oc.count('dynamic_collision')} | {oc.count('static_collision')} | {oc.count('out_of_bounds')} | {oc.count('timeout')} "
                  f"| {100 * rs[v]['total']:.2f} | {rs[v]['fuel']:.3f} | {rs[v]['clearance']:.3f} | {rs[v]['time']:.3f} | {100 * fs[v]['total']:.2f} "
                  f"| {np.mean([x['fuel'] for x in cm]) if cm else float('nan'):.2f} | {np.mean([x['clearance'] for x in cm]) if cm else float('nan'):.3f} | {np.mean([x['ticks'] for x in cm]) if cm else float('nan'):.0f} |")
