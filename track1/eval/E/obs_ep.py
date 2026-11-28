import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import sys, time, json, hashlib, os, math
sub, cond, cpath, seed, out = episode_args(sys.argv[1:], HERE)
sys.path.insert(0, sub)
import numpy as np
import usvnav.coursefile as cf
from usvnav.sim import run_episode
import agent as agent_mod
import mpc as mpc_mod
import planner as planner_mod

EV, TICK, PLANS = [], {}, []
o_eval, o_choose = mpc_mod.MPC.evaluate, mpc_mod.MPC.choose
o_plan, o_esc = planner_mod.Planner.plan, planner_mod.Planner.plan_escape
depth = [0]


def evaluate(self, *a, **k):
    r = o_eval(self, *a, **k)
    seq = a[13] if len(a) > 13 else k.get("seq")
    sl = a[12]
    kind = "ramp" if seq is not None else ("fwd" if sl.start == 0 else "rev")
    EV.append((kind, bool(r[1].all()), bool(r[2].all())))
    return r


def choose(self, *a, **k):
    EV.clear()
    esc = bool(a[12]) if len(a) > 12 else bool(k.get("escape", False))
    v, w = o_choose(self, *a, **k)
    kinds = [e[0] for e in EV]
    if esc:
        br = "esc"
    elif kinds == ["ramp"]:
        br = "ramp"
    else:
        f = EV[kinds.index("fwd")]
        pre = ("g1-" if not EV[0][1] else "allhit-") if kinds[0] == "ramp" else ("guard-" if self.smooth is not None else "")
        br = pre + ("jump" if not f[1] else "jump_hit" if not f[2] else "rev")
    TICK.update(br=br, esc=esc, guard=self.guard_left > 0, v=v, w=w, ntr=len(a[11]))
    return v, w


def plan(self, *a, **k):
    depth[0] += 1
    t0 = time.perf_counter()
    r = o_plan(self, *a, **k)
    depth[0] -= 1
    if depth[0] == 0:
        PLANS.append({"t": TICK.get("t"), "fn": "plan", "hard": a[6] if len(a) > 6 else k.get("hard"), "ok": r[0] is not None,
                      "ms": round(1000 * (time.perf_counter() - t0), 2)})
    return r


def plan_escape(self, *a, **k):
    depth[0] += 1
    t0 = time.perf_counter()
    r = o_esc(self, *a, **k)
    depth[0] -= 1
    PLANS.append({"t": TICK.get("t"), "fn": "plan_escape", "status": r[3], "ms": round(1000 * (time.perf_counter() - t0), 2)})
    return r


mpc_mod.MPC.evaluate, mpc_mod.MPC.choose = evaluate, choose
planner_mod.Planner.plan, planner_mod.Planner.plan_escape = plan, plan_escape

ROWS = []


class Bare(agent_mod.Agent):
    def act(self, obs):
        t = int(obs["t"])
        TICK.clear(); TICK["t"] = t
        np0, used0 = len(PLANS), getattr(self, "esc_used", 0)
        a = self._act(obs)
        st = None
        if self.esc_used > used0:
            esc_p = [p for p in PLANS[np0:] if p["fn"] == "plan_escape"]
            if not esc_p:
                st = "noplan"
            elif esc_p[-1]["status"] == "hard" and self.esc_noplan:
                st = "same"
            else:
                st = esc_p[-1]["status"]
        ROWS.append(dict(TICK, wp=int(obs["wp_index"]), x=float(obs["pose"][0]), y=float(obs["pose"][1]), path_k=self.path_k,
                         esc_used=self.esc_used, esc_until=self.esc_until, hard_wp=self.hard_wp, trig=st))
        return [a[0], a[1]]


course = cf.load(cpath)
ag = Bare(os.path.join(sub, "config.json"))
t0 = time.perf_counter()
res = run_episode(course, ag, condition=cond, seed=seed, tick_limit=6000, record_trace=True)
wall = time.perf_counter() - t0
rows = [[t, round(x, 6), round(y, 6), round(p, 7), v, w] for t, x, y, p, v, w in res.trace]
sha = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
n = len(ROWS)
for i, r in enumerate(ROWS):
    best = math.inf
    for L in course.lanes:
        for rect, vel in L.moving_at(r["t"] * 0.1):
            best = min(best, math.hypot(rect.x - r["x"], rect.y - r["y"]))
    r["ship_d"] = round(best, 2)
trig = []
for i, r in enumerate(ROWS):
    if r["trig"] is None:
        continue
    e = {"t": r["t"], "status": r["trig"], "window": r["esc_until"] > r["t"], "x": round(r["x"], 2), "y": round(r["y"], 2),
         "wp": r["wp"], "path_k": r["path_k"]}
    for dt in (50, 150, 300):
        j = min(i + dt, n - 1)
        e[f"+{dt}"] = {"d": round(math.hypot(ROWS[j]["x"] - r["x"], ROWS[j]["y"] - r["y"]), 2), "wp": ROWS[j]["wp"], "path_k": ROWS[j]["path_k"]}
    trig.append(e)
brs = {}
for r in ROWS:
    brs[r["br"]] = brs.get(r["br"], 0) + 1
near = [r for r in ROWS if r["ship_d"] < 10.0]
d = {"sub": os.path.basename(sub.rstrip("/")), "cond": cond, "course": relative(cpath, pathlib.Path(out).parent), "seed": seed, "outcome": res.outcome, "ticks": res.ticks,
     "wp": res.waypoints_reached, "of": course.n_waypoints, "fuel": res.fuel, "clearance": res.clearance, "wall_s": round(wall, 2),
     "sha": sha, "pose": [float(v) for v in res.pose] if res.pose else None, "detail": res.detail[:300],
     "branches": brs, "esc_ticks": sum(r["esc"] for r in ROWS), "guard_ticks": sum(r["guard"] for r in ROWS),
     "triggers": trig, "plans": PLANS,
     "plan_ms_total": round(sum(p["ms"] for p in PLANS), 1), "plan_ms_max": max((p["ms"] for p in PLANS), default=0.0),
     "ship_lt10": {"n": len(near), "guard": sum(r["guard"] for r in near),
                   "timeline": [[r["t"], r["ship_d"], int(r["guard"]), r["br"], r["v"], round(r["w"], 3)] for r in near]},
     "last": [[r["t"], round(r["x"], 2), round(r["y"], 2), r["br"], r["v"], round(r["w"], 3), r["path_k"], r["ntr"]] for r in ROWS[-60:]]}
json.dump(d, open(out, "w"))
print(json.dumps({k: d[k] for k in ("course", "cond", "outcome", "ticks", "wp", "of", "fuel", "clearance", "wall_s", "branches",
                                    "esc_ticks", "guard_ticks", "plan_ms_total")}), json.dumps(trig))
