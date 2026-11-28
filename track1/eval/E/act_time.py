import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import sys, time, json
sub, cond, cpath, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
sub, cpath = (str(resolve(p, HERE)) for p in (sub, cpath))
sys.path.insert(0, sub)
import numpy as np
import usvnav.coursefile as cf
from usvnav.sim import run_episode
import agent as agent_mod
import planner as planner_mod

acc = {"cpu": 0.0, "wall": 0.0, "n": 0, "plans": 0, "plan_s": 0.0}
ticks = []
depth = [0]


def timed(f):
    def g(self, *a, **k):
        depth[0] += 1
        t0 = time.perf_counter()
        r = f(self, *a, **k)
        depth[0] -= 1
        if depth[0] == 0:
            acc["plans"] += 1; acc["plan_s"] += time.perf_counter() - t0
        return r
    return g


planner_mod.Planner.plan = timed(planner_mod.Planner.plan)
if hasattr(planner_mod.Planner, "plan_escape"):
    planner_mod.Planner.plan_escape = timed(planner_mod.Planner.plan_escape)


class Timed(agent_mod.Agent):
    def act(self, obs):
        c0, w0 = time.process_time(), time.perf_counter()
        a = super().act(obs)
        dw = time.perf_counter() - w0
        acc["cpu"] += time.process_time() - c0; acc["wall"] += dw; acc["n"] += 1
        ticks.append(dw)
        return a


ag = Timed(f"{sub}/config.json")
t0 = time.perf_counter()
res = run_episode(cf.load(cpath), ag, condition=cond, seed=seed, tick_limit=6000)
ep = time.perf_counter() - t0
ms = 1000 * np.array(ticks)
print(json.dumps({"sub": pathlib.Path(sub).name, "cond": cond, "course": relative(cpath, HERE), "outcome": res.outcome, "ticks": res.ticks,
                  "act_cpu_s": round(acc["cpu"], 2), "act_wall_s": round(acc["wall"], 2), "episode_wall_s": round(ep, 2),
                  "cpu_ms_tick": round(1000 * acc["cpu"] / acc["n"], 3), "wall_ms_mean": round(float(ms.mean()), 3),
                  "wall_ms_p99": round(float(np.percentile(ms, 99)), 3), "wall_ms_max": round(float(ms.max()), 3),
                  "esc_used": getattr(ag, "esc_used", None), "plans": acc["plans"], "plan_wall_s": round(acc["plan_s"], 3)}))
