import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import sys, time, json, hashlib, os
sub, cond, cpath, seed, out = episode_args(sys.argv[1:], HERE)
sys.path.insert(0, sub)
import usvnav.coursefile as cf
from usvnav.sim import run_episode
import agent as agent_mod

class Bare(agent_mod.Agent):
    def act(self, obs):
        a = self._act(obs)
        return [a[0], a[1]]

course = cf.load(cpath)
ag = Bare(os.path.join(sub, "config.json"))
t0 = time.perf_counter()
res = run_episode(course, ag, condition=cond, seed=seed, tick_limit=6000, record_trace=True)
wall = time.perf_counter() - t0
rows = [[t, round(x, 6), round(y, 6), round(p, 7), v, w] for t, x, y, p, v, w in res.trace]
sha = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
n = len(rows)
thin = [r for i, r in enumerate(rows) if i % 5 == 0 or i >= n - 60]
pc = res.per_tick_clearance
d = {"sub": os.path.basename(sub.rstrip("/")), "cond": cond, "course": relative(cpath, pathlib.Path(out).parent), "seed": seed, "outcome": res.outcome,
     "ticks": res.ticks, "time_s": res.ticks * 0.1, "wp": res.waypoints_reached, "of": course.n_waypoints, "fuel": res.fuel,
     "clearance": res.clearance, "min_clear": float(min(pc)) if pc else 0.0, "dist": res.distance if hasattr(res, "distance") else None,
     "wall_s": round(wall, 2), "sha": sha, "pose": [float(v) for v in res.pose] if res.pose else None, "detail": res.detail[:500],
     "trace": thin}
json.dump(d, open(out, "w"))
print(json.dumps({k: v for k, v in d.items() if k != "trace"}))
