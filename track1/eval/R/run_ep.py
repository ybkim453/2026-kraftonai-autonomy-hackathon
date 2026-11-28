import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import sys, time, json, hashlib, os, pathlib, collections
sub, cond, cpath, seed, out = episode_args(sys.argv[1:], HERE)
import fcntl
lockfile=open(out+'.lock','w');fcntl.flock(lockfile,fcntl.LOCK_EX)
if pathlib.Path(out).exists():
    cached=json.loads(pathlib.Path(out).read_text())
    assert cached['seed']==seed
    assert cached['course_sha256']==hashlib.sha256(pathlib.Path(cpath).read_bytes()).hexdigest()
    assert cached['files']==source_hashes(sub)
    print('cached',out);sys.exit(0)
sys.path.insert(0,sub)
from usvnav import coursefile as cf
from usvnav.sim import run_episode
import agent as am
backend='python'
history=collections.deque(maxlen=60)
class Bare(am.Agent):
    def act(self,obs):
        if not hasattr(self.mpc,'_observed'):
            old=self.mpc.choose
            def choose(*args,**kwargs):
                result=old(*args,**kwargs)
                if self._tick%5==0:
                    history.append(dict(t=self._tick,pose=list(args[1]),tracks=[list(t) for t in args[11]],action=list(result),
                                        path_k=self.path_k,esc_used=getattr(self,'esc_used',0)))
                return result
            self.mpc.choose=choose;self.mpc._observed=True
        self._tick=int(obs['t'])
        if self._tick % 1000 == 0:
            print(json.dumps(dict(t=self._tick,wp=int(obs['wp_index']),pose=list(map(float,obs['pose'])))),flush=True)
        a=self._act(obs)
        return [a[0],a[1]]
course=cf.load(cpath);ag=Bare(os.path.join(sub,'config.json'))
t0=time.perf_counter();res=run_episode(course,ag,condition=cond,seed=seed,tick_limit=6000,record_trace=True)
rows=[[t,round(x,6),round(y,6),round(p,7),v,w] for t,x,y,p,v,w in res.trace]
sha=hashlib.sha256(json.dumps(rows).encode()).hexdigest();n=len(rows)
files=source_hashes(sub)
d=dict(sub=os.path.basename(sub),cond=cond,course=relative(cpath,pathlib.Path(out).parent),course_sha256=hashlib.sha256(pathlib.Path(cpath).read_bytes()).hexdigest(),files=files,
       render_backend=backend,seed=seed,outcome=res.outcome,ticks=res.ticks,time_s=res.ticks*.1,wp=res.waypoints_reached,of=course.n_waypoints,fuel=res.fuel,
       clearance=res.clearance,min_clear=float(min(res.per_tick_clearance)) if res.per_tick_clearance else 0.,
       wall_s=round(time.perf_counter()-t0,2),sha=sha,pose=list(map(float,res.pose)) if res.pose else None,detail=res.detail[:500],
       trace=[r for i,r in enumerate(rows) if i%5==0 or i>=n-60],history=list(history),
       esc_used=getattr(ag,'esc_used',None),hard_used=getattr(ag,'hard_used',None),extra_replans=ag.extra_replans)
temp=pathlib.Path(out+'.tmp');temp.write_text(json.dumps(d));temp.replace(out)
print(json.dumps({k:v for k,v in d.items() if k not in ('trace','history','files')}))
