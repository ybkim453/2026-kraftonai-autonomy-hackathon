import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import sys,json,pathlib,math,collections
import numpy as np
from usvnav import coursefile as cf
from usvnav.geometry import Rect,body_distance
from usvnav.score import episode_ratios,condition_score
from usvnav.contest import WEIGHTS
P=output("R")

def label(d):
    o=d['outcome'];tr=d.get('trace',[])
    if o=='goal':return 'goal'
    if o=='out_of_bounds':return 'oob'
    if o=='timeout':
        tail=[r for r in tr if r[0]>=tr[-1][0]-200]
        move=sum(math.dist(a[1:3],b[1:3]) for a,b in zip(tail,tail[1:]))
        return 'stall' if move<2 else 'timeout'
    if o=='dynamic_collision':
        c=cf.load(d['course']);pose=d['pose'];hull=Rect(*pose[:2],3,2,pose[2]);moving=[]
        for ln in c.lanes:moving+=ln.moving_at(d['ticks']*.1)
        if not moving:return 'dynamic:unknown'
        rect,vel=min(moving,key=lambda rv:body_distance(hull,rv[0]))
        dh=abs(math.atan2(math.sin(rect.heading-pose[2]),math.cos(rect.heading-pose[2])))
        return 'dynamic:headon' if dh>3*math.pi/4 else 'dynamic:overtaking' if dh<math.pi/4 else 'dynamic:crossing'
    if o=='static_collision':return 'static'
    return o

def score(d,rf,k=.03,cm=1):
    ent=dict(outcome=d['outcome'],fuel=d['fuel'],clearance=d['clearance'],time=d['ticks'],waypoints=d['wp'],of=d['of'])
    ref=dict(outcome='goal',fuel=k*rf['n_wp'],clearance=max(rf['C_star']*cm,.001),time=rf['T_star']*10,waypoints=rf['n_wp'],of=rf['n_wp'])
    worst=dict(ref,fuel=ref['fuel']/.2,clearance=ref['clearance']*.2,time=ref['time']/.2)
    rat=episode_ratios({'agent':ent,'REF':ref,'WORST':worst},WEIGHTS)['agent']
    return 100*sum(WEIGHTS[q]*rat[q] for q in WEIGHTS)

def load(suite,tag,cond):
    out={}
    if suite=='E':
        tag={'1-1':'v5c','1-2':'v4','1-3':'v5','1-4':'v4'}.get(cond) if tag=='best' else tag
        raw=output('E')/'raw'; pattern=f'{tag}__{cond}__*.json'
    else:
        tag='v5c' if tag=='base' else tag
        raw=P/'raw'; pattern=f'{suite}__{tag}__{cond}__*.json'
    for p in raw.glob(pattern):
        d=json.loads(p.read_text());d['course']=str(resolve(d['course'],p.parent));d['label']=label(d);d.pop('history',None);d.pop('trace',None);out[pathlib.Path(d['course']).stem]=d
    return out

def pair(suite,a,b,cond,partial=False):
    cs=json.loads(((HERE.parent/'E/manifest.json') if suite=='E' else HERE/'R_courses.json').read_text());A=load(suite,a,cond);B=load(suite,b,cond)
    if not partial:assert len(A)==len(B)==len(cs),(suite,a,b,cond,len(A),len(B),len(cs))
    cs=[c for c in cs if c['name'] in A and c['name'] in B]
    assert cs
    for c in cs:
        assert A[c['name']]['seed']==B[c['name']]['seed']==c['seed']
        assert A[c['name']]['course_sha256']==B[c['name']]['course_sha256']
    delta={str(k):float(np.mean([score(B[c['name']],c['reference'],k)-score(A[c['name']],c['reference'],k) for c in cs])) for k in [.01,.03,.05]}
    changes=[dict(course=c['name'],before=A[c['name']]['label'],after=B[c['name']]['label']) for c in cs if A[c['name']]['label']!=B[c['name']]['label']]
    return dict(suite=suite,a=a,b=b,cond=cond,n=len(cs),delta=delta,
                a_score=float(np.mean([score(A[c['name']],c['reference']) for c in cs])),b_score=float(np.mean([score(B[c['name']],c['reference']) for c in cs])),
                a_labels=dict(collections.Counter(A[c['name']]['label'] for c in cs)),b_labels=dict(collections.Counter(B[c['name']]['label'] for c in cs)),changes=changes,
                identical=sum(A[c['name']]['sha']==B[c['name']]['sha'] for c in cs))

def calibrate(partial=False):
    comps=[('1-3','v2','v3',10.73),('1-1','v3','v3b',-1.21)]+[(c,'v3','v4',0.) for c in ('1-1','1-2','1-3','1-4')]+[('1-1','v4','v4b',1.58),('1-1','v4b','v5',-8.88),('1-3','v4','v5',6.84),('1-2','v4','v5',0.),('1-4','v4','v5',0.)]
    oldE={('1-3','v2','v3'):'−8.9 reported; +8.86 archived',('1-1','v3','v3b'):'+0.07',('1-1','v4','v4b'):'+1.49',('1-1','v4b','v5'):'+3.26',('1-3','v4','v5'):'+1.92'}
    out=[];lines=['# R calibration and failure report','', 'PARTIAL ;  not an adoption report.' if partial else 'Full frozen R; 80 courses per condition. Newer minus older throughout.', '', '| Condition | Change | Pairs | Before | After | R Δ (.03) | Prior E prediction | LB Δ | Sign | Rough size |','|---|---|---:|---:|---:|---:|---:|---:|---|---|']
    for cond,a,b,lb in comps:
        try:r=pair('R',a,b,cond,partial)
        except AssertionError:
            if partial:continue
            raise
        d=r['delta']['0.03'];sg=abs(d)<=1 if lb==0 else d*lb>0;rough=abs(d-lb)<=max(2,abs(lb)*.5)
        r.update(lb=lb,sign=sg,rough_size=rough);out.append(r)
        lines.append(f"| {cond} | {a}  to  {b} | {r['n']} | {r['a_score']:.2f} | {r['b_score']:.2f} | {d:+.2f} | {oldE.get((cond,a,b),'0')} | {lb:+.2f} | {'hit' if sg else 'MISS'} | {'hit' if rough else 'MISS'} |")
    lines+=['','Synthetic reference scores are not leaderboard predictions. Family weights/seeds were frozen before any evaluation. Historical E v2 to v3 sign is recomputed separately; old text confused subtraction order.','', '## Completion and first-cause decomposition','', '| Condition | Version | N | Goals | First-cause counts |','|---|---|---:|---:|---|']
    for cond,vs in [('1-1',['v3','v3b','v4','v4b','v5']),('1-2',['v3','v4','v5']),('1-3',['v2','v3','v4','v5']),('1-4',['v3','v4','v5'])]:
        for v in vs:
            ds=load('R',v,cond);cnt=collections.Counter(d['label'] for d in ds.values());n=len(ds)
            lines.append(f"| {cond} | {v} | {n} | {cnt['goal']}/{n} | {dict(cnt)} |")
    lines+=['','## Current-best completion comparison','','| Condition | E complete / evaluated | R complete / evaluated | R first-cause labels |','|---|---:|---:|---|']
    totals=[0,0,0,0]
    for cond in ('1-1','1-2','1-3','1-4'):
        E=load('E','best',cond);R=load('R','base' if cond=='1-1' else 'v5' if cond=='1-3' else 'v4',cond)
        eg=sum(d['label']=='goal' for d in E.values());rg=sum(d['label']=='goal' for d in R.values())
        totals=[totals[0]+eg,totals[1]+len(E),totals[2]+rg,totals[3]+len(R)]
        lines.append(f"| {cond} | {eg}/{len(E)} | {rg}/{len(R)} | {dict(collections.Counter(d['label'] for d in R.values()))} |")
    lines+=['',f'Observed hidden aggregate: 50/80 = 62.5%; historical condition-specific completion estimates are 15/20, 12/20, 8/20, 11/20 (estimates, not observed labels). Current local totals: E {totals[0]}/{totals[1]}, R {totals[2]}/{totals[3]}. Partial rows can be biased by diagnostic scheduling and must not be interpreted as representative rates. Even full R is a stress distribution, not a hidden-set sample.']
    lines+=['','Dynamic type uses relative heading of the vessel closest by true footprint distance at collision. Stall = less than 2 m travel in final 20 simulated seconds of timeout. These terminal first-cause labels avoid double counting; a deeper root cause requires trace inspection.','', '## Paired outcome changes','']
    for r in out:lines += [f"- {r['cond']} {r['a']} to {r['b']}: {r['changes']}; trace-identical {r['identical']}/{r['n']}; Δ at k_f .01/.03/.05: {r['delta']}."]
    controls=[]
    lines+=['','## Separating L1 escape from fine smoothing in 1-1','',
            'The historical v4b to v5 comparison changes both. These local controls separate the mechanisms; they are not additional calibrated leaderboard points. `base` is coarse smoothing plus L1.']
    for a,b,mechanism in [('v4b','base','L1 escape with coarse smoothing'),('base','v5','fine smoothing with L1 held constant')]:
        try:r=pair('R',a,b,'1-1',partial)
        except AssertionError:
            if partial:continue
            raise
        r['mechanism']=mechanism;controls.append(r)
        lines.append(f"- {mechanism}: {r['n']} pairs, Δ {r['delta']}, trace-identical {r['identical']}/{r['n']}; changes {r['changes']}.")
    (P/('R_controls_partial.json' if partial else 'R_controls.json')).write_text(json.dumps(controls,indent=1))
    (P/('R_partial.md' if partial else 'R_report.md')).write_text('\n'.join(lines)+'\n');(P/('R_partial.json' if partial else 'R_report.json')).write_text(json.dumps(out,indent=1))
    print('\n'.join(lines[:18]))
if __name__=='__main__':
    if sys.argv[1]=='calibrate':calibrate('--partial' in sys.argv)
    else:
        r=pair(*sys.argv[1:5],partial='--partial' in sys.argv);print(json.dumps(r,indent=1))
