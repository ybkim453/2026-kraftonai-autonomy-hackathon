import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import pathlib,json,sys,collections,math
import numpy as np
from analyze import load,score,pair
P=output("R")
suite,base,tag,cond=sys.argv[1:5]
partial='--partial' in sys.argv
r=pair(suite,base,tag,cond,partial);A=load(suite,base,cond);B=load(suite,tag,cond)
cs=[c for c in json.loads(((HERE.parent/'E/manifest.json') if suite=='E' else HERE/'R_courses.json').read_text()) if c['name'] in A and c['name'] in B]
common=[c for c in cs if A[c['name']]['outcome']==B[c['name']]['outcome']=='goal']
r['rescued']=[c['name'] for c in cs if A[c['name']]['outcome']!='goal' and B[c['name']]['outcome']=='goal']
r['lost']=[c['name'] for c in cs if A[c['name']]['outcome']=='goal' and B[c['name']]['outcome']!='goal']
r['new_unsafe']=[c['name'] for c in cs if B[c['name']]['outcome'] in ('dynamic_collision','static_collision','out_of_bounds','crash','invalid_action','time_overrun') and A[c['name']]['outcome']!=B[c['name']]['outcome']]
r['common_metrics']={q:dict(base_median=float(np.median([A[c['name']][q] for c in common])),candidate_median=float(np.median([B[c['name']][q] for c in common])),median_ratio=float(np.median([B[c['name']][q]/max(A[c['name']][q],1e-12) for c in common]))) for q in ['fuel','clearance','ticks']} if common else {}
r['sensitivity']={f'kf={k},c={cm}':float(np.mean([score(B[c['name']],c['reference'],k,cm)-score(A[c['name']],c['reference'],k,cm) for c in cs])) for k in [.01,.03,.05] for cm in [.85,1,1.15]}
x=np.array([score(B[c['name']],c['reference'])-score(A[c['name']],c['reference']) for c in cs]);rng=np.random.default_rng(2026102906)
r['course_bootstrap_95']=np.percentile(x[rng.integers(0,len(x),(4000,len(x)))].mean(axis=1),[2.5,97.5]).tolist()
r['bootstrap_caveat']='Uncertainty within this synthetic course distribution, not a hidden-set confidence interval.'
r['by_family']={f:dict(n=sum(c['family']==f for c in cs),delta=float(np.mean([score(B[c['name']],c['reference'])-score(A[c['name']],c['reference']) for c in cs if c['family']==f]))) for f in sorted({c['family'] for c in cs})}
out=P/'comparisons';out.mkdir(exist_ok=True);f=out/f'{suite}__{base}__{tag}__{cond}.json';f.write_text(json.dumps(r,indent=1));print(json.dumps(r,indent=1))
