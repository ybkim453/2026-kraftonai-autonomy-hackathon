import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import pathlib,json,sys,hashlib,datetime,collections
import numpy as np
P=output('P');sys.path.insert(0,str(HERE.parent/'R'))
from analyze import score,label
M=json.loads((HERE/'manifest.json').read_text());cs={c['name']:c for c in M};V=json.loads((P/'versions.json').read_text());raw={};invalid=[]
for p in (P/'raw').glob('*.json'):
 d=json.loads(p.read_text());_,v,cond,name=p.stem.split('__',3);c=cs[name]
 if d['seed']!=c['seed'] or d['course_sha256']!=c['sha256'] or d['files']!=V['hashes'][v]:invalid.append(str(p));continue
 d['course']=str(resolve(d['course'],p.parent))
 raw[(v,cond,name)]=d
assert not invalid,invalid
items=[('D2','1-1','v3','v3b',-1.21),('D4','1-1','v4','v4b',1.54),('D5','1-1','v4b','v5',-8.88),('D6','1-3','v4','v5',6.84),('D8','1-1','v4b','v5c',0),('D9','1-1','v5c','v6',-2.4),('D10','1-2','v5','v6',-1.47),('D3','1-1','v3','v4',0),('D1','1-3','v2','v3',10.73),('D7a','1-2','v4','v5',0),('D7b','1-4','v4','v5',0),('D3b','1-3','v3','v4',0)]
def cls(x):return '0' if abs(x)<.5 else '+' if x>0 else '-'
def family(c):return c['suite'] if c['k']==-1 else 'P-'+c['suite']
results=[];metrics=[]
for did,cond,a,b,lb in items:
 expected=[c for c in M if c['selected'] and (cond not in ['1-2','1-4'] or c['raster'])]
 paired=[c for c in expected if (a,cond,c['name']) in raw and (b,cond,c['name']) in raw]
 r=dict(id=did,cond=cond,a=a,b=b,lb=lb,expected=len(expected),n=len(paired),complete=len(expected)==len(paired),families={},changes=[],predicted='unverified',hit=False)
 family_samples={}; rng=np.random.default_rng(2026102903)
 for fam in ['E','R','P-E','P-R']:
  cc=[c for c in paired if family(c)==fam]
  if not cc:continue
  A=[raw[(a,cond,c['name'])] for c in cc];B=[raw[(b,cond,c['name'])] for c in cc]
  af=np.array([d['outcome']!='goal' for d in A],int);bf=np.array([d['outcome']!='goal' for d in B],int)
  sa=np.array([score(d,c['reference']) for d,c in zip(A,cc)]);sb=np.array([score(d,c['reference']) for d,c in zip(B,cc)])
  bases=sorted({c['base'] for c in cc}); vals=[]
  for base in bases:
   ix=[i for i,c in enumerate(cc) if c['base']==base];vals.append([float(np.mean((bf-af)[ix])),float(np.mean((sb-sa)[ix]))])
  vals=np.array(vals); draws=np.random.default_rng(2026102903+(0 if fam.endswith('E') else 1)).integers(0,len(bases),size=(5000,len(bases)))
  samples=vals[draws].mean(axis=1);family_samples[fam]=samples
  st=dict(n=len(cc),bases=len(bases),failures_a=int(af.sum()),failures_b=int(bf.sum()),p_failure_a=float(af.mean()),p_failure_b=float(bf.mean()),delta_failures=int((bf-af).sum()),new_failures=int(((af==0)&(bf==1)).sum()),rescues=int(((af==1)&(bf==0)).sum()),score_a=float(sa.mean()),score_b=float(sb.mean()),delta_score=float((sb-sa).mean()),delta_failure_ci_9875=np.quantile(samples[:,0],[.00625,.99375]).tolist(),delta_score_ci_9875=np.quantile(samples[:,1],[.00625,.99375]).tolist(),sensitivity={str(k):float(np.mean([score(y,c['reference'],k)-score(x,c['reference'],k) for c,x,y in zip(cc,A,B)])) for k in [.01,.03,.05]})
  r['families'][fam]=st
  for c,x,y in zip(cc,A,B):
   if x['outcome']!=y['outcome']:r['changes'].append(dict(course=c['name'],family=fam,before=x['outcome'],after=y['outcome'],ticks_a=x['ticks'],ticks_b=y['ticks']))
 if len(family_samples)==4:
  samples=sum(family_samples.values())/4
  r['delta_score']=float(np.mean([f['delta_score'] for f in r['families'].values()]));r['score_ci95']=np.quantile(samples[:,1],[.025,.975]).tolist()
  r['delta_p_failure']=float(np.mean([f['p_failure_b']-f['p_failure_a'] for f in r['families'].values()]));r['failure_ci95']=np.quantile(samples[:,0],[.025,.975]).tolist()
  r['raw_score_class']=cls(r['delta_score'])
  if r['complete']:
   dfs=[f['delta_failures'] for f in r['families'].values()]
   if max(dfs)>0:r['predicted']='-';r['reason']='at least one family gains failures'
   elif min(dfs)<0:r['predicted']='+';r['reason']='failure improvement with no family worse'
   elif abs(r['delta_score'])>=.5 and (r['score_ci95'][0]>0 or r['score_ci95'][1]<0):r['predicted']=cls(r['delta_score']);r['reason']='failure tie; score threshold and paired cluster CI pass'
   else:r['predicted']='0';r['reason']='failure tie; score threshold or CI fails'
   r['hit']=r['predicted']==cls(lb);r['gate']=max(dfs)<=0 and r['delta_p_failure']<0
 r['strata']={}
 for k in [-1,0,1,2,3]:
  cc=[c for c in paired if c['k']==k]
  if cc:r['strata'][str(k)]=dict(n=len(cc),delta_failures=sum(int(raw[(b,cond,c['name'])]['outcome']!='goal')-int(raw[(a,cond,c['name'])]['outcome']!='goal') for c in cc),delta_score=float(np.mean([score(raw[(b,cond,c['name'])],c['reference'])-score(raw[(a,cond,c['name'])],c['reference']) for c in cc])))
 results.append(r)
for (v,cond) in sorted({(v,c) for v,c,n in raw}):
 for fam in ['E','R','P-E','P-R']:
  rr=[(cs[n],d) for (vv,co,n),d in raw.items() if vv==v and co==cond and family(cs[n])==fam]
  if not rr:continue
  metrics.append(dict(version=v,cond=cond,family=fam,n=len(rr),failure_probability=sum(d['outcome']!='goal' for c,d in rr)/len(rr),expected_score=float(np.mean([score(d,c['reference']) for c,d in rr])),outcomes=dict(collections.Counter(d['outcome'] for c,d in rr))))
primary=results[:7];hits=sum(r['hit'] for r in primary);complete=all(r['complete'] for r in primary)
passed=complete and hits>=6 and all(next(r for r in primary if r['id']==did)['hit'] for did in ['D5','D6','D9','D10'])
frozen=json.loads((P/'FROZEN.json').read_text());fhash=hashlib.sha256((P/'FROZEN.json').read_bytes()).hexdigest()
summary=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),complete=complete,hits=hits,passed=passed,verdict='USABLE' if passed else 'NOT USABLE',results=results,metrics=metrics,raw_count=len(raw),frozen_sha256=fhash)
(P/'calibration.json').write_text(json.dumps(summary,indent=1))
lines=['# P calibration report',f"Verdict: {'USABLE' if passed else 'NOT USABLE'} ;  {hits}/7 primary hits; {'complete fixed selection' if complete else 'INCOMPLETE: unverified items are not hits'}.",'| Item | Predicted | LB Δ/class | Hit |','|---|---|---|---|']
for r in primary:lines.append(f"| {r['id']} | {r['predicted']} | {r['lb']:+.2f} / {cls(r['lb'])} | {'yes' if r['hit'] else 'MISS' if r['complete'] else 'unverified'} |")
lines += [f"Critical signs D5/D9/D10 negative, D6 positive: {'PASS' if all(next(r for r in primary if r['id']==d)['hit'] for d in ['D5','D6','D9','D10']) else 'FAIL or incomplete'}.", '1-3 rejected candidates: none evaluated; calibration prerequisite not passed.' if not passed else '1-3 rejected candidates: pending time-budget decision; none yet passes.', f"Coverage: {len(raw)} records; fixed target: 16 bases for 1-1/1-3, 8 for raster, originals + K=4.", 'Functional evaluation only.', '', '## Frozen population and actual coverage', '',f"Freeze SHA256: `{fhash}`. Historical population: E86 and R80. This build: {frozen['variants']} strictly validated variants. Historical primary execution used the 16 bases below, not all 166. Selection was hash-based before outcomes; R has one base per generator family. Raster uses eight of those bases.", ', '.join(frozen['selected']), '', 'Raster: '+', '.join(frozen['raster']), '', 'Per-D paired coverage and family comparisons (positive failure Δ is worse):','', '| Item | Condition | Pairs | E Δfail | R Δfail | P-E Δfail | P-R Δfail | Score Δ | 95% cluster CI | Raw score class |','|---|---|---:|---:|---:|---:|---:|---:|---|---|']
for r in results:
 fs=r['families'];dd=[str(fs[f]['delta_failures']) if f in fs else '; ' for f in ['E','R','P-E','P-R']]
 ci=r.get('score_ci95');cis=f'[{ci[0]:+.2f}, {ci[1]:+.2f}]' if ci else '; '
 lines.append(f"| {r['id']} | {r['cond']} | {r['n']}/{r['expected']} | {' | '.join(dd)} | {r.get('delta_score',float('nan')):+.2f} | {cis} | {r.get('raw_score_class','; ')} |")
lines += ['', 'The registered predictor prioritises the worst family failure-count change. Raw expected-score signs are shown separately and do not replace the registered prediction. A failure tie uses the ≥0.5 score threshold only when the paired base-cluster 95% interval excludes zero. Absolute local scores use score_E REF+WORST and are not leaderboard score estimates. All four families have equal pooled weight. Intervals resample independent base courses, not the four correlated variants.', '', '## Per-condition failure probability and expected score', '', '| Condition | Version | Family | n | Non-goal probability | Expected REF score | Outcomes |','|---|---|---|---:|---:|---:|---|']
for m in metrics:lines.append(f"| {m['cond']} | {m['version']} | {m['family']} | {m['n']} | {m['failure_probability']:.4f} | {m['expected_score']:.3f} | {m['outcomes']} |")
lines += ['', '## Paired changes and uncertainty', '', 'Complete per-variant strata, new failures/rescues, .01/.03/.05 score sensitivity, and Bonferroni-adjusted four-family 98.75% cluster intervals are in calibration.json. Intervals and observed gates do not guarantee unseen-course safety.']
for r in results:
 lines += ['',f"### {r['id']}: {r['a']}  to  {r['b']} ({r['cond']})",r.get('reason','Incomplete comparison; no registered prediction.'),f"Failure adoption gate: {r.get('gate','unverified')}. Outcome changes: `{json.dumps(r['changes'])}`."]
selected=[c for c in M if c['selected'] and c['k']==0];no_lane=[c['base'] for c in selected if not c['factors']]
reject=json.loads((P/'validation_rejections.json').read_text());contracted=sum(c.get('contraction',0)>0 for c in M if c['k']>=0);fallback=sum(c.get('contraction',0)==13 for c in M)
lines += ['', '## What P can and cannot establish', '',f"Of 16 fixed bases, {len(no_lane)} are lane-free ({', '.join(no_lane)}); their four deterministic-condition variants do not create independent traffic coverage. In the archived full population, {contracted} variants needed validity-only contraction and {fallback} fell back to seed-only base dynamics. Current generated courses are validated by build.py. See validation_rejections.json for rejected proposals.", 'The inherited E/R geometry distribution remains selected from prior development. Phase/speed perturbations broaden local encounter timing but cannot repair biased channel geometry, obstacle density, vessel interaction families, or unknown leaderboard mixture weights. One R course per family and eight E courses leave substantial finite-sample uncertainty. K variants share geometry and are clustered accordingly.', 'Synthetic REF anchors are unchanged static proxies; leaderboard scores depend on organiser references/other entrants. Functional run_episode uses 6000 ticks and bypasses Agent.act guards through the existing harness: hosted 120-second limits, act timing, and server load are not calibrated. A positive score delta with stable goals cannot establish leaderboard improvement.', 'D5/D9/D10 mechanisms are hypotheses until matched to failure traces; a locally absent regression is absence of evidence, not evidence that the leaderboard is wrong. No labels were used to select or alter courses after freeze. Historical calibration on seven already-known changes is not an independent future holdout, even if it passes.', '', '## Reproducibility', '', 'The historical protocol preceded the original evaluation. FROZEN.json + FROZEN.sha256 bind generated manifests and source hashes. build.py regenerates and strictly validates; run.py verifies hashes and executes episodes serially; report.py implements the registered metric. Raw records and logs are written below USVNAV_EVAL_OUT. ']
(P/'P_report.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({k:summary[k] for k in ['complete','hits','passed','verdict','raw_count']}))
