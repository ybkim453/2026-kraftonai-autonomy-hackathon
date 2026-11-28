import hashlib,json,os,sys,time,shutil,subprocess,inspect
from pathlib import Path
from multiprocessing import Pool
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'_workspace/v16'))
import gate16 as G
from _workspace.v16 import latent16 as L
sys.path.insert(0,str(ROOT/'_workspace/v13'))
import fit13 as F
import folds13 as D
import numpy as np
from scipy.optimize import least_squares
SHA='b5f40143ab5d036ff40873a234a1b15a5eb9f456f80cff2d6e9ec29e9ac0d166'
VAR='free_krev_v13_sc'
CANDS={'L_SC_H':VAR}
PACKAGES={'L_SC_H':OUT}
from problem25 import problem
from datetime import datetime, timezone
DEADLINE=datetime(2026,10,29,14,38,tzinfo=timezone.utc).timestamp()
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(n,x): (OUT/n).write_text(json.dumps(x,indent=2,allow_nan=False))
def job(j):
    t=time.time(); var=j['variant']; L.VAR=var
    F.use_sim(str(PACKAGES[j['cand']]/'sim.py'))
    rows=[D.NAMES.index(n) for n in j['train']]
    x0=F.x0_of(var)
    fun,start,sp=problem(rows,x0,F)
    n=len(x0)
    lower=np.r_[F.lb_of(var),np.full(len(start)-n,-np.inf)]
    upper=np.r_[[{**F.V11_UB,**F.V13_UB}.get(k,np.inf) for k in F.VARIANTS[var]],np.full(len(start)-n,np.inf)]
    res=least_squares(fun,start,bounds=(lower,upper),method='trf',jac_sparsity=sp,x_scale='jac',max_nfev=400,ftol=1e-8,xtol=1e-8,gtol=1e-8)
    return dict(j,params=F.expand(res.x[:n],F.VARIANTS[var]),cost=float(2*res.cost),nfev=int(res.nfev),status=int(res.status),njev=int(res.njev),optimality=float(res.optimality),latent_rms_sigma=float(np.sqrt(np.mean(res.x[n:]**2))),data_sse=float(np.sum(res.fun[:-(len(start)-n)]**2)),prior_sse=float(np.sum(res.x[n:]**2)),seconds=time.time()-t)
def compatibility():
    assert (OUT/'sim.py').read_bytes()==(ROOT/'submission_diag_latsc/sim.py').read_bytes()
    F.use_sim(str(OUT/'sim.py'));cand=G.load(str(OUT/'sim.py'),name='compat25')
    p=F.expand(F.x0_of(VAR),F.VARIANTS[VAR]);p['sat_T']=.2
    vec=F.rollout_pose(p,F.actuators(p,F.CMD),np.array([(i,0) for i in range(12)]),np.zeros((12,1,6)),np.zeros((12,2)))
    scalar=np.array([F.data.replay_one(cand.Sim(p),cmd) for cmd in F.CMD])
    diff=float(np.max(abs(vec-scalar)));assert diff<1e-9
    rows=[0,1];x0=F.x0_of(VAR);L.VAR=VAR
    fun,start,sp=problem(rows,x0,F);old,oldstart,_=L.problem(rows,x0,F)
    n=len(x0);nw=(len(start)-n)//4;m=nw*80
    eq=float(np.max(abs(fun(start)[:m].reshape(nw,20,4)[:,:,1:].ravel()-old(oldstart)[:nw*60])))
    assert eq==0
    residual=fun(start);off=0.
    for col in [0,n,n+1,n+2,n+3,len(start)-1]:
        x=start.copy();x[col]+=1e-5
        change=np.abs(fun(x)-residual)
        off=max(off,float(change[np.asarray(sp[:,col].toarray()).ravel()==0].max(initial=0)))
    assert off<1e-10
    x=start.copy();x[n]=2*np.pi/.00872665
    wrap=float(np.max(abs(fun(x)[:m]-residual[:m])));assert wrap<1e-9
    x=start.copy();x[n]=1
    h=fun(x)[:m].reshape(nw,20,4)-residual[:m].reshape(nw,20,4)
    assert np.max(abs(h[0,:,0]-1))<1e-9 and np.max(abs(h[0,:,1:]))==0
    dump('compatibility.json',dict(vector_scalar=diff,velocity_adapter=eq,sparsity_outside=off,heading_wrap=wrap,heading_sigma=.00872665,sim_sha256=sha(OUT/'sim.py')))

def main():
    assert sha(OUT/'GATE_V25_PREREG.md')==SHA
    assert os.getpriority(os.PRIO_PROCESS,0)==10 and os.environ['TMUX']
    assert all(os.environ[k]=='1' for k in ('PYTHONDONTWRITEBYTECODE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    protected=[ROOT/'fit.py']
    for folder in list(ROOT.glob('submission*'))+[ROOT/'_workspace'/('v%d'%i) for i in range(5,25)]:
        if folder.is_dir(): protected.extend(p for p in folder.rglob('*') if p.is_file())
    before={str(p.relative_to(ROOT)):sha(p) for p in protected}
    dump('protected_before.json',before); dump('prereg_before.json',dict(sha256=SHA))
    compatibility()
    stored=json.loads((ROOT/'_workspace/v22/baseline_logo.json').read_text())
    baseline=stored['L_SC'];latbase=stored['LAT']
    dump('baseline_logo.json',stored)
    dump('baseline_verification.json',dict(source='_workspace/v22/baseline_logo.json',sha256=sha(ROOT/'_workspace/v22/baseline_logo.json')))
    js=[dict(j,cand=name,variant=var) for name,var in CANDS.items() for j in D.jobs() if j['cand']=='RTSC' and j['scheme'] in ('logo','full')]
    assert len(js)==7
    for name in CANDS:
        subset=[j for j in js if j['cand']==name]
        assert len(subset)==7 and sorted(sum((j['held_out'] for j in subset),[]))==sorted(D.NAMES)
        assert all(not set(j['train'])&set(j['held_out']) for j in subset)
    dump('fit_manifest.json',[dict(j,x0=F.x0_of(j['variant']).tolist(),prior_weight=1,H=40,stride=10,max_nfev=400,objective='heading+velocity',sigma_psi=.00872665,latent_channels=['psi','u','v','r']) for j in js])
    print('BASELINE',baseline,flush=True)
    results=[]
    with Pool(7) as pool:
        for r in pool.imap_unordered(job,js):
            results.append(r)
            with (OUT/'real.partial.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
            print(len(results),'/7',r['cand'],r['scheme'],r['outer_group'],'status',r['status'],'nfev',r['nfev'],'seconds',r['seconds'],flush=True)
    dump('real_fits.json',results)
    candidates={}
    for name in CANDS:
        cand=G.load(str(PACKAGES[name]/'sim.py'),name='candidate_v22_'+name)
        G.G.SIM=cand
        fits=[r for r in results if r['cand']==name]
        scores=G.scores(G.rollout(fits,'logo'))
        delta={k:scores[k]-baseline[k] for k in ('S_proxy120','S_win40_60')}
        gd={g:scores['groups'][g]-v for g,v in latbase['groups'].items()}
        dl={k:scores[k]-latbase[k] for k in ('S_proxy120','S_win40_60')}
        gsc={g:scores['groups'][g]-v for g,v in baseline['groups'].items()}
        eligible=delta['S_proxy120']>=1.0 and min(gd.values())>=-3
        c=dict(scores=scores,delta=delta,delta_LAT=dl,group_delta_L_SC=gsc,group_delta=gd,logo_pass=eligible,fit_statuses=[r['status'] for r in fits],pass_=False)
        candidates[name]=c
        print(name,c,flush=True)
        dump('logo_gate.json',c)
        if eligible and time.time()<DEADLINE:
            stage=ROOT/'submission_v25_sch'; stage.mkdir()
            shutil.copyfile(PACKAGES[name]/'sim.py',stage/'sim.py')
            shutil.copyfile(PACKAGES[name]/'manifest.json',stage/'manifest.json')
            (stage/'params.json').write_text(json.dumps(dict(params=next(r['params'] for r in fits if r['scheme']=='full')),indent=2))
            commands={}
            for command in ('validate-submission','speed-check'):
                r=subprocess.run([sys.executable,'-m','usvsim',command,str(stage)],capture_output=True,text=True)
                commands[command]=dict(exit=r.returncode,output=r.stdout+r.stderr)
                (OUT/(command+'_'+name+'.log')).write_text(r.stdout+r.stderr)
            scenarios=G.OLD.scenarios();assert len(scenarios)==100 and all(len(cmd)==2400 for _,cmd in scenarios)
            sim=G.load(str(stage),name='v22_'+name).make_sim(None,0); nonfinite=0
            for _,cmd in scenarios:
                sim.reset(np.zeros(6))
                for u in cmd:
                    sim.step(u,.05);nonfinite+=int(not np.isfinite(sim.s).all())
            c.update(commands=commands,stability=dict(scenarios=100,seconds_each=120,nonfinite_steps=nonfinite))
            c['pass_']=nonfinite==0 and commands['validate-submission']['exit']==0 and 'accepted' in commands['validate-submission']['output'] and commands['speed-check']['exit']==0
    complete_in_time=time.time()<DEADLINE
    passed=[name for name,c in candidates.items() if c['pass_'] and complete_in_time]
    selected=passed[0] if passed else None
    after=sha(OUT/'GATE_V25_PREREG.md')
    changed=[p for p,h in before.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    dump('integrity.json',dict(prereg_before=SHA,prereg_after=after,protected_files=len(before),changed=changed))
    assert after==SHA and not changed
    code=0 if selected else 1
    dump('gate25.json',dict(baseline=baseline,LAT=latbase,candidates=candidates,selected=selected,passed=passed,pass_=bool(selected),complete_in_time=complete_in_time,exit=code))
    c=candidates['L_SC_H']
    status=('PASS' if selected else 'FAIL') if complete_in_time else 'INCOMPLETE'
    lines=['# v25 실행 보고', '', '최종 판정: '+status, '',
           'PREREG SHA256 전/후 동일: `'+SHA+'`', '',
           'LOGO 6 + full 1 = 7 fit 완료. v22 실행 코드 + v23 SC/기준선 재사용, v16 LAT에 heading만 추가.',
           'prior 1, sigma_psi=0.00872665, H40, stride10, max_nfev400, tolerance 1e-8. current nuisance 및 position 잔차 없음.',
           '기계적 기준: S_proxy120 ≥ L_SC+1.0, LAT 대비 모든 그룹 Δ ≥−3, 120 s ×100 비유한 0, kit validate/speed.',
           '', 'L_SC S_proxy120: %.9f'%baseline['S_proxy120'],
           'L_SC_H S_proxy120: %.9f; Δ=%+.9f'%(c['scores']['S_proxy120'],c['delta']['S_proxy120']),
           'LAT 대비 그룹 Δ: '+json.dumps(c['group_delta'],ensure_ascii=False),
           'LOGO 판정: '+str(c['logo_pass']),
           'fit status: '+str(c['fit_statuses']),
           '제출물: '+('submission_v25_sch (검증 완료)' if selected else ('submission_v25_sch (승격 불가)' if (ROOT/'submission_v25_sch').exists() else '없음; LOGO 미통과로 후속 검증 생략')),
           '무결성: 보호 파일 변경 없음. kit audit 별도 kit_after.json.',
           'tmux t21v25, nice10, worker7, BLAS1, 지정 venv, PYTHONDONTWRITEBYTECODE=1. timeout/submit.sh 실행 없음.',
           '완료 UTC: '+datetime.now(timezone.utc).isoformat()]
    if 'commands' in c: lines += ['검증: '+json.dumps(dict(commands=c['commands'],stability=c['stability']),ensure_ascii=False)]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('FINAL',code,flush=True)
    return code
if __name__=='__main__':
    code=main();(OUT/'final.exit').write_text(str(code)+'\n');sys.exit(code)
