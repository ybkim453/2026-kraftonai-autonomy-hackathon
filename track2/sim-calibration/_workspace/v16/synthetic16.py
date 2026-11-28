import time
from datetime import datetime, timezone
from multiprocessing import Pool, TimeoutError
from common16 import *

DEADLINE = datetime(2026,10,29,12,45,tzinfo=timezone.utc).timestamp()
BASE = json.loads((ROOT/'_workspace/v14/fits.json').read_text())
DATA = {}

def job(b):
    F.ST=DATA[b['seed']]['states']
    x0=np.array([b['params'][k] for k in F.VARIANTS[VAR]])
    info={};t=time.time()
    p,c,n,s,_=F.fit(b['train'],VAR,x0=x0,latent_start=True,info=info)
    return dict(seed=b['seed'],scheme=b['scheme'],train=b['train'],held=b['held'],params=p,cost=c,nfev=n,status=s,seconds=time.time()-t,**info)

def evaluate(fits):
    detail=[]
    recovery={c:[] for c in ('S3','LAT')}
    keys=['mass','tau_T','dz_B','Y_uv']
    for seed in range(5):
        row={'seed':seed}
        for c,ff in [('S3',BASE),('LAT',fits)]:
            fs=[f for f in ff if f['seed']==seed and f['scheme']=='logo' and f.get('start','default')=='default']
            assert len(fs)==6 and sorted(sum([f['held'] for f in fs],[]))==list(range(12))
            ps=[next(f['params'] for f in fs if i in f['held']) for i in range(12)]
            tr=G.rollout(ps);truth=DATA[seed]['truth_zero_current']
            d=tr[...,2]-truth[...,2]
            heading=float(np.mean(np.abs(np.arctan2(np.sin(d),np.cos(d)))))
            vel=float(np.sqrt(np.mean(((tr[...,3:]-truth[...,3:])/SIGMA)**2)))
            p=next(f['params'] for f in ff if f['seed']==seed and f['scheme']=='full' and f.get('start','default')=='default')
            rel=[abs((p[k]-P[k])/P[k]) for k in keys]
            recovery[c].append(rel)
            row[c]=dict(heading_mae=heading,velocity_nrmse=vel,relative_parameter_error=dict(zip(keys,rel)))
        row['heading_improvement']=1-row['LAT']['heading_mae']/row['S3']['heading_mae']
        row['velocity_improvement']=1-row['LAT']['velocity_nrmse']/row['S3']['velocity_nrmse']
        detail.append(row)
        print('METRIC',json.dumps(row),flush=True)
    med={c:float(np.median(v)) for c,v in recovery.items()}
    checks=dict(P0=len(fits)==35 and all(f['status']>0 for f in fits),
        P1=sum(r['heading_improvement']>0 for r in detail)>=4,
        P2=float(np.median([r['velocity_improvement'] for r in detail]))>=.10,
        P3=all(r['heading_improvement']>=-.10 for r in detail),
        P4=1-med['LAT']/med['S3']>=.10)
    result=dict(checks=checks,pass_=all(checks.values()),seeds=detail,parameter_median=med,
        parameter_improvement=1-med['LAT']/med['S3'],
        per_parameter_median={c:dict(zip(keys,np.median(v,axis=0).tolist())) for c,v in recovery.items()})
    dump('synthetic_gate.json',result)
    return result

def main():
    prereg()
    for seed in range(5):
        with np.load(ROOT/('_workspace/v14/fake_logs_seed%d.npz'%seed)) as z:
            DATA[seed]={k:z[k] for k in z.files}
        assert np.array_equal(DATA[seed]['commands'],F.CMD)
        assert list(DATA[seed]['names'])==NAMES
    jobs=[b for b in BASE if b['seed'] in range(5) and b['scheme'] in ('full','logo') and b['start']=='default']
    assert len(jobs)==35
    for b in jobs:
        assert not set(b['train'])&set(b['held'])
        assert sorted(b['train']+b['held'])==list(range(12))
    dump('synthetic_manifest.json',[{k:b[k] for k in ('seed','scheme','train','held','start')} for b in jobs])
    results=[]
    with Pool(4) as pool:
        it=pool.imap_unordered(job,jobs)
        while len(results)<35:
            remaining=DEADLINE-time.time()
            if remaining<=0:
                break
            try:
                r=it.next(timeout=min(30,remaining))
            except TimeoutError:
                continue
            results.append(r)
            with (OUT/'synthetic.partial.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
            print('%d/35 seed%d %s status%d nfev%d %.1fs'%(len(results),r['seed'],r['scheme'],r['status'],r['nfev'],r['seconds']),flush=True)
        if len(results)<35:
            pool.terminate()
            report('미완: 합성 시한 초과',{'P0':'FAIL: %d/35 완료'%len(results),**{'G%d'%i:'미실행' for i in range(1,10)}})
            return 1
    dump('synthetic_fits.json',results)
    result=evaluate(results)
    if time.time()>DEADLINE:
        result['checks']['P0']=False;result['pass_']=False;result['deadline_exceeded']=True
        dump('synthetic_gate.json',result)
    integrity()
    items={k:'PASS' if v else 'FAIL' for k,v in result['checks'].items()}
    items.update({'G%d'%i:'미실행: 선행 검정 종료 후 조건부' for i in range(1,10)})
    report('합성 PASS; 실제 gate 대기' if result['pass_'] else 'FAIL: 합성 선행 중단',items,
        '35/35 합성 fit 완료. 세부 수치: synthetic_gate.json. 보호파일 무결성 PASS.\n'
        'baseline은 v14 동일 seed/train 저장 fit 재사용; latent는 35개 신규 joint fit. 실제 OOF·승격은 선행 PASS일 때만 진행.')
    return 0 if result['pass_'] else 1

if __name__=='__main__':sys.exit(main())
