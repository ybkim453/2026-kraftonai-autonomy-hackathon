import time
from datetime import datetime, timezone
from multiprocessing import Pool, TimeoutError
from common16 import *

DEADLINE=datetime(2026,10,30,23,59,tzinfo=timezone.utc).timestamp()
BASE=[f for f in json.loads((ROOT/'_workspace/v10/fits10.json').read_text())['fits'] if f['cand']=='S3']

def job(b):
    t=time.time();info={}
    rows=[NAMES.index(n) for n in b['train']]
    p,c,n,s,_=F.fit(rows,VAR,x0=np.array([b['params'][k] for k in F.VARIANTS[VAR]]),latent_start=True,info=info)
    return {**{k:b[k] for k in ('scheme','outer_group','train','held_out')},'cand':'LAT','params':p,
            'cost':c,'nfev':n,'status':s,'seconds':time.time()-t,**info}

def main():
    prereg()
    assert json.loads((OUT/'synthetic_gate.json').read_text())['pass_']
    assert len(BASE)==81
    for b in BASE:
        assert not set(b['train'])&set(b['held_out'])
        if b['scheme']=='inner':
            assert all(F.LSET.groups[NAMES.index(n)]!=b['outer_group'] for n in b['train']+b['held_out'])
    dump('real_manifest.json',[{k:b[k] for k in ('scheme','outer_group','train','held_out')} for b in BASE])
    results=[]
    cutoff=datetime(2026,10,29,12,30,tzinfo=timezone.utc).timestamp()
    cursor=0
    while cursor<len(BASE) and time.time()<DEADLINE:
        workers=4 if time.time()<cutoff else 12
        batch=BASE[cursor:cursor+workers]
        print('batch workers=%d start=%d UTC=%s'%(workers,cursor,datetime.now(timezone.utc).isoformat()),flush=True)
        completed=0
        with Pool(workers) as pool:
            it=pool.imap_unordered(job,batch)
            while completed<len(batch) and time.time()<DEADLINE:
                try:r=it.next(timeout=min(30,max(.01,DEADLINE-time.time())))
                except TimeoutError:continue
                results.append(r);completed+=1
                with (OUT/'real.partial.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
                print('%d/81 %s %s status%d nfev%d %.1fs'%(len(results),r['scheme'],r['outer_group'],r['status'],r['nfev'],r['seconds']),flush=True)
            if completed<len(batch):pool.terminate()
        cursor+=len(batch)
    dump('real_fits.json',results)
    ok=len(results)==81 and all(r['status']>0 for r in results) and time.time()<DEADLINE
    if not ok:
        report('미완: 실제 fit 미완료/미수렴/시한',{'P0–P4':'PASS',**{'G%d'%i:'미실행' for i in range(1,10)}},'%d/81 fit 완료'%len(results))
    return 0 if ok else 1

if __name__=='__main__':sys.exit(main())
