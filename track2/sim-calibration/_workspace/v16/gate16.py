import ast
import shutil
import subprocess
import time
from common16 import *
from real16 import DEADLINE, BASE
sys.path.insert(0,str(ROOT/'_workspace/v10'))
import gate10 as OLD
F.use_sim(str(SIM));G.SIM=load(str(SIM),name='s3_gate16')


def scores(tr, rows=None):
    rows=list(range(12)) if rows is None else list(rows)
    z,_=G.C.chan_err(tr,G.C.ST[rows])
    zb=G.ZB[:,rows]
    groups=sorted(set(F.LSET.groups[i] for i in rows))
    def sk(e,b):
        return float(100*np.mean([np.clip(1-np.mean(e[[j for j,i in enumerate(rows) if F.LSET.groups[i]==g]])/np.mean(b[[j for j,i in enumerate(rows) if F.LSET.groups[i]==g]]),0,1) for g in groups]))
    e=(z.sum(2)+600*z[:,:,-100:].mean(2))/1200
    b=(zb.sum(2)+600*zb[:,:,-100:].mean(2))/1200
    group={g:float(100*np.clip(1-np.mean(e[:,[j for j,i in enumerate(rows) if F.LSET.groups[i]==g]])/np.mean(b[:,[j for j,i in enumerate(rows) if F.LSET.groups[i]==g]]),0,1)) for g in groups}
    return dict(S_proxy120=sk(e.mean(0),b.mean(0)),S_win40_60=sk(z[:,:,400:].mean((0,2)),zb[:,:,400:].mean((0,2))),
                S_position=sk(z[0].mean(1),zb[0].mean(1)),S_released=sk(z.mean((0,2)),zb.mean((0,2))),groups=group)

def rollout(fits,scheme,outer=None,rows=None):
    rows=list(range(12)) if rows is None else list(rows)
    ff=[f for f in fits if f['scheme']==scheme and (outer is None or f['outer_group']==outer)]
    ps=[]
    for i in rows:
        matches=[f for f in ff if NAMES[i] in f['held_out']]
        assert len(matches)==1
        assert NAMES[i] not in matches[0]['train']
        ps.append(matches[0]['params'])
    return np.array([F.data.replay_one(G.SIM.Sim(p),F.CMD[i]) for i,p in zip(rows,ps)])

def select(a,b):
    j=lambda s:(s['S_released']+s['S_win40_60'])/2
    return j(a)-j(b)>=.5 and all(a['groups'][g]-b['groups'][g]>=-2 for g in a['groups'])

def main():
    prereg()
    assert json.loads((OUT/'synthetic_gate.json').read_text())['pass_']
    fits=json.loads((OUT/'real_fits.json').read_text())
    assert len(fits)==81 and all(f['status']>0 for f in fits)
    items={};result={}
    def verdict(g,ok,detail):
        items[g]=bool(ok);result[g]=detail
        print(g,'PASS' if ok else 'FAIL',flush=True)
    p=next(f['params'] for f in fits if f['scheme']=='full')
    stage=OUT/'checks/lat';stage.mkdir(parents=True,exist_ok=True)
    for name in ('sim.py','manifest.json'):shutil.copyfile(ROOT/'submission_v10_s3'/name,stage/name)
    (stage/'params.json').write_text(json.dumps(dict(params=p),indent=2))
    sub=load(str(stage),name='lat_stage16')
    a=G.rollout(p)
    b=np.array([F.data.replay_one(sub.make_sim(None,0),c) for c in F.CMD])
    vec=F.rollout_pose(p,F.actuators(p,F.CMD),np.array([(i,0) for i in range(12)]),np.zeros((12,1,6)),np.zeros((12,2)))
    diff=max(float(np.max(abs(a-b))),float(np.max(abs(a-vec))))
    tr={c:{s:rollout(ff,s) for s in ('logo','loro','seed')} for c,ff in [('S3',BASE),('LAT',fits)]}
    ss={c:{s:scores(t) for s,t in v.items()} for c,v in tr.items()}
    old=json.loads((ROOT/'_workspace/v10/gate10.json').read_text())
    basemax=max(abs(ss['S3'][s][k]-old[g]['S3'][k]) for s,g in [('logo','G3'),('loro','G2'),('seed','G4')] for k in ('S_proxy120','S_win40_60','S_position','S_released'))
    v=json.loads((OUT/'verification.json').read_text())
    verdict('G1',v['pass_'] and diff<=1e-9 and basemax<=.01 and (stage/'sim.py').read_bytes()==SIM.read_bytes(),dict(diff=diff,baseline_score_diff=basemax,verification=v))
    for g,s,thresholds in [('G2','logo',dict(S_proxy120=2.5,S_win40_60=2.5,S_position=1,S_released=2.5)),
                            ('G3','loro',dict(S_proxy120=2,S_win40_60=2,S_position=1)),
                            ('G4','seed',dict(S_proxy120=1.5,S_win40_60=1.5))]:
        delta={k:ss['LAT'][s][k]-ss['S3'][s][k] for k in thresholds}
        verdict(g,all(delta[k]>=v for k,v in thresholds.items()),dict(delta=delta,S3=ss['S3'][s],LAT=ss['LAT'][s]))
    result['seed_directions']={suffix:dict(held_out_suffix=suffix,
        train_suffix='1001' if suffix=='1000' else '1000',
        scores={c:scores(tr[c]['seed'][rows],rows) for c in tr})
        for suffix in ('1000','1001') for rows in [[i for i,n in enumerate(NAMES) if n.endswith(suffix)]]}
    group_delta={g:ss['LAT']['logo']['groups'][g]-v for g,v in ss['S3']['logo']['groups'].items()}
    e={c:F.metric.error(tr[c]['loro'],F.ST) for c in tr}
    ratio=e['LAT']/e['S3']-1
    verdict('G5',min(group_delta.values())>=-2 and np.sum(ratio>.10)<=1 and max(ratio)<=.20,dict(group_delta=group_delta,ratio=ratio.tolist()))
    picks={};inner={}
    nested=np.empty_like(a)
    for group in sorted(set(F.LSET.groups)):
        rows=[i for i in range(12) if F.LSET.groups[i]!=group]
        si={c:scores(rollout(ff,'inner',group,rows),rows) for c,ff in [('S3',BASE),('LAT',fits)]}
        inner[group]=si;picks[group]='LAT' if select(si['LAT'],si['S3']) else 'S3'
        hold=F.LSET.rows(group);nested[hold]=tr[picks[group]]['logo'][hold]
    ns=scores(nested);full_pick=select(ss['LAT']['loro'],ss['S3']['loro'])
    verdict('G6',ns['S_proxy120']>=ss['S3']['logo']['S_proxy120']+2 and full_pick,
            dict(picks=picks,inner=inner,nested=ns,full_choice='LAT' if full_pick else 'S3'))
    tb=G.rollout(P);masks=G.on_track(tb)
    biases={c:G.biases(t,*masks) for c,t in [('S3',tb),('LAT',a)]}
    verdict('G7',all(abs(biases['LAT'][k])<=abs(biases['S3'][k])+.005 for k in biases['S3']),biases)
    nonfinite=0;mx=np.zeros(3);reverse=0.;sim=sub.make_sim(None,0)
    for kind,cmd in OLD.scenarios():
        sim.reset(np.zeros(6))
        for u in cmd:
            sim.step(u,.05)
            if not np.all(np.isfinite(sim.s)):nonfinite+=1;continue
            v=np.abs(sim.s[3:]);mx=np.maximum(mx,v)
            if kind=='reverse':reverse=max(reverse,float(v[0]))
    verdict('G8',nonfinite==0 and np.all(mx<=[3,1.2,1.4]) and reverse<=1.9,dict(nonfinite=nonfinite,maxima=mx.tolist(),reverse=reverse))
    reset_diff=0.
    for cmd in F.CMD[:2]:
        sim.reset(np.zeros(6));reused=F.data.replay_one(sim,cmd)
        fresh=F.data.replay_one(sub.make_sim(None,0),cmd)
        reset_diff=max(reset_diff,float(np.max(abs(reused-fresh))))
    commands={}
    for name in ('validate-submission','speed-check'):
        r=subprocess.run([sys.executable,'-m','usvsim',name,str(stage)],capture_output=True,text=True,timeout=max(.1,DEADLINE-time.time()))
        commands[name]=dict(exit=r.returncode,output=r.stdout+r.stderr)
    imports=[]
    for n in ast.walk(ast.parse((stage/'sim.py').read_text())):
        if isinstance(n,ast.Import):imports.extend(a.name.split('.')[0] for a in n.names)
        if isinstance(n,ast.ImportFrom):imports.append(n.module.split('.')[0])
    verdict('G9',commands['validate-submission']['exit']==0 and 'accepted' in commands['validate-submission']['output'] and commands['speed-check']['exit']==0 and reset_diff<=1e-9 and set(imports)<=set(sys.stdlib_module_names)|{'numpy'},dict(commands=commands,reset_diff=reset_diff,imports=imports))
    integrity();prereg()
    result.update(items=items,deadline_ok=time.time()<=DEADLINE)
    passed=all(items.values()) and result['deadline_ok']
    result['pass_']=passed;dump('gate16.json',result)
    if passed:
        dest=ROOT/'submission_v16_lat'
        assert not dest.exists()
        shutil.copytree(stage,dest)
    report('PASS: submission_v16_lat 생성' if passed else 'FAIL: 승격 없음',{'P0–P4':'PASS',**{k:'PASS' if v else 'FAIL' for k,v in items.items()}},'실제 81 fit; 상세 gate16.json. 보호파일 무결성 PASS.\nfinal deadline '+str(result['deadline_ok']))
    return 0 if passed else 1

if __name__=='__main__':sys.exit(main())
