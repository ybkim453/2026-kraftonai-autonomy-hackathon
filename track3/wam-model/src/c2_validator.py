"""Protocol harness and fail-closed calibration audit of existing image world models.

The physical backend is not shipped. `run_environment` specifies its public interface.
The runnable latent audit is explicitly no-push: it cannot apply N.s impulses or set
physical link lengths. Those missing capabilities force calibration failure.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

import data as D
import states as S
from wam import contract as CT
from wam import runner as RN

OUT = Path(D.WORK)/'c2'
STEPS = 512
POLICIES = ('submission_v1','submission_v2_bc','submission_v5','zero')
MEMBERS = ('submission_v1','submission_v5')


def score_runs(ok):
    ok=np.asarray(ok,bool)
    out=np.zeros_like(ok)
    for i,row in enumerate(ok.reshape(-1,ok.shape[-1])):
        edges=np.flatnonzero(np.diff(np.r_[False,row,False]))
        for lo,hi in zip(edges[::2],edges[1::2]):
            if hi-lo>=5:
                out.reshape(-1,ok.shape[-1])[i,lo:hi]=True
    return 100*out.mean(-1)


@dataclass(frozen=True)
class Push:
    step: int
    duration: int
    target: str
    fraction: float
    impulse: float


def push_schedule(seed):
    rng=np.random.default_rng(seed)
    while True:
        times=[int(rng.integers(100,141))]
        while True:
            t=times[-1]+int(rng.integers(40,101))
            if t>=STEPS:
                break
            times.append(t)
        if 4<=len(times)<=8:
            break
    bounds={'cart':(.08,.32),'link1':(.004,.013),'link2':(.0015,.0075)}
    out=[]
    for t in times:
        target=str(rng.choice(list(bounds)))
        lo,hi=bounds[target]
        out.append(Push(t,int(rng.integers(1,4)),target,float(rng.uniform(.5,1)),
                        float(rng.uniform(lo,hi)*rng.choice([-1,1]))))
    return out


def environment_specs(n=32,seed=20261029):
    """Public distributions only; not the organizer's private seeds or sampler."""
    rng=np.random.default_rng(seed)
    specs=[]
    for k in S.KINDS:
        for j in range(n):
            specs.append(dict(kind=k,seed=int(rng.integers(2**31)),lengths_m=rng.uniform(.2,.3,2).tolist(),
                              member=j%2,noise_gray=float((0,1,2)[j%3]),pushes=[asdict(p) for p in push_schedule(j+seed)]))
    return specs


def run_environment(sub,env,spec):
    """Backend: reset(spec), render()->uint8 B,H,W,C, angles()->B,2,
    diagnostic_action(k)->B, step(action,forces). `forces` are target/fraction/force_N.
    The backend must implement physical reset distributions, rail impacts and pushes.
    """
    env.reset(spec)
    frames=[env.render()]
    diag=[]
    for k in range(31):
        a=np.asarray(env.diagnostic_action(k),np.float32)
        env.step(a,[])
        diag.append(a);frames.append(env.render())
    ctx=sub.encode_context(np.stack(frames,1),np.stack(diag,1))
    B=len(ctx)
    schedule=[Push(**x) for x in spec['pushes']]
    active=np.zeros((len(schedule),B),bool)
    history=[]; actions=[]
    rng=np.random.default_rng(spec['seed'])
    for t in range(STEPS):
        a=np.clip(sub.act(ctx),-1,1)
        forces=[]
        eligible=np.all(history[-5:],axis=0) if len(history)>=5 else np.zeros(B,bool)
        for j,p in enumerate(schedule):
            if t==p.step:
                active[j]=eligible
            if p.step<=t<p.step+p.duration:
                forces.append(dict(target=p.target,fraction=p.fraction,
                                   force_N=active[j]*p.impulse/(p.duration*.04)))
        env.step(a,forces)
        history.append((abs(S.wrap(env.angles()))<.45).all(-1))
        frame=env.render()
        if spec['noise_gray']:
            frame=np.clip(np.rint(frame.astype(float)+rng.normal(0,spec['noise_gray'],frame.shape)),0,255).astype(np.uint8)
        ctx=sub.observe(ctx,frame,a)
        actions.append(a)
    return dict(scores=score_runs(np.stack(history,1)),actions=np.stack(actions,1),applied=active)


def bounds_from_frames(frames,d,e):
    original=S.frame_pass1
    @lru_cache(maxsize=600)
    def cached(buf):
        return original(np.frombuffer(buf,np.uint8).reshape(128,128,3))
    S.frame_pass1=lambda f:cached(f.tobytes())
    labelled=S.label_episode(frames,np.asarray(d.backgrounds[e]),int(d.states_ep['rail_row'][e]))['states'][32:]
    S.frame_pass1=original
    known=(labelled[:,3]==0)&np.isfinite(labelled[:,:3]).all(1)
    up=(abs(S.wrap(labelled[:,1:3]))<.45).all(1)
    return dict(lower=float(score_runs((known&up)[None])[0]),
                upper=float(score_runs((~known|up)[None])[0]),
                unknown_fraction=float(np.mean(~known)),
                first100_lower=float(np.sum(score_indicator(known&up)[:100])*100/512))


def score_indicator(ok):
    out=np.zeros(len(ok),bool)
    edges=np.flatnonzero(np.diff(np.r_[False,ok,False]))
    for lo,hi in zip(edges[::2],edges[1::2]):
        if hi-lo>=5:
            out[lo:hi]=True
    return out


def label_init():
    global _label_data
    _label_data=D.Data()


def label_job(job):
    frames,e=job
    return bounds_from_frames(frames,_label_data,e)


def summarize(rows):
    out={}
    for policy in POLICIES:
        groups={}
        for member in MEMBERS:
            for noise in (0,1):
                group=[r for r in rows if r['policy']==policy and r['member']==member and r['noise']==noise]
                if not group:
                    continue
                kinds={k:{z:float(np.mean([r[z] for r in group if r['kind']==k]))
                          for z in ('lower','upper','unknown_fraction','first100_lower')} for k in S.KINDS}
                groups[f'{member}/noise{noise}']=dict(kinds=kinds,
                    mean_lower=float(np.mean([x['lower'] for x in kinds.values()])),
                    mean_upper=float(np.mean([x['upper'] for x in kinds.values()])))
        out[policy]=dict(environments=groups,
            mean_lower=float(np.mean([x['mean_lower'] for x in groups.values()])) if groups else None,
            worst_environment_lower=min(x['mean_lower'] for x in groups.values()) if groups else None)
    return out


def run_latent(n=6,resume=False):
    OUT.mkdir(exist_ok=True)
    d=D.Data();rng=np.random.default_rng(20261029)
    held=set(d.heldout()[0].tolist())
    es=[]
    for kind in S.KINDS:
        pool=np.flatnonzero(d.labelled&(d.states_ep['kind']==kind)&(d.states_ep['leg_flag']==0))
        pool=rng.permutation(pool).tolist()
        pool.sort(key=lambda e:e not in held)
        es+=pool[:n]
    spec=dict(seed=20261029,episodes=[dict(id=int(d.ids[e]),e=int(e),kind=str(d.states_ep['kind'][e]),
        heldout=e in held,L1_over_D=float(d.states_ep['L1_px'][e]/d.states_ep['D_px'][e]),
        L2_over_D=float(d.states_ep['L2_px'][e]/d.states_ep['D_px'][e])) for e in es],
        members=MEMBERS,noise_gray=[0,1],policies=POLICIES,steps=STEPS,
        capabilities=dict(physical_length_reset=False,physical_pushes=False,ground_truth_state=False),
        limitations=['No-push falsification only; physical impulse response unavailable.',
                     'Lengths vary empirically through public diagnostic videos; metre lengths cannot be set.',
                     'Image-derived angle bounds are diagnostic, not hidden-state scores.',
                     'Both world models trained on all public episodes originally; no independent generalization claim.'])
    if resume:
        assert json.loads((OUT/'validator_design.json').read_text())==json.loads(json.dumps(spec))
    else:
        (OUT/'validator_design.json').write_text(json.dumps(spec,indent=2))
        (OUT/'physical_environment_specs.json').write_text(json.dumps(environment_specs(),indent=2))
    subs={s:RN.Submission(str(Path(D.ROOT)/s),provider='cuda',threads=2) for s in POLICIES if s!='zero'}
    init=subs['submission_v1']
    rows=json.loads((OUT/'validator_rows.json').read_text()) if resume else []
    label_pool=ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=label_init)
    for member in MEMBERS:
        sim=subs[member]
        batch_size=3 if member=='submission_v1' else 6
        for noise in (0,1):
            for start in range(0,len(es),batch_size):
                batch=es[start:start+batch_size]
                existing=[r for r in rows if r['member']==member and r['noise']==noise and r['id'] in d.ids[batch]]
                if len(existing)==4*len(batch):
                    continue
                assert not existing
                print(f'{time.strftime("%H:%M:%S")} rollout {member} noise={noise} batch={start}',flush=True)
                diag=np.stack([d.ep_frames(e,0,32) for e in batch])
                aa=np.stack([d.ep_actions(e)[:31] for e in batch])
                ctx0=init.encode_context(diag,aa)
                B=len(batch)
                ctx=np.concatenate([ctx0]*4)
                simctx=ctx.copy()
                futures=[]
                acts=[]
                noise_rng=[np.random.default_rng(20261029+start+j) for j in range(0,B,3)]
                for t in range(STEPS):
                    a=np.concatenate([subs[p].act(ctx[j*B:(j+1)*B]) if p!='zero' else np.zeros(B,np.float32)
                                      for j,p in enumerate(POLICIES)])
                    a=np.clip(a,-1,1)
                    z=sim.run('predict_step',z=np.zeros((4*B,1,48,16,16),np.float32),
                        level=np.zeros(4*B,np.float32),step=np.ones(4*B,np.float32),actions=a[:,None],ctx=simctx)['z_next']
                    rgb=sim.run('visual_decode',z_final=z)['frames'][:,0].transpose(0,2,3,1)
                    frame=CT.quantize(rgb)
                    simctx=sim.run('update',ctx=simctx,z_final=z,actions=a[:,None])['ctx_next']
                    futures.append(frame);acts.append(a)
                    if noise:
                        # Paired sensor noise across policies, independent of their chosen actions.
                        eps=np.concatenate([rng.normal(0,noise,(min(3,B-3*j),128,128,3))
                                            for j,rng in enumerate(noise_rng)],axis=0)
                        eps=np.tile(eps,(4,1,1,1))
                        frame=np.clip(np.rint(frame.astype(float)+eps),0,255).astype(np.uint8)
                    ctx=init.observe(ctx,frame,a)
                futures=np.stack(futures,1)
                acts=np.stack(acts,1)
                print(f'{time.strftime("%H:%M:%S")} inference complete, labeling batch={start}',flush=True)
                jobs=[(np.concatenate([diag[b],futures[j*B+b]]),e)
                      for j,p in enumerate(POLICIES) for b,e in enumerate(batch)]
                label_results=iter(label_pool.map(label_job,jobs))
                for j,p in enumerate(POLICIES):
                    for b,e in enumerate(batch):
                        r=next(label_results)
                        r.update(policy=p,member=member,noise=noise,id=int(d.ids[e]),kind=str(d.states_ep['kind'][e]),
                                 action_rms=float(np.sqrt(np.mean(acts[j*B+b]**2))))
                        rows.append(r)
                        print(f'{time.strftime("%H:%M:%S")} labeled {p} id={int(d.ids[e])}',flush=True)
                (OUT/'validator_rows.json').write_text(json.dumps(rows,indent=2))
                print(f'{time.strftime("%H:%M:%S")} {member} noise={noise} episodes {start+B}/{len(es)} rows={len(rows)}',flush=True)
    label_pool.shutdown()
    summary=summarize(rows)
    gates=[]
    for p,lo,hi in [('submission_v1',1.88,3.08),('submission_v2_bc',1.23,2.43),('zero',1.88,2.43)]:
        for env,g in summary[p]['environments'].items():
            up=g['kinds']['upright']
            gates.append(dict(policy=p,environment=env,test='upright',target=[lo,hi],
                observed_interval=[up['lower'],up['upper']],pass_gate=up['lower']>=lo and up['upper']<=hi))
            for k in ('mid','hanging'):
                v=g['kinds'][k]
                gates.append(dict(policy=p,environment=env,test=k,target=[0,.3],
                    observed_interval=[v['lower'],v['upper']],pass_gate=v['upper']<=.3))
            gates.append(dict(policy=p,environment=env,test='no_push_balanced',target=[0,.3],
                observed_interval=[g['mean_lower'],g['mean_upper']],pass_gate=g['mean_upper']<=.3))
    numeric_gate=all(g['pass_gate'] for g in gates)
    capability_gate=all(spec['capabilities'].values())
    result=dict(summary=summary,gates=gates,numeric_gate=numeric_gate,capability_gate=capability_gate,
                calibration_pass=numeric_gate and capability_gate,blocked_by=spec['limitations'],rows=rows)
    (OUT/'calibration.json').write_text(json.dumps(result,indent=2))
    print('CALIBRATION FAIL: unsupported physical randomization/push/state and numeric checks reported.',flush=True)


def checks():
    assert score_runs([[1]*4+[0]*508])[0]==0
    assert score_runs([[1]*5+[0]*507])[0]==100*5/512
    assert score_runs([[1]*512])[0]==100
    assert score_runs([[0]*507+[1]*5])[0]==100*5/512
    counts=[]
    for seed in range(1000):
        ps=push_schedule(seed)
        assert 4<=len(ps)<=8
        assert 100<=ps[0].step<=140
        assert all(40<=b.step-a.step<=100 for a,b in zip(ps,ps[1:]))
        assert all(1<=p.duration<=3 and .5<=p.fraction<=1 for p in ps)
        counts.append(len(ps))
    return dict(score_boundaries='PASS',schedule_seeds=1000,schedule_mean_count=float(np.mean(counts)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--checks',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    print(json.dumps(checks()),flush=True)
    if not args.checks:
        run_latent(resume=args.resume)
