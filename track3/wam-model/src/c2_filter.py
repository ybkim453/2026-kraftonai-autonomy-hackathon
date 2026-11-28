"""Raw-versus-SG state/action diagnostic fits, never exported or rolled out."""
import json
from pathlib import Path
import numpy as np
import data as D
import states as S

OUT=Path(D.WORK)/'c2'


def fit(x,y,held):
    mu=x[~held].mean(0);sd=x[~held].std(0)
    xx=np.c_[(x-mu)/np.maximum(sd,1e-8),np.ones(len(x))]
    w=np.linalg.lstsq(xx[~held],y[~held],rcond=None)[0]
    pred=xx[held]@w
    return dict(mae=float(np.mean(abs(pred-y[held]))),
        rmse=np.sqrt(np.mean((pred-y[held])**2,axis=0)).tolist(),
        R2=float(1-np.sum((pred-y[held])**2)/np.sum((y[held]-y[held].mean(0))**2)),
        coefficients=(w[:-1]/sd[:,None]).tolist())


def main():
    d=D.Data();hs=set(d.heldout()[0].tolist());tables=[]
    for e in np.flatnonzero(d.labelled&(d.states_ep['leg_flag']==0)):
        raw=np.asarray(d.states[d.offsets[e]:d.offsets[e+1]],float)
        q=np.c_[(raw[:,0]-d.states_ep['c_rail'][e])/d.states_ep['D_px'][e],raw[:,1:3]]
        v,valid=S.velocities(q,raw[:,3])
        st=d.ep_states(e);qs=np.c_[st['x'],st['th1'],st['th2']]
        a=d.ep_actions(e)
        t=np.arange(34,len(a)-4)
        mask=np.ones(len(t),bool)
        for j in range(-3,5):
            mask&=valid[t+j]&np.isfinite(q[t+j]).all(1)
        mask&=(abs(qs[t,1:])<.3).all(1)&(abs(qs[t,0])<.5)
        t=t[mask]
        if len(t):
            tables.append(dict(e=e,t=t,raw=np.c_[q[t],v[t]],sg=np.c_[qs[t],st['v'][t]],
                raw_next=np.c_[q[t+1],v[t+1]],sg_next=np.c_[qs[t+1],st['v'][t+1]],
                actions=np.stack([a[t+lag] for lag in range(-3,4)],1),
                history=np.stack([a[t+j] for j in range(-7,0)],1)))
    held=np.concatenate([np.full(len(r['t']),r['e'] in hs) for r in tables])
    actions=np.concatenate([r['actions'] for r in tables])
    history=np.concatenate([r['history'] for r in tables])
    out=dict(n_train=int((~held).sum()),n_heldout=int(held.sum()),state_order=['x_D','theta1','theta2','vx_D_s','omega1','omega2'],fits={})
    for kind in ('raw','sg'):
        x=np.concatenate([r[kind] for r in tables]);y=np.concatenate([r[kind+'_next'] for r in tables])
        base=fit(x,y,held)
        out['fits'][kind]=dict(no_action=base,
            state_to_action=fit(x,actions[:,3:4],held),
            state_and_history_to_action=fit(np.c_[x,history],actions[:,3:4],held),
            lagged_actions={str(lag):fit(np.c_[x,actions[:,lag+3]],y,held) for lag in range(-3,4)})
    r=np.load(OUT/'audit_replay.npz');mask=r['expert']
    spectra={}
    for name,aa in [('recorded',r['target'][mask])]+[(s,r['pred'][i,0,mask]) for i,s in enumerate(['v1','v2_bc','v5'])]:
        aa=aa-aa.mean(1,keepdims=True)
        power=abs(np.fft.rfft(aa,axis=1))**2
        freq=np.fft.rfftfreq(aa.shape[1],.04)
        spectra[name]=dict(power_above_6_25_hz=float(power[:,freq>6.25].sum()/power.sum()),
            lag1=float(np.corrcoef(aa[:,:-1].ravel(),aa[:,1:].ravel())[0,1]))
    out['expert_action_spectrum']=spectra
    out['caveat']='Fits diagnose label and action information, not physical identification. SG uses future frames; positive action lags are noncausal diagnostic controls, not admissible policy inputs.'
    (OUT/'filter.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(out,indent=2),flush=True)


if __name__=='__main__':
    main()
