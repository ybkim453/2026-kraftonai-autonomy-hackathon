"""Summarize replay interventions and local input identification; no policy training."""
import json
from pathlib import Path
import numpy as np
import torch
import data as D
import model as M
from c2_audit import metrics,SUBS

OUT=Path(D.WORK)/'c2'


def replay():
    z=np.load(OUT/'audit_replay.npz')
    r=json.loads((OUT/'audit.json').read_text())
    p,y=z['pred'],z['target']
    out={}
    for i,s in enumerate(SUBS):
        r['policies'][s]['alignment']={str(lag):metrics(p[i,0,:,2:-2],y[:,2+lag:y.shape[1]-2+lag]) for lag in range(-2,3)}
        masks={'all':np.ones(y.shape,bool),'upright_start':np.broadcast_to((z['kinds']=='upright')[:,None],y.shape),
               'expert':np.broadcast_to(z['expert'][:,None],y.shape),
               'handover_first16':(z['kinds']=='upright')[:,None]&(np.arange(y.shape[1])<16)}
        stats={}
        for name,mask in masks.items():
            change=mask[:,1:]&mask[:,:-1]
            stats[name]=dict(previous_action_baseline=metrics(y[:,:-1][change],y[:,1:][change]),
                action_increments=metrics(np.diff(p[i,0],axis=1)[change],np.diff(y,axis=1)[change]),
                self_history_mae_increase=float(np.mean(abs(p[i,1][mask]-y[mask])-abs(p[i,0][mask]-y[mask]))),
                history_intervention_action_change=float(np.mean(abs(p[i,1][mask]-p[i,0][mask]))),
                stale_visual_action_change=float(np.mean(abs(p[i,3][mask]-p[i,0][mask]))))
        out[s]=stats
    (OUT/'audit.json').write_text(json.dumps(r,indent=2,allow_nan=False))
    d=D.Data();true_s=[]
    for e in z['es']:
        st=d.ep_states(e)
        true_s.append(np.concatenate([st['s'][31:159],np.tile([st['L1'],st['L2']],(128,1))],axis=1))
    true_s=np.stack(true_s).astype(np.float32)
    torch.set_num_threads(2)
    out['controller_state_vs_image']={}
    for s,ckpt in [('submission_v2_bc','ckpt_ctrl_bc_train.pt'),('submission_v5','ckpt_ctrl_cl_ft2.pt')]:
        ck=torch.load(Path(D.WORK)/ckpt,map_location='cpu',weights_only=False)
        ctrl=M.Controller(use_e=ck['use_e']).eval()
        ctrl.load_state_dict({k[5:]:v for k,v in ck['policy'].items() if k.startswith('ctrl.')})
        assert not ck['use_e']
        with torch.no_grad():
            pred=ctrl(torch.from_numpy(true_s.reshape(-1,10)),torch.zeros(true_s.shape[0]*128,64)).numpy().reshape(y.shape)
        good=z['valid']&(abs(np.arctan2(z['state'][:,:,2],z['state'][:,:,3]))<.45)&(abs(np.arctan2(z['state'][:,:,5],z['state'][:,:,6]))<.45)
        i=SUBS.index(s)
        out['controller_state_vs_image'][s]=dict(label_state_vs_recorded=metrics(pred[good],y[good]),
            image_vs_recorded=metrics(p[i,0][good],y[good]),
            image_vs_label_state=metrics(p[i,0][good],pred[good]))
    return out


def identification():
    d=D.Data();held=set(d.heldout()[0].tolist())
    per=[]
    for e in np.flatnonzero(d.labelled&(d.states_ep['leg_flag']==0)):
        st=d.ep_states(e)
        a=d.ep_actions(e)
        q=np.stack([st['x'],st['v'][:,0],st['th1'],st['v'][:,1],st['th2'],st['v'][:,2]],1)
        mask=st['valid'][:-1]&st['valid'][1:]&(abs(q[:-1,2])<.3)&(abs(q[:-1,4])<.3)&(abs(q[:-1,0])<.5)
        mask[:31]=False
        mask&=np.isfinite(q[:-1]).all(1)&np.isfinite(q[1:]).all(1)
        if mask.any():
            per.append((e,q[:-1][mask],a[mask,None],q[1:][mask]))
    train=[r for r in per if r[0] not in held];test=[r for r in per if r[0] in held]
    x=np.concatenate([np.c_[q,a] for _,q,a,yp in train]);y=np.concatenate([r[3] for r in train])
    xt=np.concatenate([np.c_[q,a] for _,q,a,yp in test]);yt=np.concatenate([r[3] for r in test])
    scale=x.std(0);mean=x.mean(0)
    results={}
    for with_action in (False,True):
        n=7 if with_action else 6
        xx=np.c_[(x[:,:n]-mean[:n])/scale[:n],np.ones(len(x))]
        xxx=np.c_[(xt[:,:n]-mean[:n])/scale[:n],np.ones(len(xt))]
        w=np.linalg.lstsq(xx,y,rcond=None)[0]
        pred=xxx@w
        A=(w[:6]/scale[:6,None]).T
        results[str(with_action)]=dict(heldout_rmse=np.sqrt(np.mean((pred-yt)**2,0)).tolist(),
            design_condition=float(np.linalg.cond(xx)),A_eigen_abs=np.abs(np.linalg.eigvals(A)).tolist(),
            action_coefficient=(w[6]/scale[6]).tolist() if with_action else None)
    xx=np.c_[(x[:,:6]-mean[:6])/scale[:6],np.ones(len(x))]
    kk=np.linalg.lstsq(xx,x[:,6],rcond=None)[0]
    residual=x[:,6]-xx@kk
    return dict(n_train=len(x),n_heldout=len(xt),n_train_episodes=len(train),n_heldout_episodes=len(test),
        state_order=['x_D','vx_D_s','theta1','omega1','theta2','omega2'],fits=results,
        action_rms=float(np.sqrt(np.mean(x[:,6]**2))),conditional_action_residual_rms=float(np.sqrt(np.mean(residual**2))),
        action_R2_from_state=float(1-np.var(residual)/np.var(x[:,6])),
        caveat='Descriptive local regressions on centered-SG labels, not an identified physical plant or causal action gain; not used for rollout or policy selection.')


if __name__=='__main__':
    result=dict(replay=replay(),identification=identification())
    (OUT/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result,indent=2),flush=True)
