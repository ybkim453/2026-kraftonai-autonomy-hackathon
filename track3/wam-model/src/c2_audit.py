"""Read-only ONNX control interface and recorded-trajectory audit; not an environment rollout."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import onnx
import torch

import data as D
import model as M
from wam import runner as RN
from wam import runtime as RT
from wam.validator import parameter_count

OUT = Path(D.WORK) / 'c2'
SUBS = ['submission_v1', 'submission_v2_bc', 'submission_v5']
T_END = 159


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(p, y):
    p, y = np.asarray(p).ravel(), np.asarray(y).ravel()
    if not p.size:
        return {'n': 0}
    den = float(np.sum(p * p))
    return dict(n=int(p.size), mae=float(np.mean(abs(p-y))),
                flipped_mae=float(np.mean(abs(-p-y))), rms=float(np.sqrt(np.mean(p*p))),
                target_rms=float(np.sqrt(np.mean(y*y))), mean=float(p.mean()),
                corr=float(np.corrcoef(p, y)[0, 1]) if p.std()*y.std() > 1e-10 else None,
                sign_agreement=float(np.mean((p*y)>0)), saturated=float(np.mean(abs(p)>.99)),
                fitted_scale=float(np.sum(p*y)/den) if den else None)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    d, layout = D.Data(), M.CtxLayout()
    held = d.heldout()[0]
    upright = np.flatnonzero(d.labelled & (d.states_ep['kind']=='upright'))
    an = json.load(open(Path(D.WORK)/'analysis.json'))
    other = [e for e in np.flatnonzero(d.labelled) if e not in upright]
    other.sort(key=lambda e: -an['tail_up_by_id'][str(int(d.ids[e]))])
    es = np.unique(np.r_[held, upright, other[:12]]).astype(int)
    policies = {s: RN.Submission(str(Path(D.ROOT)/s), provider='cuda', threads=2) for s in SUBS}
    sub = policies[SUBS[0]]
    report = dict(start_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                  protocol='Recorded RGB replay with real previous actions; self-history ablation is not closed-loop environment evaluation.',
                  ids=d.ids[es].tolist(), n_episodes=len(es), runtime=RT.describe(), artifacts={})
    for s in SUBS:
        base = Path(D.ROOT)/s
        models = {p.stem: onnx.load(p) for p in (base/'graphs').glob('*.onnx')}
        total, per = parameter_count(models)
        report['artifacts'][s] = dict(sha256={p.name:sha(p) for p in (base/'graphs').glob('*.onnx')},
            parameters=total, b_size=float(np.clip((np.log(5e8)-np.log(total))/(np.log(5e8)-np.log(1e6)),0,1)),
            opsets={k:[(o.domain,o.version) for o in v.opset_import] for k,v in models.items()})
    ck = torch.load(Path(D.WORK)/'ckpt_ctrl_bc_train.pt', map_location='cpu', weights_only=False)
    head = M.StateHead(w=ck['head_width']).cuda().eval()
    head.load_state_dict({k[5:]:v for k,v in ck['policy'].items() if k.startswith('head.')})
    all_p, all_y, all_state, all_head = [], [], [], []
    exact, deterministic, batch_diff, stale_sensitivity, latent_diff = [], [], [], [], []
    for start in range(0,len(es),4):
        batch = es[start:start+4]
        B = len(batch)
        grids = np.stack([sub.visual_encode(np.stack([d.ep_frames(e,t,t+1)[0] for e in batch]))
                         for t in range(T_END+1)],1)
        a = np.stack([d.ep_actions(e)[:T_END] for e in batch])
        ctx = sub.run('encode',grids=grids[:,:32],actions=a[:,:31])['ctx']
        emb = ctx[:,layout.o_e:].copy()
        anchor = grids[:,31].reshape(B,-1)
        cself = {s:ctx.copy() for s in SUBS}
        preds = np.empty((len(SUBS),4,B,T_END-31),np.float32)
        hats = []
        for t in range(31,T_END):
            direct = np.concatenate([anchor,grids[:,t-7:t+1].reshape(B,-1),a[:,t-7:t],emb],1)
            exact.append(float(np.max(abs(ctx-direct))))
            zero = ctx.copy(); zero[:,layout.o_acts:layout.o_e] = 0
            stale = ctx.copy()
            stale[:,layout.o_window:layout.o_acts] = np.repeat(grids[:,31:32],8,axis=1).reshape(B,-1)
            for k,s in enumerate(SUBS):
                p = policies[s]
                vals = [p.act(x) for x in (ctx,cself[s],zero,stale)]
                preds[k,:, :, t-31] = np.stack(vals)
                cself[s] = p.run('observe',ctx=cself[s],grid=grids[:,t+1],action_prev=vals[1])['ctx_next']
                if t==31:
                    deterministic.append(float(np.max(abs(vals[0]-p.act(ctx)))))
                    batch_diff.append(float(np.max(abs(vals[0]-np.concatenate([p.act(ctx[i:i+1]) for i in range(B)])))))
                if t>31:
                    stale_sensitivity.append(float(np.mean(abs(vals[0]-vals[3]))))
            with torch.no_grad():
                tx=torch.from_numpy(ctx).cuda()
                _,win,acts,ep=layout.unpack(tx)
                hats.append(head(win,acts,ep).cpu().numpy())
            ctx=sub.run('observe',ctx=ctx,grid=grids[:,t+1],action_prev=a[:,t])['ctx_next']
        cache = np.stack([d.ep_latents(e,0,T_END+1) for e in batch]).astype(np.float32)
        latent_diff.append(float(np.max(abs(grids-cache))))
        all_p.append(preds)
        all_y.append(a[:,31:T_END])
        all_head.append(np.stack(hats,1))
        all_state.append(np.stack([d.ep_states(e)['s'][31:T_END] for e in batch]))
        print(f'{time.strftime("%H:%M:%S")} replay {start+B}/{len(es)} ctx max={max(exact):.3g}',flush=True)
    pred=np.concatenate(all_p,2); target=np.concatenate(all_y); state=np.concatenate(all_state); headval=np.concatenate(all_head)
    kinds=np.asarray(d.states_ep['kind'])[es]
    expert=np.array([an['tail_up_by_id'][str(int(d.ids[e]))]>=an['r_thresh'] for e in es])
    up=(np.abs(np.arctan2(state[:,:,2],state[:,:,3]))<.45)&(np.abs(np.arctan2(state[:,:,5],state[:,:,6]))<.45)
    valid=np.stack([d.ep_states(e)['valid'][31:T_END] for e in es])
    masks={'all':np.ones(target.shape,bool),'heldout':np.broadcast_to(np.isin(es,held)[:,None],target.shape),
           'upright_start':np.broadcast_to((kinds=='upright')[:,None],target.shape),
           'expert_upright':expert[:,None]&up&valid,
           'handover_first16':np.broadcast_to((kinds=='upright')[:,None],target.shape)&(np.arange(T_END-31)<16),
           'upright_slow':up&valid&(abs(state[:,:,4])<1)&(abs(state[:,:,7])<1)}
    report['checks']=dict(ctx_direct_max=max(exact),determinism_max=max(deterministic),batch_row_max=max(batch_diff),
        visual_stale_action_mean_difference=float(np.mean(stale_sensitivity)),cached_fp16_grid_max_difference=max(latent_diff))
    report['policies']={}
    for k,s in enumerate(SUBS):
        r={name:{mode:metrics(pred[k,j][mask],target[mask]) for j,mode in enumerate(['real_history','self_history','zero_history','stale_visual'])}
           for name,mask in masks.items()}
        r['alignment']={str(lag):metrics(pred[k,0,:,2:-2],target[:,2+lag:target.shape[1]-2+lag])
                        for lag in range(-2,3)}
        report['policies'][s]=r
    err=headval[:,:,:8]-state
    for j,c in [(2,3),(5,6)]:
        err[:,:,j]=np.arctan2(np.sin(np.arctan2(headval[:,:,j],headval[:,:,c])-np.arctan2(state[:,:,j],state[:,:,c])),
                             np.cos(np.arctan2(headval[:,:,j],headval[:,:,c])-np.arctan2(state[:,:,j],state[:,:,c])))
    report['head']={name:dict(n=int(mask.sum()),rmse=np.sqrt(np.mean(err[mask]**2,0)).tolist(),bias=np.mean(err[mask],0).tolist())
                    for name,mask in masks.items() if mask.any()}
    report['end_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    np.savez_compressed(OUT/'audit_replay.npz',pred=pred,target=target,state=state,head=headval,es=es,ids=d.ids[es],kinds=kinds,expert=expert,valid=valid)
    (OUT/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report['checks']),flush=True)


if __name__=='__main__':
    main()
