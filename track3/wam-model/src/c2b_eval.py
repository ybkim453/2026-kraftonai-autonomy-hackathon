"""Export final acts and evaluate fixed heldout real-RGB/own-action-history gates."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import onnx
import torch

import data as D
import graphs as GR
import model as M
from c2b_train import OUT, save_json, setup, sha, stamp
from wam import runner as RN
from wam import runtime as RT
from wam import validator as V


def stats(pred, target, mask):
    p, y = pred[mask], target[mask]
    pair = mask[:, 1:] & mask[:, :-1]
    dp, dy = np.diff(pred, axis=1)[pair], np.diff(target, axis=1)[pair]
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if len(a)>1 and a.std()*b.std()>1e-12 else None
    return dict(n=int(mask.sum()), episodes=int(mask.any(1).sum()), increments=int(pair.sum()),
                mae=float(np.abs(p-y).mean()) if len(p) else None,
                rms=float(np.sqrt(np.mean(p*p))) if len(p) else None,
                target_rms=float(np.sqrt(np.mean(y*y))) if len(y) else None,
                rms_ratio=float(np.sqrt(np.mean(p*p)/np.mean(y*y))) if len(y) and np.mean(y*y)>0 else None,
                correlation=corr(p, y), increment_correlation=corr(dp, dy),
                increment_mae=float(np.abs(dp-dy).mean()) if len(dp) else None,
                increment_rms=float(np.sqrt(np.mean(dp*dp))) if len(dp) else None,
                target_increment_rms=float(np.sqrt(np.mean(dy*dy))) if len(dy) else None)


def export(config):
    setup()
    ck = torch.load(OUT/config/'final.pt', map_location='cpu', weights_only=False)
    assert ck['step'] == 6000 and ck['config'] == config
    pol = M.Policy().eval()
    pol.load_state_dict(ck['policy'])
    lay = M.CtxLayout()
    act = GR.Act(pol, lay).eval()
    dest = OUT/config/'submission'
    assert not dest.exists(), 'Never overwrite an exported configuration'
    shutil.copytree(Path(D.ROOT)/'submission_v5', dest)
    a = np.load(OUT/'train_data.npz')
    g = np.load(OUT/'train_grids.npy', mmap_mode='r')
    rows = a['offsets'][:2]
    anchor = torch.from_numpy(np.stack([g[r+31] for r in rows])).float()
    win = torch.from_numpy(np.stack([g[r+24:r+32] for r in rows])).float()
    hist = torch.from_numpy(np.stack([a['actions'][r+24:r+31] for r in rows]))
    ctx = lay.pack(anchor, win, hist, torch.from_numpy(a['embeddings'][:2]))
    torch.onnx.export(act, (ctx,), str(dest/'graphs/act.onnx'), input_names=['ctx'], output_names=['action'],
                      dynamic_axes={'ctx':{0:'B'}, 'action':{0:'B'}}, opset_version=17, dynamo=False)
    checks = structural(dest)
    with torch.no_grad():
        ref = act(ctx).numpy()
    checks['torch_onnx_max'] = {}
    for provider in ('cpu', 'cuda'):
        sess = RT.make_session(str(dest/'graphs/act.onnx'), provider, threads=2)
        got = sess.run(None, {'ctx':ctx.numpy()})[0]
        checks['torch_onnx_max'][provider] = float(np.max(np.abs(ref-got)))
        assert np.max(np.abs(ref-got)) <= 1e-4
        del sess
    checks['step'] = ck['step']
    checks['architecture'] = 'unchanged model.Policy(w=96) wrapped by graphs.Act'
    checks['trainable_act_parameters'] = sum(p.numel() for p in pol.parameters())
    save_json(OUT/config/'export.json', checks)
    D.log('export', config, checks['act_sha256'], checks['parameters'], checks['b_size'])


def structural(path):
    path = Path(path)
    models = {p.stem:onnx.load(p) for p in (path/'graphs').glob('*.onnx')}
    for m in models.values():
        onnx.checker.check_model(m)
    total, per = V.parameter_count(models)
    act = models['act']
    base = {p.stem:onnx.load(p) for p in (Path(D.ROOT)/'submission_v5/graphs').glob('*.onnx')}
    _, base_per = V.parameter_count(base)
    same = {p.name:sha(p)==sha(Path(D.ROOT)/'submission_v5/graphs'/p.name)
            for p in (path/'graphs').glob('*.onnx') if p.stem!='act'}
    same['manifest.json'] = sha(path/'manifest.json') == sha(Path(D.ROOT)/'submission_v5/manifest.json')
    opsets = {k:[(o.domain,o.version) for o in m.opset_import] for k,m in models.items()}
    random_ops = [n.op_type for m in models.values() for n in m.graph.node if n.op_type.startswith('Random')]
    inputs = [i.name for i in act.graph.input]
    ok = (all(same.values()) and len(same)==7 and inputs==['ctx'] and not random_ops
          and all(len(v)==1 and v[0][0] in ('','ai.onnx') and v[0][1]==17 for v in opsets.values())
          and per['act']<=base_per['act'] and total<=5_000_000)
    assert ok
    return dict(ok=ok, act_sha256=sha(path/'graphs/act.onnx'), parameters=total, per_graph=per,
                b_size=float(np.clip((np.log(5e8)-np.log(total))/(np.log(5e8)-np.log(1e6)),0,1)),
                v5_act_parameters=base_per['act'], unchanged=same, opsets=opsets,
                random_ops=random_ops, act_inputs=inputs)


def evaluate():
    setup()
    d = D.Data()
    es = d.heldout()[0]
    train_ids = json.load(open(OUT/'data.json'))['train_ids']
    assert not set(d.ids[es].tolist()) & set(train_ids)
    paths = {'v1':Path(D.ROOT)/'submission_v1', 'A':OUT/'A/submission', 'B':OUT/'B/submission'}
    policies = {k:RN.Submission(str(p), provider='cuda', threads=2) for k,p in paths.items()}
    sub, lay = policies['v1'], M.CtxLayout()
    for p in paths.values():
        for name in ('encode', 'observe', 'visual_encode'):
            assert sha(p/f'graphs/{name}.onnx') == sha(Path(D.ROOT)/f'submission_v5/graphs/{name}.onnx')
    pred = {k:np.empty((len(es),128),np.float32) for k in ('v1_teacher','v1','A','B')}
    targets = np.empty((len(es),128),np.float32)
    checks = {k:dict(repeat_max=0., batch_row_max=0., own_ctx_max=0., repeat_bit_equal=True) for k in policies}
    cpu_sessions = {k:RT.make_session(str(p/'graphs/act.onnx'), 'cpu', threads=2) for k,p in paths.items()}
    parity = {k:0. for k in policies}
    an = json.load(open(Path(D.WORK)/'analysis.json'))
    states, valid = [], []
    for start in range(0, len(es), 4):
        batch = es[start:start+4]
        b = len(batch)
        grids = np.stack([sub.visual_encode(np.stack([d.ep_frames(e,t,t+1)[0] for e in batch]))
                         for t in range(160)],1)
        actions = np.stack([d.actions_true[d.act_offsets[e]:d.act_offsets[e]+159] for e in batch])
        targets[start:start+b] = actions[:,31:159]
        ctf = sub.run('encode',grids=grids[:,:32],actions=actions[:,:31])['ctx']
        contexts = {k:ctf.copy() for k in policies}
        history = {k:actions.copy() for k in policies}
        emb, anchor = ctf[:,lay.o_e:].copy(), grids[:,31].reshape(b,-1)
        for t in range(31,159):
            pred['v1_teacher'][start:start+b,t-31] = np.clip(sub.act(ctf),-1,1)
            for name, p in policies.items():
                ctx = contexts[name]
                direct = np.concatenate([anchor,grids[:,t-7:t+1].reshape(b,-1),history[name][:,t-7:t],emb],1)
                checks[name]['own_ctx_max'] = max(checks[name]['own_ctx_max'],float(np.max(np.abs(ctx-direct))))
                action = np.clip(p.act(ctx),-1,1)
                assert np.isfinite(action).all()
                pred[name][start:start+b,t-31] = action
                history[name][:,t] = action
                if t in (31,64,127,158):
                    np.random.seed(123)
                    torch.manual_seed(123)
                    repeated = np.clip(p.act(ctx),-1,1)
                    checks[name]['repeat_max'] = max(checks[name]['repeat_max'],float(np.max(np.abs(action-repeated))))
                    checks[name]['repeat_bit_equal'] &= bool(np.array_equal(action,repeated))
                    rows = np.concatenate([p.act(ctx[i:i+1]) for i in range(b)])
                    checks[name]['batch_row_max'] = max(checks[name]['batch_row_max'],float(np.max(np.abs(action-rows))))
                    cpu = cpu_sessions[name].run(None,{'ctx':ctx})[0]
                    parity[name] = max(parity[name],float(np.max(np.abs(action-cpu))))
                contexts[name] = p.run('observe',ctx=ctx,grid=grids[:,t+1],action_prev=action)['ctx_next']
            ctf = sub.run('observe',ctx=ctf,grid=grids[:,t+1],action_prev=actions[:,t])['ctx_next']
        for e in batch:
            s = d.ep_states(e)
            states.append(s['s'][31:159])
            valid.append(s['valid'][31:159])
        D.log('heldout replay', start+b, '/', len(es))
    state, valid = np.array(states), np.array(valid)
    kinds = np.array(d.states_ep['kind'])[es]
    expert = np.array([an['tail_up_by_id'][str(int(d.ids[e]))]>=an['r_thresh'] for e in es])
    up = (np.abs(np.arctan2(state[:,:,2],state[:,:,3]))<.45)&(np.abs(np.arctan2(state[:,:,5],state[:,:,6]))<.45)
    mask = {'expert_upright':expert[:,None]&up&valid,
            'expert_upright_start_full':np.broadcast_to((expert&(kinds=='upright'))[:,None],targets.shape),
            'all':np.ones(targets.shape,bool),
            'expert_full':np.broadcast_to(expert[:,None],targets.shape)}
    for kind in ('upright','mid','hanging'):
        mask[kind] = np.broadcast_to((kinds==kind)[:,None],targets.shape)
    measurements = {k:{stratum:stats(p,targets,m) for stratum,m in mask.items()} for k,p in pred.items()}
    per_episode = {k:[dict(id=int(d.ids[e]),kind=str(kinds[i]),expert=bool(expert[i]),
                         mae=float(np.abs(p[i]-targets[i]).mean()),
                         primary_frames=int(mask['expert_upright'][i].sum())) for i,e in enumerate(es)]
                   for k,p in pred.items()}
    old = np.load(Path(D.WORK)/'c2/audit_replay.npz')
    old_rows = np.array([int(np.flatnonzero(old['ids']==i)[0]) for i in d.ids[es]])
    audit_parity = {name:float(np.max(np.abs(pred[name]-old['pred'][0,j,old_rows])))
                    for name,j in [('v1_teacher',0),('v1',1)]}
    out = dict(created_utc=stamp(),runtime=RT.describe(),ids=d.ids[es].tolist(),n_episodes=len(es),
               action_times=[31,158],steps_per_episode=128,measurements=measurements,
               checks=checks,cpu_cuda_max=parity,per_episode=per_episode,
               previous_audit_max=audit_parity,
               primary_ids=[int(d.ids[e]) for i,e in enumerate(es) if mask['expert_upright'][i].any()],
               expert_upright_start_ids=d.ids[es[expert&(kinds=='upright')]].tolist(),
               mask_definition='existing expert flag AND both abs(theta)<.45 AND valid; exact previous audit definition')
    np.savez_compressed(OUT/'replay.npz',**pred,target=targets,es=es,ids=d.ids[es],kinds=kinds,
                        expert=expert,valid=valid,state=state,primary_mask=mask['expert_upright'])
    save_json(OUT/'evaluation.json',out)
    D.log('heldout primary measurements', {k:v['expert_upright'] for k,v in measurements.items()})


def kit_validator(path, out):
    p = subprocess.run([sys.executable,'-m','wam.validator',str(Path(path).resolve()),'--json'],
                       cwd=D.KIT, text=True, capture_output=True)
    Path(out).write_text(p.stdout)
    Path(str(out)+'.stderr').write_text(p.stderr)
    report = json.loads(p.stdout)
    assert bool(report['ok']) == (p.returncode==0)
    return report


def gates():
    e = json.load(open(OUT/'evaluation.json'))
    m = e['measurements']
    base, tf = m['v1']['expert_upright'], m['v1_teacher']['expert_upright']
    reports = {}
    for config in ('A','B'):
        v = m[config]['expert_upright']
        check = e['checks'][config]
        ex = json.load(open(OUT/config/'export.json'))
        val = kit_validator(OUT/config/'submission',OUT/config/'validator.json')
        rows = {}
        def row(name,value,threshold,ok):
            rows[name] = dict(value=value,threshold=threshold,pass_gate=bool(ok))
        defined = all(v[k] is not None and np.isfinite(v[k]) for k in ('mae','increment_correlation','rms_ratio')) and v['n']>0
        row('primary_defined',v['n'],'nonempty, finite MAE/RMS/correlation',defined)
        row('mae_relative',v['mae'],.9*base['mae'],defined and v['mae']<=.9*base['mae'])
        row('mae_teacher_plus_05',v['mae'],tf['mae']+.05,defined and v['mae']<=tf['mae']+.05)
        row('increment_correlation',v['increment_correlation'],'>=0.5',defined and v['increment_correlation']>=.5)
        row('rms_ratio',v['rms_ratio'],'[0.75,1.25]',defined and .75<=v['rms_ratio']<=1.25)
        for kind in ('mid','hanging'):
            limit = m['v1'][kind]['mae']+.03
            row(kind+'_mae',m[config][kind]['mae'],limit,m[config][kind]['mae']<=limit)
        row('determinism',check,'repeat/batch/CPU-CUDA<=1e-4; exact ctx feedback',
            check['repeat_max']<=1e-4 and check['batch_row_max']<=1e-4 and check['own_ctx_max']==0 and e['cpu_cuda_max'][config]<=1e-4)
        row('structure',ex['parameters'],'opset17;ctx only;act<=v5;total<=5M;only act changed',ex['ok'])
        row('final_step',ex['step'],6000,ex['step']==6000)
        row('kit_validator_staging',val['ok'],'PASS',val['ok'])
        reports[config] = dict(gates=rows,pass_all=all(r['pass_gate'] for r in rows.values()),
                               act_sha256=ex['act_sha256'],parameters=ex['parameters'],b_size=ex['b_size'])
    eligible = [k for k,v in reports.items() if v['pass_all']]
    selected = min(eligible,key=lambda k:(m[k]['expert_upright']['mae'],k)) if eligible else None
    dest = Path(D.ROOT)/'cand_C2b'
    assert not dest.exists(), 'Do not overwrite a candidate'
    final_validator = None
    if selected:
        shutil.copytree(OUT/selected/'submission',dest)
        final_validator = kit_validator(dest,OUT/'candidate_validator.json')
        assert final_validator['ok']
        structural(dest)
    provenance = json.load(open(OUT/'data.json'))
    protected = {**provenance['protected_sha256'],**provenance['source_sha256']}
    unchanged = {p:sha(p)==h for p,h in protected.items()}
    assert all(unchanged.values())
    out = dict(completed_utc=stamp(),configs=reports,selected=selected,
               verdict='ADOPT' if selected else 'REJECT',candidate_exists=dest.exists(),
               candidate_validator=final_validator,protected_unchanged=unchanged,
               baseline_primary=base,baseline_teacher_primary=tf,
               candidate_act_sha256=reports[selected]['act_sha256'] if selected else None)
    save_json(OUT/'gates.json',out)
    D.log(out['verdict'], 'selected', selected)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd',choices=['export_A','export_B','evaluate','gates'])
    args = ap.parse_args()
    if args.cmd.startswith('export_'):
        export(args.cmd[-1])
    elif args.cmd=='evaluate':
        evaluate()
    else:
        gates()
