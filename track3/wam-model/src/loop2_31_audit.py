"""Loop 2 unchanged gate aggregation and graph integrity audit."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch

import data as D
from wam import contract as CT
from wam import runner as RN


def audit(config, dest):
    directory=Path(dest)
    sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    base=torch.load('work/ckpt_dynamics_ft_S.pt',map_location='cpu')
    ck=torch.load(f'work/loop2_31/{config}.pt',map_location='cpu')
    ex=torch.load(f'work/loop2_31/export_{config}.pt',map_location='cpu')
    pools=json.load(open('work/loop2_31/pools.json'))
    assert pools['protocol_sha256']==sha(Path('work/loop2_31/protocol.md'))
    assert pools['h7_sha256']==sha(Path('work/diag/calib31_windows_h7.json'))
    excluded=set(pools['excluded_heldout']) | set(pools['development_episodes'])
    assert all(w['e'] not in excluded and not w['heldout'] for rows in pools['pools'].values() for w in rows)
    if config=='C3':
        importance=torch.load('work/loop2_31/importance.pt',map_location='cpu')
        assert len(importance['samples'])==128
        assert all(w['e'] not in excluded and not w['heldout'] for w in importance['samples'])
    assert ck['step'] == (0 if config=='C1' else 8000)
    assert all(torch.equal(v,ck['encoder'][k]) for k,v in base['encoder'].items())
    assert all(torch.equal(v,ex['dynamics'][k]) for k,v in ck['dynamics'].items())
    graphs={}
    for path in sorted((directory/'graphs').glob('*.onnx')):
        m=onnx.load(path)
        assert [(o.domain,o.version) for o in m.opset_import] == [('',17)]
        assert not any(n.op_type.startswith('Random') for n in m.graph.node)
        same=sha(path)==sha(Path('submission_v5/graphs')/path.name)
        if path.stem!='predict_step':
            assert same
        if path.stem=='act':
            assert [i.name for i in m.graph.input]==['ctx']
        graphs[path.name]=dict(sha256=sha(path),identical_to_v5=same)
    assert (directory/'manifest.json').read_bytes()==Path('submission_v5/manifest.json').read_bytes()
    d=D.Data()
    e=int(d.heldout()[0][0])
    sub=RN.Submission(dest,provider='cuda')
    ctx=sub.encode_context(d.ep_frames(e,0,32)[None],d.ep_actions(e)[None,:31].astype(np.float32))
    fut=d.ep_actions(e)[None,31:35].astype(np.float32)
    p0,c0=sub.predict(ctx.copy(),fut,CT.seed_bundle(0,4,1)[0])
    p1,c1=sub.predict(ctx.copy(),fut,CT.seed_bundle(123,4,1)[0])
    assert np.array_equal(p0,p1) and np.array_equal(c0,c1)
    j=json.load(open(f'work/diag/loop2_31_calib_{config}.json'))
    p=j['paired_by_base']['submission_v5'][dest]
    u=json.load(open(f'work/loop2_31/unl40_{config}.json'))['scores']
    f=json.load(open(f'work/loop2_31/free_{config}.json'))['summary']
    v=json.load(open(f'work/logs/loop2_31_validator_{config}.log'))
    params=v['numbers']['parameters']['total_shared_once']
    gates=dict(validator=dict(value=v['ok'],threshold=True,passed=v['ok']),
               parameters=dict(value=params,threshold='<=5000000',passed=params<=5000000))
    for key in ('weak','pump','upright_fall','catch','big','mean'):
        threshold=8 if key=='upright_fall' else 1.5 if key=='mean' else -2
        gates[key]=dict(value=p[key]['diff'],ci95=p[key]['ci95'],threshold=threshold,passed=p[key]['diff']>=threshold)
    gates['mean_ci_lower']=dict(value=p['mean']['ci95'][0],threshold='>0',passed=p['mean']['ci95'][0]>0)
    delta=u[dest]['mean']-u['submission_v5']['mean']
    gates['unl40']=dict(value=u[dest]['mean'],base=u['submission_v5']['mean'],delta=delta,
                       threshold=u['submission_v5']['mean']-1,passed=delta>=-1)
    gates['free']=dict(value=f['all']['median'],threshold='<=10',passed=f['all']['median']<=10)
    result=dict(config=config,submission=dest,gates=gates,adopt=all(g['passed'] for g in gates.values()),graphs=graphs,
                opset=17,encoder_frozen=True,export_weights_exact=True,manifest_identical=True,act_ctx_only=True,
                deterministic_seed_probe=True,step=ck['step'],sampling=ck.get('sampling'))
    Path(f'work/loop2_31/gates_{config}.json').write_text(json.dumps(result,indent=1))
    print(json.dumps(result,indent=1))


if __name__=='__main__':
    audit(*sys.argv[1:])
