"""Loop 2 split preparation, predeclared interpolation, and diagonal retention importance."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import calib31 as C
import data as D
import graphs as GR
import model as M
import scoring as SC
import states as S
import train as T
from wam import contract as CT

OUT = Path('work/loop2_31')
BASE = 'work/ckpt_dynamics_ft_S.pt'
SPECIAL = 'work/ckpt_dynamics_L1_A.pt'
ALPHAS = (0, .05, .10, .15, .20, .25, .30, .40, .50, .75, 1)


def prepare():
    d = D.Data()
    h7 = C.load_windows('work/diag/calib31_windows_h7.json')
    held = set(np.concatenate(d.heldout()).tolist()) | {r['e'] for r in h7 if r['heldout']}
    h7eps = {r['e'] for r in h7}
    available = set(d.episodes('train')) - held
    dev = []
    for kind, n in [('upright',36), ('hanging',24), ('mid',20)]:
        choices = [int(e) for e in available - h7eps if not d.labelled[e] and d.states_ep['kind'][e] == kind
                   and not d.states_ep['leg_flag'][e]]
        choices.sort(key=lambda e: hashlib.sha256(f'loop2-dev:{d.ids[e]}'.encode()).hexdigest())
        assert len(choices) >= n
        dev += choices[:n]
    train = available - set(dev)
    old = json.load(open('work/loop1/pools.json'))['pools']
    pools = {r: [w for w in old[r] if w['e'] in train] for r in C.REGIMES}
    for label, source in [(True,'true'), (False,'pseudo')]:
        pools[f'fall_{source}'] = [w for w in old['close_fall'] if w['e'] in train and w['labelled'] == label]
        for group in ('hold', 'broad'):
            for timing in ('open', 'move'):
                pools[f'{group}_{source}_{timing}'] = []
    for e in sorted(train):
        if d.states_ep['leg_flag'][e]:
            continue
        source = 'true' if d.labelled[e] else 'pseudo'
        def row(t):
            return dict(e=int(e), id=int(d.ids[e]), t=int(t), labelled=bool(d.labelled[e]), heldout=False)
        pools[f'broad_{source}_open'].append(row(31))
        pools[f'broad_{source}_move'].append(row(-1))
        st = d.ep_states(e)
        th = np.stack([st['th1'], st['th2']], 1)
        good = st['valid'] & (np.abs(S.wrap(th)) < C.UP).all(1)
        for t in range(31, int(d.lengths[e])-32, 16):
            if good[t:t+33].all():
                pools[f'hold_{source}_' + ('open' if t == 31 else 'move')].append(row(t))
    assert all(pools.values())
    assert all(w['e'] not in held | set(dev) for rows in pools.values() for w in rows)
    info = dict(pools=pools, excluded_heldout=sorted(held), development_episodes=dev,
                development_ids=[int(d.ids[e]) for e in dev],
                development_kinds=[str(d.states_ep['kind'][e]) for e in dev],
                counts={k: dict(windows=len(v), episodes=len({r['e'] for r in v}), true=sum(w['labelled'] for w in v))
                        for k,v in pools.items()},
                h7_sha256=hashlib.sha256(Path('work/diag/calib31_windows_h7.json').read_bytes()).hexdigest(),
                protocol_sha256=hashlib.sha256(Path('work/loop2_31/protocol.md').read_bytes()).hexdigest())
    (OUT/'pools.json').write_text(json.dumps(info, indent=1))
    D.log('pool counts', info['counts'])
    D.log('development IDs', info['development_ids'])


class DevEval:
    def __init__(self, d, stem, enc, layout, es):
        self.d, self.stem, self.layout = d, stem, layout
        self.es = es
        self.ctx = []
        self.fut = np.stack([d.ep_actions(e, True)[31:63] for e in es]).astype(np.float32)
        with torch.no_grad():
            for e in es:
                fr = torch.from_numpy(d.ep_frames(e, 0, 32).copy()).cuda().permute(0,3,1,2).float()/255
                g = stem.encoder(fr)[None]
                a = torch.from_numpy(d.ep_actions(e, True)[:31].copy()).cuda()[None]
                self.ctx.append(layout.pack(g[:,-1], g[:,-8:], a[:,-7:], enc(g,a)))
        self.ctx = torch.cat(self.ctx)

    def evaluate(self, core):
        pstep, upd = GR.PredictStep(core, self.layout), GR.Update(self.layout)
        scores=[]
        with torch.no_grad():
            for lo in range(0,len(self.es),20):
                c = self.ctx[lo:lo+20]
                a = torch.from_numpy(self.fut[lo:lo+20]).cuda()
                frames=[]
                for h in range(32):
                    z = pstep(None,None,None,a[:,h:h+1],c)
                    frames.append(CT.quantize(self.stem.decoder(z[:,0]).permute(0,2,3,1).cpu().numpy()))
                    c = upd(c,z,a[:,h:h+1])
                pred=np.stack(frames,1)
                for e,p in zip(self.es[lo:lo+20],pred):
                    scores.append(SC.score_frames(p,self.d.ep_frames(e,32,64),self.d.backgrounds[e])['s_pred'])
        return scores


def grid():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    d = D.Data()
    pool = json.load(open(OUT/'pools.json'))
    base, special = (torch.load(p,map_location='cpu') for p in (BASE,SPECIAL))
    assert all(torch.equal(v,special['encoder'][k]) for k,v in base['encoder'].items())
    layout, enc, core, _ = GR.new_modules('S')
    enc.load_state_dict(base['encoder'])
    enc,core=enc.cuda().eval(),core.cuda().eval()
    stem=M.load_stem('work/stem_selected.pt').cuda().eval()
    ev=DevEval(d,stem,enc,layout,pool['development_episodes'])
    rows=[]
    def weights(alpha):
        return {k: torch.lerp(v,special['dynamics'][k],alpha) for k,v in base['dynamics'].items()}
    for alpha in ALPHAS:
        core.load_state_dict(weights(alpha))
        s=ev.evaluate(core)
        result=dict(alpha=alpha,mean=float(np.mean(s)),per_episode=s)
        rows.append(result)
        D.log('C1 development',alpha,result['mean'])
    threshold=rows[0]['mean']-1
    selected=max(r['alpha'] for r in rows if r['mean']>=threshold)
    (OUT/'grid.json').write_text(json.dumps(dict(rows=rows,threshold=threshold,selected_alpha=selected,
        selection='largest alpha with development mean >= development v5 - 1',
        development_ids=pool['development_ids']),indent=1))
    torch.save(dict(encoder=base['encoder'],dynamics=weights(selected),variant='S',step=0,
        args=dict(base=BASE,ft=SPECIAL,alpha=selected,protocol=pool['protocol_sha256'])),OUT/'C1.pt')
    D.log('C1 selected alpha',selected)


def importance():
    torch.manual_seed(31)
    rng=np.random.default_rng(31)
    d=D.Data()
    pools=json.load(open(OUT/'pools.json'))['pools']
    layout,enc,core,_=GR.new_modules('S')
    base=torch.load(BASE,map_location='cpu')
    enc.load_state_dict(base['encoder'])
    core.load_state_dict(base['dynamics'])
    stem=M.load_stem('work/stem_selected.pt').cuda().eval()
    enc,core=enc.cuda().eval(),core.cuda().eval()
    for p in list(stem.parameters())+list(enc.parameters()):
        p.requires_grad_(False)
    mods=(enc,GR.PredictStep(core,layout),GR.Update(layout),layout)
    sampler=T.DynSampler(d,d.episodes('train'),rng,moving_context=True)
    weighted={k:torch.zeros_like(p) for k,p in core.named_parameters()}
    samples=[]
    for i in range(128):
        group='hold' if i%2 == 0 else 'broad'
        source='true' if (i//2)%4 == 0 else 'pseudo'
        timing='open' if (i//8)%2 == 0 else 'move'
        part=pools[f'{group}_{source}_{timing}']
        w=dict(part[int(rng.integers(len(part)))])
        if w['t']==-1:
            w['t']=int(rng.integers(32,d.lengths[w['e']]-32))
        b=sampler.make_batch(np.array([w['e']]),np.array([w['t']]),4,T.pixel_steps(4),'cuda')
        core.zero_grad(set_to_none=True)
        loss,_,_,_=T.rollout_loss(mods,b,4,T.pixel_steps(4),stem.decoder,1)
        loss.backward()
        for k,p in core.named_parameters():
            weighted[k]+=p.grad.detach().square()/128
        samples.append(w)
    mean=sum(v.sum() for v in weighted.values())/sum(v.numel() for v in weighted.values())
    weighted={k:(v/mean).clamp(.1,10).cpu() for k,v in weighted.items()}
    torch.save(dict(importance=weighted,samples=samples,raw_mean=float(mean),method='128 per-example supervised H4 squared gradients; mean-normalized, clipped .1..10'),OUT/'importance.pt')
    D.log('importance saved',float(mean))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=['prepare','grid','importance'])
    a=p.parse_args()
    dict(prepare=prepare,grid=grid,importance=importance)[a.cmd]()
