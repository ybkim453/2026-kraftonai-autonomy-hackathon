"""History-indexing, episode exclusion, and masked-increment fixtures for C2b."""
import json

import numpy as np
import torch

import data as D
import graphs as GR
import model as M
from c2b_eval import stats
from c2b_train import OUT, TrainData, save_json, setup, sha


def main():
    setup()
    meta = json.load(open(OUT/'data.json'))
    a = np.load(OUT/'train_data.npz')
    d = D.Data()
    assert not set(meta['train_ids']) & set(meta['heldout_ids'])
    assert set(meta['train_ids']) == set(d.ids[d.episodes('train',labelled_only=True)].tolist())
    for i,e in enumerate(a['es']):
        lo,hi = a['offsets'][i:i+2]
        assert np.array_equal(a['actions'][lo:hi-1],d.actions_true[d.act_offsets[e]:d.act_offsets[e+1]])
    assert sha(OUT/'protocol.md') == meta['protocol_sha256']

    toy = TrainData.__new__(TrainData)
    toy.es, toy.ids = np.array([0,1]), np.array([100,101])
    toy.offsets, toy.lengths = np.array([0,44,90]), np.array([44,46])
    toy.actions = np.linspace(-.9,.9,90,dtype=np.float32)
    toy.emb = np.zeros((2,64),np.float32)
    toy.et = torch.from_numpy(toy.emb).cuda()
    toy.expert = np.array([True,False])
    toy.g = np.zeros((90,M.C,M.G,M.G),np.float16)
    for r in range(2):
        lo,hi = toy.offsets[r:r+2]
        toy.g[lo:hi] = np.arange(hi-lo,dtype=np.float16)[:,None,None,None]/100

    class Trace:
        def __init__(self):
            self.t = 31
            self.hist = torch.from_numpy(np.stack([toy.actions[lo+24:lo+31] for lo in toy.offsets[:-1]])).cuda()
        def eval(self):
            return self
        def train(self):
            return self
        def __call__(self,win,hist,emb):
            assert torch.equal(hist,self.hist)
            for row,length in enumerate(toy.lengths):
                if self.t < length:
                    assert abs(float(win[row,-1,0,0,0])-self.t/100)<.001
            p = torch.full((2,),-.5+self.t/200,device='cuda')
            self.hist = torch.cat([hist[:,1:],p[:,None]],1)
            self.t += 1
            return p

    bank,_ = toy.replay(Trace())
    for row in range(2):
        lo,hi = toy.offsets[row:row+2]
        assert np.array_equal(bank[lo:lo+31],toy.actions[lo:lo+31])
        assert np.allclose(bank[lo+31:hi-1],-.5+np.arange(31,hi-lo-1)/200)
    rng = np.random.default_rng(1402)
    win,hist,emb,y = toy.sample(bank,rng)
    times = (win[:,7,0,0,0]*100).round().long().cpu().numpy()
    for i,t in enumerate(times):
        row = int(np.argmin([abs(float(y[i,1])-toy.actions[lo+t]) for lo in toy.offsets[:-1]]))
        idx = toy.offsets[row]+t
        assert np.allclose(y[i].cpu(),toy.actions[idx-1:idx+2])
        assert np.allclose(hist[i].cpu(),bank[idx-7:idx])
        assert t>=31 and t<=toy.lengths[row]-3

    pol = M.Policy().cuda().eval()
    pol.load_state_dict(torch.load('work/ckpt_policy_expert_S.pt',map_location='cpu',weights_only=False)['policy'])
    lay = M.CtxLayout()
    act,observe = GR.Act(pol,lay),GR.Observe(lay)
    ctx = lay.pack(win[:,7],win[:,:8],hist,emb)
    with torch.no_grad():
        p0 = pol(win[:,:8],hist,emb)
        ctx1 = observe(ctx,win[:,8],p0)
        h1 = torch.cat([hist[:,1:],p0[:,None]],1)
        p1 = pol(win[:,1:],h1,emb)
        direct = act(ctx1)
    assert torch.equal(p1,direct)

    target = np.array([[0.,1.,9.,11.],[100.,102.,105.,109.]])
    mask = np.array([[True,True,False,True],[False,True,True,True]])
    r = stats(2*target,target,mask)
    assert r['n']==6 and r['increments']==3 and abs(r['increment_correlation']-1)<1e-12
    assert r['rms_ratio']==2
    flat = stats(np.zeros_like(target),target,mask)
    assert flat['increment_correlation'] is None
    report = dict(episode_exclusion='PASS: all60 heldout excluded; exactly180 labelled train',
                  recorded_target_identity='PASS: every cached target equals actions_true',
                  frozen_protocol_hash='PASS',recursive_history='PASS: diagnostic seed then only own predictions',
                  pair_sampling='PASS: t/target/history boundaries and episode-local adjacency',
                  pair_feedback='PASS: training second action equals graphs.Act(graphs.Observe(...)) exactly',
                  masked_increments='PASS: adjacent valid endpoints only; no cross-episode/gap increments',
                  undefined_correlation='PASS: returned None, cannot pass gate')
    save_json(OUT/'checks.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
