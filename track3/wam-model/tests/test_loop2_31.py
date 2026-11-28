import json

import numpy as np
import torch

import data as D
import train as T
import loop2_31_diag as LD
from types import SimpleNamespace
from unittest.mock import patch


def test_replay_sources_exclusion_and_timing():
    d = D.Data()
    spec = json.load(open('work/loop2_31/pools.json'))
    excluded = set(spec['excluded_heldout']) | set(spec['development_episodes'])
    sampler = T.DynSampler(d, d.episodes('train'), np.random.default_rng(0), replay_pools=spec['pools'])
    for _ in range(20):
        es, ts = sampler.replay_pick(40, 32)
        assert not set(es) & excluded
        assert d.labelled[es[:8]].sum() == 6
        assert d.labelled[es[18:30]].sum() == 3
        assert d.labelled[es[30:]].sum() == 2
        for e, t in zip(es[18:30], ts[18:30]):
            state = d.ep_states(e)
            assert state['valid'][t:t+33].all()
            assert (np.abs(np.stack([state['th1'], state['th2']], 1)[t:t+33]) < .45).all()
    assert sum(sampler.counts[k] for k in ('hold_true_open','hold_pseudo_open')) == 120
    assert sum(sampler.counts[k] for k in ('hold_true_move','hold_pseudo_move')) == 120


def test_moving_context_matches_reset_encode_inputs_and_legacy():
    d = D.Data()
    spec = json.load(open('work/loop2_31/pools.json'))
    w = next(w for w in spec['pools']['fall_true'] if w['t'] > 31)
    es, ts = np.array([w['e']]), np.array([w['t']])
    old = T.DynSampler(d, es, np.random.default_rng(0))
    moving = T.DynSampler(d, es, np.random.default_rng(0), moving_context=True)
    b0 = old.make_batch(es, ts, 4, [], 'cpu')
    b1 = moving.make_batch(es, ts, 4, [], 'cpu')
    e, t = es[0], ts[0]
    torch.testing.assert_close(b1['diag'][0], torch.from_numpy(d.ep_latents(e,t-31,t+1).copy()).float())
    torch.testing.assert_close(b1['a_diag'][0], torch.from_numpy(d.ep_actions(e)[t-31:t].copy()))
    torch.testing.assert_close(b0['diag'][0], torch.from_numpy(d.ep_latents(e,0,32).copy()).float())
    for key in ('window','acts','fut','tgt','frames','bg'):
        torch.testing.assert_close(b0[key], b1[key])
    at31 = np.array([31])
    for key, value in old.make_batch(es,at31,4,[],'cpu').items():
        other = moving.make_batch(es,at31,4,[],'cpu')[key]
        if torch.is_tensor(value):
            torch.testing.assert_close(value, other)


def test_diagnostic_original_preserves_raw_pseudo_actions():
    d = SimpleNamespace(ep_frames=lambda e,lo,hi: np.zeros((hi-lo,1,1,3),np.uint8),
                        ep_actions=lambda e,pseudo=False: np.full(100,1.1,np.float32))
    seen = []
    def runner(sub, frames, context_actions, future_actions, **kwargs):
        seen.append((context_actions.copy(),future_actions.copy()))
        return np.zeros((1,len(frames),32,1,1,3),np.uint8)
    with patch.object(LD.RN,'rollout_prediction',runner):
        pred = LD.rollout(d,None,[dict(e=0,t=31)],True,True)
        LD.rollout(d,None,[dict(e=0,t=31)],True,True,mode='onehalf')
    assert np.all(seen[0][0] == np.float32(1.1))
    assert np.all(seen[0][1] == np.float32(1.1))
    assert np.all(seen[1][1] == 1)
    assert pred.shape == (1,32,1,1,3)


def test_cached_diagnostic_score_matches_canonical_stopping_metric():
    gt = np.zeros((32,16,16,3),np.uint8)
    gt[:,2:8,2:4,2] = 255
    pred = gt.copy()
    pred[10:] = 0
    pred[10:,2:8,12:14,2] = 255
    bg = np.zeros((16,16,3),np.uint8)
    d = SimpleNamespace(ep_frames=lambda e,lo,hi: gt, backgrounds=bg[None])
    LD.TARGETS.clear()
    w = dict(e=0,t=31)
    scored, _ = LD.measured_score(pred, LD.target(d,w))
    assert scored == LD.SC.score_frames(pred,gt,bg)
    assert scored['T'] == 10
    assert LD.score(d,[w],gt[None],[bg])[0] == 100
    assert LD.score(d,[w],pred[None],[bg])[0] == scored['s_pred']
    LD.TARGETS.clear()
