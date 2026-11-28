import json
from types import SimpleNamespace

import numpy as np
import torch

import train as T
import calib31 as C


def test_prefix_loss_self_feedback_and_gradient():
    weight = torch.tensor(1.1, requires_grad=True)
    enc = lambda d, a: d
    layout = SimpleNamespace(pack=lambda anchor, win, acts, e: win)
    pstep = lambda z, level, step, a, ctx: (ctx * weight)[:, None]
    update = lambda ctx, z, a: z[:, 0]
    b = dict(diag=torch.ones(1, 1), a_diag=None, window=torch.ones(1), acts=None,
             fut=torch.zeros(1, 16), tgt=torch.zeros(1, 16))
    loss, _, _, _ = T.rollout_loss((enc, pstep, update, layout), b, 16, [], None, 0,
                                  (4, 8, 16), 1)
    terms = [torch.nn.functional.huber_loss(weight ** h, torch.tensor(0.), delta=T.HUBER_DELTA)
             for h in range(1, 17)]
    expected = sum(terms) / 16 + sum(sum(terms[:h]) / h for h in (4, 8, 16)) / 3
    torch.testing.assert_close(loss, expected)
    actual_grad = torch.autograd.grad(loss, weight, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, weight)[0]
    torch.testing.assert_close(actual_grad, expected_grad)
    legacy, _, _, _ = T.rollout_loss((enc, pstep, update, layout), b, 16, [], None, 0)
    torch.testing.assert_close(legacy, sum(terms) / 16)


def test_sampler_split_lead_balance():
    d = T.D.Data()
    pools = json.load(open('work/loop1/pools.json'))['pools']
    sampler = T.DynSampler(d, d.episodes('train'), np.random.default_rng(0),
                           fall_frac=.4, window_pools=pools, fall_true_frac=.8)
    held = set(np.concatenate(d.heldout()).tolist())
    for _ in range(100):
        es, ts = sampler.balanced_pick(25, 16)
        assert not set(es) & held
        assert d.labelled[es[:10]].sum() == 8
        for offset, key in enumerate(C.REGIMES):
            allowed = {(r['e'], r['t']) for r in pools[key]}
            assert all((e, t) in allowed for e, t in zip(es[10+offset*3:13+offset*3], ts[10+offset*3:13+offset*3]))
    assert all(1 <= r['lead'] <= 8 for r in pools['close_fall'])
    assert sampler.counts['close_fall'] == 1000


def test_episode_bootstrap_preserves_clusters():
    wins = [dict(e=e, regime=r) for e in range(4) for r in C.REGIMES for _ in range(e+1)]
    base = np.zeros(len(wins))
    delta = np.array([w['e'] for w in wins], dtype=float)
    p = C.episode_paired({'base': base, 'cand': delta}, wins, 'base')['cand']
    assert p['weak']['episodes'] == 4
    assert p['weak']['windows'] == 10
    assert p['weak']['diff'] == 2
    assert p['mean']['ci95'] == p['weak']['ci95']
