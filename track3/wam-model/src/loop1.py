"""Loop 1 split audit, training pools, and the preserved unl40 ORT evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import data as D
import calib31 as C
import diag as DG


def prepare(a):
    d = D.Data()
    frozen = Path('work/diag/calib31_windows_h7.json')
    wins = C.load_windows(frozen)
    held = set(np.concatenate(d.heldout()).tolist())
    marked = {w['e'] for w in wins if w['heldout']}
    assert marked <= held
    train = set(d.episodes('train').tolist()) - held - marked
    pools = {k: [] for k in ('close_fall',) + C.REGIMES}
    seen = set()
    for r in json.load(open('work/diag/falls.json')):
        e, o = r['e'], r['onset']
        if r['group'] != 'fall' or e not in train or (e, o) in seen or d.states_ep['leg_flag'][e]:
            continue
        seen.add((e, o))
        st = d.ep_states(e)
        th = np.stack([st['th1'], st['th2']], 1)
        with np.errstate(invalid='ignore'):
            ok = DG.upright_slow(th, st['v'][:, 1:]) & st['valid']
        for lead in range(1, 9):
            t = o - lead
            if not (31 <= t <= d.lengths[e] - 33 and ok[t]):
                continue
            row = dict(e=int(e), id=int(d.ids[e]), t=int(t), onset=int(o), lead=lead,
                       heldout=False, labelled=bool(d.labelled[e]))
            pools['close_fall'].append(row)
            if 3 <= lead <= 6:
                pools['upright_fall'].append(row)
    for e in sorted(train):
        if d.states_ep['leg_flag'][e] or d.lengths[e] < 64:
            continue
        f = C.features(d, e)
        regime = C.regime(f, big='sustained', pump_max=np.pi / 2)
        if regime in C.REGIMES and regime != 'upright_fall':
            pools[regime].append(dict(e=e, id=int(d.ids[e]), t=31, heldout=False, labelled=bool(d.labelled[e])))
    counts = {k: dict(windows=len(v), episodes=len({r['e'] for r in v}),
                      true=sum(r['labelled'] for r in v)) for k, v in pools.items()}
    assert all(v and all(r['e'] not in held and not r['heldout'] for r in v) for v in pools.values())
    out = dict(pools=pools, counts=counts, excluded_heldout=sorted(held),
               eval_windows_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
               evaluation_counts={k: {s: sum(w['regime'] == k and (s == 'all' or w['heldout'] == (s == 'heldout'))
                                              for w in wins) for s in ('all', 'train', 'heldout')} for k in C.REGIMES})
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != 'pools'}, indent=1))


def unl40(a):
    d = D.Data()
    wins = [dict(e=int(e), id=int(d.ids[e]), t=31, heldout=True, labelled=False)
            for e in d.heldout()[1]]
    assert len(wins) == 40
    bg = [np.asarray(d.backgrounds[w['e']]) for w in wins]
    scores = {}
    for sub in a.subs:
        pred = C.rollout(d, sub, wins, True, 'cuda')
        s = C.score(d, wins, pred, bg)
        scores[sub] = dict(mean=float(s.mean()), per_episode=s.tolist())
        D.log(sub, 'unl40', scores[sub]['mean'])
    Path(a.out).write_text(json.dumps(dict(windows=wins, scores=scores), indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['prepare', 'unl40'])
    p.add_argument('--out', required=True)
    p.add_argument('--subs', nargs='+', default=['submission_v5', 'cand_L1'])
    a = p.parse_args()
    {'prepare': prepare, 'unl40': unl40}[a.cmd](a)
