"""v5 gate.

    python _workspace/v5/gate.py --cand ID=PATH [...] [--base PATH] [--oof ID=HOLDOUT_JSON ... --oof-base JSON]

Every trajectory is Sim(params) of submission_v2/sim.py (= freeA sim.py) replayed with data.replay_one.
Thresholds are the freeA values recomputed in this run. PASS = score gate (S_proxy120, S_win40-60,
S_position >= base) and yaw-bias gate on the fixed freeA on-track samples (no worse than freeA:
|bias| <= |base| + BIAS_TOL for straight-fast and turn-fast) and no 120 s stability 'fail' and, when an oof
JSON is given, the three oof scores >= the freeA oof scores. Writes gate_<ID>.json and gate.txt.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, '_workspace', 'analysis_v5'))
import common5 as C                                    # noqa: E402
import ens_check                                       # noqa: E402
from usvsim import data                                # noqa: E402
from usvsim.submission import load                     # noqa: E402

SIM = load(os.path.join(ROOT, 'submission_v2'), name='sim_gate_v2')
REPORT = dict(S_proxy120=44.3743, S_win40_60=39.7477, S_position=26.2035, bias_straight=0.0491, bias_turnfast=-0.0080)
SELF_TOL = dict(S_proxy120=0.01, S_win40_60=0.01, S_position=0.01, bias_straight=0.0005, bias_turnfast=0.0005)
SCORES = ('S_proxy120', 'S_win40_60', 'S_position')
BIAS_TOL = 0.005
CMD_S = C.L.commands[:, 1::2, :]
ZB, _ = C.chan_err(C.R['plant|rel'], C.ST)


def params_of(path):
    with open(path) as f:
        return json.load(f)['params']


def rollout(rows_params):
    """rows_params: one params dict for all replays, or a list of 12 (oof: each row with its fold params)."""
    ps = rows_params if isinstance(rows_params, list) else [rows_params] * len(C.L)
    return np.array([data.replay_one(SIM.Sim(p), c) for p, c in zip(ps, C.L.commands)])


def scores(tr):
    z, _ = C.chan_err(tr, C.ST)
    e120 = (z.sum(2) + 600 * z[:, :, -100:].mean(2)) / 1200
    b120 = (ZB.sum(2) + 600 * ZB[:, :, -100:].mean(2)) / 1200
    win = slice(400, 600)
    return dict(S_proxy120=C.S_from(e120.mean(0), b120.mean(0)),
                S_win40_60=C.S_from(z[:, :, win].mean((0, 2)), ZB[:, :, win].mean((0, 2))),
                S_position=C.S_from(z[0].mean(-1), ZB[0].mean(-1)),
                S_released=C.S_from(z.mean((0, 2)), ZB.mean((0, 2))),
                S_win0_20=C.S_from(z[:, :, :200].mean((0, 2)), ZB[:, :, :200].mean((0, 2))),
                S_heading=C.S_from(z[1].mean(-1), ZB[1].mean(-1)))


def on_track(tr):
    """a7/a8 masks: on track (|dpsi| < 0.3, position error < 1 m, |r_ref| > 0.02); straight-fast, turn-fast."""
    dpsi = np.abs(np.angle(np.exp(1j * (tr[..., 2] - C.ST[..., 2]))))
    ok = (dpsi < 0.3) & (np.linalg.norm(tr[..., :2] - C.ST[..., :2], axis=-1) < 1.0) & (np.abs(C.ST[..., 5]) > 0.02)
    ad, u = np.abs(CMD_S[..., 1]), C.ST[..., 3]
    return ok & (ad < 0.1) & (u > 1.2), ok & (ad >= 0.5) & (u > 1)


def biases(tr, st, tu):
    dr = (tr[..., 5] - C.ST[..., 5]) * np.sign(C.ST[..., 5])
    return dict(bias_straight=float(dr[st].mean()), bias_turnfast=float(dr[tu].mean()))


def oof_traj(path):
    with open(path) as f:
        h = json.load(f)
    folds = h['loro']['folds'] if 'loro' in h else h['folds']
    by_name = {fo['held_out']: fo['params'] for fo in folds}
    return rollout([by_name[n] for n in C.L.names]), folds


def stability(p):
    s = ens_check.stab(SIM.Sim(p))
    return dict(worst='fail' if any(v['stable'] == 'fail' for v in s.values())
                else 'warn' if any(v['stable'] == 'warn' for v in s.values()) else 'ok',
                reverse_u_last10s=s['reverse']['u_last10s'], detail=s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cand', nargs='+', default=[])
    ap.add_argument('--base', default=os.path.join(ROOT, 'submission_diag_freea123H40', 'params.json'))
    ap.add_argument('--oof', nargs='*', default=[])
    ap.add_argument('--oof-base', default=None)
    ap.add_argument('--sim', default=None)
    a = ap.parse_args()
    global SIM
    if a.sim:
        SIM = load(a.sim, name='sim_gate7')

    tb = rollout(params_of(a.base))
    st, tu = on_track(tb)
    base = dict(scores(tb), **biases(tb, st, tu), n_straight=int(st.sum()), n_turnfast=int(tu.sum()),
                stability=stability(params_of(a.base)))
    self_check = {k: dict(recomputed=base[k], report=v, ok=bool(abs(base[k] - v) <= SELF_TOL[k]))
                  for k, v in REPORT.items()}
    if a.oof_base:
        base['oof'] = scores(oof_traj(a.oof_base)[0])
    lines = ['self-check (freeA recomputed vs REPORT): ' + '  '.join(
        '%s %.4f/%.4f %s' % (k, v['recomputed'], v['report'], 'ok' if v['ok'] else 'OFF') for k, v in self_check.items())]
    json.dump(dict(base=base, self_check=self_check), open(os.path.join(OUT, 'gate_base.json'), 'w'), indent=1)
    if not all(v['ok'] for v in self_check.values()):
        print(lines[0])
        sys.exit('self-check failed: environment drift, gate not evaluated')

    oof = dict(s.split('=', 1) for s in a.oof)
    head = '%-14s %10s %10s %10s %9s %9s %10s %10s %10s %7s %8s %s' % (
        'id', 'S_prx120', 'S_w40-60', 'S_pos', 'b_str', 'b_tfast', 'S_rel', 'S_w0-20', 'S_head', 'stab', 'rev_u', 'verdict')
    lines += ['base thresholds = freeA recomputed in this run; bias gate |b| <= |b_freeA| + %.3f' % BIAS_TOL, head]

    def row(name, r, verdict):
        return '%-14s %10.4f %10.4f %10.4f %+9.4f %+9.4f %10.4f %10.4f %10.4f %7s %8.3f %s' % (
            name, r['S_proxy120'], r['S_win40_60'], r['S_position'], r['bias_straight'], r['bias_turnfast'],
            r['S_released'], r['S_win0_20'], r['S_heading'], r['stability']['worst'],
            r['stability']['reverse_u_last10s'], verdict)
    lines.append(row('freeA(base)', base, '-'))
    if 'oof' in base:
        lines.append('%-14s oof %s' % ('freeA(base)', '  '.join('%s %.4f' % (k, base['oof'][k]) for k in SCORES)))
    for spec in a.cand:
        cid, path = spec.split('=', 1)
        p = params_of(path)
        tr = rollout(p)
        own_st, own_tu = on_track(tr)
        r = dict(scores(tr), **biases(tr, st, tu), stability=stability(p), path=path,
                 own_samples=dict(biases(tr, own_st, own_tu), n_straight=int(own_st.sum()), n_turnfast=int(own_tu.sum())))
        fail = [k for k in SCORES if not r[k] >= base[k]]
        fail += [k for k in ('bias_straight', 'bias_turnfast') if not abs(r[k]) <= abs(base[k]) + BIAS_TOL]
        if r['stability']['worst'] == 'fail':
            fail.append('stability')
        if cid in oof:
            otr, folds = oof_traj(oof[cid])
            r['oof'] = scores(otr)
            fail += ['oof_' + k for k in SCORES if not r['oof'][k] >= base['oof'][k]]
            r['oof_folds'] = [dict(held_out=fo['held_out'], status=fo['status'], nfev=fo['nfev']) for fo in folds]
        r['delta'] = {k: r[k] - base[k] for k in SCORES + ('bias_straight', 'bias_turnfast')}
        r['fail'] = fail
        r['verdict'] = 'PASS' if not fail else 'FAIL'
        json.dump(dict(r, base=base), open(os.path.join(OUT, 'gate_%s.json' % cid), 'w'), indent=1)
        lines.append(row(cid, r, r['verdict'] + ('' if not fail else ' (' + ', '.join(fail) + ')')))
        lines.append('%-14s delta %s' % ('', '  '.join('%s %+.4f' % (k, v) for k, v in r['delta'].items())))
        if 'oof' in r:
            lines.append('%-14s oof %s' % ('', '  '.join('%s %.4f' % (k, r['oof'][k]) for k in SCORES)))
    open(os.path.join(OUT, 'gate.txt'), 'a').write('\n'.join(lines) + '\n\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
