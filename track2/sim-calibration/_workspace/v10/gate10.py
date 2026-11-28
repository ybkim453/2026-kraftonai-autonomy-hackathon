"""GATE_V10 (analysis_v9/GATE_V10_PREREG.md): the 9 pre-registered items, judged mechanically on fits10.json and
submission_v10_s3/ (design.md v10 core logic 4). Metrics = _workspace/v7/gate7.py with its SIM set to sim10.py.

    python _workspace/v10/gate10.py
Writes gate10.txt (overwritten) and gate10.json. Last line: GATE_V10 VERDICT: PASS (9/9) | FAIL (<items>).
"""
import hashlib
import json
import math
import os
import subprocess
import sys

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(OUT, '..', '..'))
A9 = os.path.join(ROOT, '_workspace', 'analysis_v9')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, '_workspace', 'v7'))
sys.path.insert(0, OUT)
sys.path.append(A9)
import fit as F                                        # noqa: E402
import gate7 as G                                      # noqa: E402
import folds10 as D                                    # noqa: E402
import xsim                                            # noqa: E402
import ens_check                                       # noqa: E402
from usvsim import data, metric                        # noqa: E402
from usvsim.submission import load                     # noqa: E402

PREREG = os.path.join(A9, 'GATE_V10_PREREG.md')
PREREG_SHA = '628036ac450853dfb8dd6836071e6e86511e2ac3e26c8e72cde8f2ac2322382c'
SIM10 = os.path.join(OUT, 'sim10.py')
SUB = os.path.join(ROOT, 'submission_v10_s3')
FREEA = os.path.join(ROOT, 'submission_diag_freea123H40')
FREEA_REFIT = os.path.join(OUT, 'checks', 'before', 'fit_free.json')
V5_OOF = os.path.join(ROOT, '_workspace', 'v5', 'holdout_free_krev_a123_H40_vel_-.json')
PY = sys.executable
SEED = 20261028
DT = metric.DT
TICKS = 2400
TOL1 = 1e-9
OOF_TOL = 0.01
LIM = dict(u=3.0, v=1.2, r=1.4, u_rev=1.9)
PRELIM = dict(seed=dict(freeA=(39.67, 34.27), S3=(59.10, 53.84)),
              logo=dict(freeA=(42.77, 39.40, 24.08, 45.98), S3=(57.66, 52.68, 31.26, 62.78)),
              loro=dict(S3=(61.03, 56.67, 33.64)))

G.SIM = load(SIM10, name='sim10_gate')
F.use_sim(SIM10)
NAMES = D.NAMES
lines = []
res = {}


def say(s=''):
    lines.append(s)
    print(s, flush=True)


def finish(code):
    open(os.path.join(OUT, 'gate10.txt'), 'w').write('\n'.join(lines) + '\n')
    with open(os.path.join(OUT, 'gate10.json'), 'w') as f:
        json.dump(res, f, indent=1, default=float)
    sys.exit(code)


def params_of(path):
    with open(path) as f:
        return json.load(f)['params']


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def oof(fits, cand, scheme, pick=None):
    """Per-row params from the folds that hold the row out (exactly one per row, else exit)."""
    fo = [f for f in fits if f['cand'] == cand and f['scheme'] == scheme]
    ps = []
    for n in NAMES:
        hit = [f for f in fo if n in f['held_out']]
        if len(hit) != 1:
            say('OOF assembly: %s %s row %s held out by %d folds' % (cand, scheme, n, len(hit)))
            say('GATE NOT EVALUATED')
            finish(1)
        ps.append(hit[0]['params'])
    return ps


def fmt(s, keys=('S_proxy120', 'S_win40_60', 'S_position', 'S_released')):
    return ' '.join('%s %.2f' % (k, s[k]) for k in keys)


def group_skill(tr):
    z, _ = G.C.chan_err(tr, G.C.ST)
    e120 = ((z.sum(2) + 600 * z[:, :, -100:].mean(2)) / 1200).mean(0)
    b120 = ((G.ZB.sum(2) + 600 * G.ZB[:, :, -100:].mean(2)) / 1200).mean(0)
    return {g: 100 * float(np.clip(1 - e120[G.C.L.rows(g)].mean() / b120[G.C.L.rows(g)].mean(), 0, 1))
            for g in G.C.GROUPS}


def square(P, n=TICKS):
    t = np.arange(n) * DT
    return np.where(np.mod(t, P) < P / 2, 1.0, -1.0)


def scenarios():
    rng = np.random.default_rng(SEED)
    sc = []
    for T in (1.0, 0.5, 0.1, 0.05, -0.5):
        for d, B in ((0.0, 0.0), (0.3, 0.0), (-1.0, 0.5), (1.4, -1.0)):
            sc.append(('constant', np.tile([T, d, B], (TICKS, 1))))
    one, zero = np.ones(TICKS), np.zeros(TICKS)
    for P in (2, 5, 10, 20, 40):
        s = square(P)
        for c in (np.stack([0.8 * s, zero, zero], 1), np.stack([0.8 * one, 0.6 * s, zero], 1),
                  np.stack([0.8 * one, zero, s], 1), np.stack([s, 1.4 * s, -s], 1)):
            sc.append(('reversal', c))
    for amp in (0.03, 0.06, 0.09, 0.12):
        for P in (0.5, 1, 2, 4, 8):
            s = amp * square(P)
            sc.append(('micro', np.stack([s, s, s], 1)))
    for _ in range(20):
        c = np.empty((TICKS, 3))
        k = 0
        while k < TICKS:
            m = int(round(rng.uniform(0.5, 8) / DT))
            c[k:k + m] = [rng.uniform(-1, 1), rng.uniform(-math.pi / 2, math.pi / 2), rng.uniform(-1, 1)]
            k += m
        sc.append(('random', c))
    for _ in range(20):
        sc.append(('reverse', np.tile([rng.uniform(-1, -0.3), rng.uniform(-0.6, 0.6), rng.uniform(-0.5, 0.5)],
                                      (TICKS, 1))))
    return sc


def inner_cost(p, i):
    W = np.array([(i, j) for j in range(0, 579, 10)])
    meas = np.stack([F.ST[W[:, 0], W[:, 1] + 1 + k, 3:6] for k in range(20)], 1)
    r = (F.windows(p, W, F.actuators(p, F.CMD), F.ST, 40) - meas) / F.SIG_VEL
    return float((r ** 2).sum())


def main():
    with open(os.path.join(OUT, 'fits10.json')) as f:
        fits = json.load(f)['fits']
    p_sub = params_of(os.path.join(SUB, 'params.json'))
    p_fa = params_of(os.path.join(FREEA, 'params.json'))
    full = {f['cand']: f['params'] for f in fits if f['scheme'] == 'full'}

    # self-checks
    say('== self-checks')
    sc = {}
    sha = hashlib.sha256(open(PREREG, 'rb').read()).hexdigest()
    sc['a_prereg_sha256'] = sha == PREREG_SHA
    say('(a) PREREG sha256 %s %s' % (sha, 'ok' if sc['a_prereg_sha256'] else 'MISMATCH'))
    tb = G.rollout(p_fa)
    st_mask, tu_mask = G.on_track(tb)
    base = dict(G.scores(tb), **G.biases(tb, st_mask, tu_mask))
    sc['b_freeA_report'] = all(abs(base[k] - v) <= G.SELF_TOL[k] for k, v in G.REPORT.items())
    say('(b) freeA in-sample vs gate7 REPORT: ' + '  '.join('%s %.4f/%.4f' % (k, base[k], v) for k, v in G.REPORT.items())
        + ' ' + ('ok' if sc['b_freeA_report'] else 'OFF'))
    sc['c_S3_full_eq_submission'] = full.get('S3') == p_sub
    say('(c) fits10 S3 full params == submission params.json: %s' % sc['c_S3_full_eq_submission'])
    fa_full = full.get('freeA', {})
    p_ref = params_of(FREEA_REFIT)
    sc['d_freeA_full_eq_refit'] = fa_full == p_ref
    rel = max(abs(fa_full[k] - p_ref[k]) / abs(p_ref[k]) for k in p_ref) if set(p_ref) <= set(fa_full) else float('nan')
    say('(d) fits10 freeA full params == before/fit_free.json (pre-change fit.py refit): %s (max rel diff %.3g)'
        % (sc['d_freeA_full_eq_refit'], rel))
    s_loro_fa = G.scores(G.rollout(oof(fits, 'freeA', 'loro')))
    s_v5 = G.scores(G.oof_traj(V5_OOF)[0])
    sc['e_freeA_loro_eq_v5'] = all(abs(s_loro_fa[k] - s_v5[k]) <= OOF_TOL for k in G.SCORES)
    say('(e) freeA LORO OOF vs v5 holdout: ' + '  '.join('%s %.4f/%.4f' % (k, s_loro_fa[k], s_v5[k]) for k in G.SCORES)
        + ' ' + ('ok' if sc['e_freeA_loro_eq_v5'] else 'OFF'))
    try:
        D.check_folds([{k: f[k] for k in ('cand', 'scheme', 'outer_group', 'train', 'held_out')} for f in fits])
        sc['f_fold_integrity'] = True
        say('(f) fold integrity ok (%d fits)' % len(fits))
    except AssertionError as e:
        sc['f_fold_integrity'] = False
        say('(f) fold integrity FAILED: %s' % (e,))
    res['self_check'] = sc
    if not all(sc.values()):
        say('GATE NOT EVALUATED (self-check failed: %s)' % ', '.join(k for k, v in sc.items() if not v))
        finish(1)

    items = {}

    def verdict(n, name, ok, text):
        items[n] = bool(ok)
        say('G%d %s: %s %s' % (n, name, text, 'PASS' if ok else 'FAIL'))

    say('== items')
    # 1 reproduction
    sub = load(SUB, name='sim_v10_sub')
    fa_mod = load(FREEA, name='sim_freeA_gate10')
    a = np.array([data.replay_one(sub.Sim(p_sub), c) for c in F.CMD])
    b = np.array([data.replay_one(xsim.Sim(p_sub), c) for c in F.CMD])
    d10 = float(np.abs(a - b).max())
    ta = np.array([ens_check.ticks(sub.Sim(p_sub), c) for c in F.CMD])
    tx = np.array([ens_check.ticks(xsim.Sim(p_sub), c) for c in F.CMD])
    d20 = float(np.abs(ta - tx).max())
    ref = np.array([data.replay_one(fa_mod.Sim(p_fa), c) for c in F.CMD])
    neutral = {}
    for tag, p in (('no new keys', dict(p_fa)), ('0.0', dict(p_fa, **{k: 0.0 for k in sub.NEW_KEYS})),
                   ('-0.0', dict(p_fa, **{k: -0.0 for k in sub.NEW_KEYS}))):
        neutral[tag] = same(np.array([data.replay_one(sub.Sim(p), c) for c in F.CMD]), ref)
    res['G1'] = dict(max_diff_10hz=d10, max_diff_20hz=d20, neutral_bytes=neutral)
    verdict(1, 'reproduction', d10 <= TOL1 and all(neutral.values()),
            'submission sim.py vs A9 xsim max|diff| %.3e vs <= %g; freeA params bytes identical %s (info 20 Hz %.3e)'
            % (d10, TOL1, neutral, d20))

    # 2 LORO
    tr_loro = {c: G.rollout(oof(fits, c, 'loro')) for c in ('freeA', 'S3')}
    s2 = {c: G.scores(t) for c, t in tr_loro.items()}
    th2 = dict(S_proxy120=6, S_win40_60=8, S_position=3)
    res['G2'] = s2
    verdict(2, 'LORO', all(s2['S3'][k] >= s2['freeA'][k] + d for k, d in th2.items()),
            ' '.join('%s %.2f vs %.2f+%d' % (k, s2['S3'][k], s2['freeA'][k], d) for k, d in th2.items()))

    # 3 LOGO
    tr_logo = {c: G.rollout(oof(fits, c, 'logo')) for c in D.CANDS}
    s3 = {c: G.scores(t) for c, t in tr_logo.items()}
    th3 = dict(S_proxy120=5, S_win40_60=5, S_position=2, S_released=5)
    res['G3'] = s3
    verdict(3, 'LOGO', all(s3['S3'][k] >= s3['freeA'][k] + d for k, d in th3.items()),
            ' '.join('%s %.2f vs %.2f+%d' % (k, s3['S3'][k], s3['freeA'][k], d) for k, d in th3.items()))

    # 4 seed
    s4 = {c: G.scores(G.rollout(oof(fits, c, 'seed'))) for c in ('freeA', 'S3')}
    th4 = dict(S_proxy120=5, S_win40_60=5)
    res['G4'] = s4
    verdict(4, 'seed', all(s4['S3'][k] >= s4['freeA'][k] + d for k, d in th4.items()),
            ' '.join('%s %.2f vs %.2f+%d' % (k, s4['S3'][k], s4['freeA'][k], d) for k, d in th4.items()))

    # 5 local loss
    gs = {c: group_skill(tr_logo[c]) for c in ('freeA', 'S3')}
    drop = {g: gs['S3'][g] - gs['freeA'][g] for g in gs['S3']}
    e_fa, e_s3 = metric.error(tr_loro['freeA'], F.ST), metric.error(tr_loro['S3'], F.ST)
    ratio = e_s3 / e_fa - 1
    over = [NAMES[i] for i in range(len(NAMES)) if ratio[i] > 0.10]
    ok5a = all(v >= -3 for v in drop.values())
    ok5b = len(over) <= 1 and float(ratio.max()) <= 0.20
    res['G5'] = dict(group_skill=gs, group_delta=drop, E_freeA=e_fa.tolist(), E_S3=e_s3.tolist(),
                     ratio=ratio.tolist(), over_10pct=over)
    verdict(5, 'local loss', ok5a and ok5b,
            '(a) LOGO group S_proxy120 delta min %.2f vs >= -3 [%s]; (b) LORO E ratio-1 max %+.3f (%s) vs <= 0.20, '
            '>0.10: %d %s vs <= 1' % (min(drop.values()), ' '.join('%s %+.2f' % kv for kv in drop.items()),
                                      float(ratio.max()), NAMES[int(ratio.argmax())], len(over), over))
    say('    LORO E per replay (freeA/S3/ratio-1): ' + ' '.join(
        '%s %.3f/%.3f/%+.3f' % (NAMES[i], e_fa[i], e_s3[i], ratio[i]) for i in range(len(NAMES))))

    # 6 nested
    order = list(D.CANDS)
    nfree = {c: F.n_free(v) for c, v in D.CANDS.items()}
    pick, costs = {}, {}
    for g in D.GROUPS:
        costs[g] = {}
        for c in order:
            fo = [f for f in fits if f['cand'] == c and f['scheme'] == 'inner' and f['outer_group'] == g]
            costs[g][c] = sum(inner_cost(f['params'], NAMES.index(f['held_out'][0])) for f in fo)
        pick[g] = min(order, key=lambda c: (costs[g][c], nfree[c], order.index(c)))
    logo = {c: {f['outer_group']: f['params'] for f in fits if f['cand'] == c and f['scheme'] == 'logo'} for c in order}
    ps = [logo[pick[F.LSET.groups[i]]][F.LSET.groups[i]] for i in range(len(NAMES))]
    s6 = G.scores(G.rollout(ps))
    res['G6'] = dict(pick=pick, inner_costs=costs, scores=s6)
    verdict(6, 'nested', s6['S_proxy120'] >= s3['freeA']['S_proxy120'] + 5,
            'S_proxy120 %.2f vs %.2f+5 (picks %s)' % (s6['S_proxy120'], s3['freeA']['S_proxy120'],
                                                     ' '.join('%s:%s' % kv for kv in pick.items())))
    for g in D.GROUPS:
        say('    inner cost %-12s ' % g + ' '.join('%s %.1f' % (c, costs[g][c]) for c in order))

    # 7 bias
    ts = G.rollout(p_sub)
    bs = G.biases(ts, st_mask, tu_mask)
    ok7 = all(abs(bs[k]) <= abs(base[k]) + G.BIAS_TOL for k in ('bias_straight', 'bias_turnfast'))
    res['G7'] = dict(S3=bs, freeA={k: base[k] for k in ('bias_straight', 'bias_turnfast')})
    verdict(7, 'bias', ok7, ' '.join('|%s| %.4f vs %.4f+%.3f' % (k, abs(bs[k]), abs(base[k]), G.BIAS_TOL)
                                     for k in ('bias_straight', 'bias_turnfast')))

    # 8 stability
    sim = sub.make_sim(None, 0)
    nonfinite, mx, mx_rev = 0, np.zeros(3), 0.0
    for kind, cmds in scenarios():
        sim.reset(np.zeros(6))
        for c in cmds:
            sim.step(c, DT)
            s = np.asarray(sim.s, float)
            if not np.isfinite(s).all():
                nonfinite += 1
                continue
            a3 = np.abs(s[3:6])
            mx = np.maximum(mx, a3)
            if kind == 'reverse':
                mx_rev = max(mx_rev, float(a3[0]))
    ok8 = nonfinite == 0 and mx[0] <= LIM['u'] and mx[1] <= LIM['v'] and mx[2] <= LIM['r'] and mx_rev <= LIM['u_rev']
    res['G8'] = dict(nonfinite_steps=nonfinite, max_u=float(mx[0]), max_v=float(mx[1]), max_r=float(mx[2]),
                     max_u_reverse=mx_rev)
    verdict(8, 'stability', ok8, 'non-finite steps %d vs 0; max|u| %.3f vs 3; max|v| %.3f vs 1.2; max|r| %.3f vs 1.4; '
            'reverse max|u| %.3f vs 1.9 (100 scenarios x %d steps)' % (nonfinite, mx[0], mx[1], mx[2], mx_rev, TICKS))

    # 9 kit
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    kv = subprocess.run([PY, '-m', 'usvsim', 'validate-submission', SUB], cwd=ROOT, env=env, capture_output=True, text=True)
    ks = subprocess.run([PY, '-m', 'usvsim', 'speed-check', SUB], cwd=ROOT, env=env, capture_output=True, text=True)
    vout, sout = kv.stdout + kv.stderr, ks.stdout + ks.stderr
    ok9 = kv.returncode == 0 and 'accepted' in vout and ks.returncode == 0
    res['G9'] = dict(validate_exit=kv.returncode, validate_out=vout, speed_exit=ks.returncode, speed_out=sout)
    verdict(9, 'kit', ok9, 'validate-submission exit %d accepted %s; speed-check exit %d'
            % (kv.returncode, 'accepted' in vout, ks.returncode))
    for s in (vout + sout).strip().splitlines():
        say('    | ' + s)

    # reference output (not judged)
    say('== reference (not judged)')
    for c in ('S1', 'S2'):
        say('LOGO %s: %s' % (c, fmt(s3[c])))
    for c in ('freeA', 'S3'):
        say('LORO %s: %s | LOGO %s | seed %s' % (c, fmt(s2[c]), fmt(s3[c]), fmt(s4[c], ('S_proxy120', 'S_win40_60'))))
    say('nested: %s' % fmt(s6))
    for scheme in ('full', 'loro', 'logo', 'seed', 'inner'):
        fo = [f['params'] for f in fits if f['cand'] == 'S3' and f['scheme'] == scheme]
        say('S3 coefficients %-5s (%2d fits): ' % (scheme, len(fo)) + ' '.join(
            '%s %.4g..%.4g' % (k, min(p[k] for p in fo), max(p[k] for p in fo))
            for k in ('bl_d', 'dz_T', 'dz_B', 'X_dd', 'Y_uv', 'm_ay')))
    say('A9 preliminary (xmodel pipeline) minus this run: seed freeA %s S3 %s; LOGO freeA %s S3 %s; LORO S3 %s' % (
        ' '.join('%+.2f' % (s4['freeA'][k] - v) for k, v in zip(('S_proxy120', 'S_win40_60'), PRELIM['seed']['freeA'])),
        ' '.join('%+.2f' % (s4['S3'][k] - v) for k, v in zip(('S_proxy120', 'S_win40_60'), PRELIM['seed']['S3'])),
        ' '.join('%+.2f' % (s3['freeA'][k] - v) for k, v in zip(('S_proxy120', 'S_win40_60', 'S_position', 'S_released'),
                                                             PRELIM['logo']['freeA'])),
        ' '.join('%+.2f' % (s3['S3'][k] - v) for k, v in zip(('S_proxy120', 'S_win40_60', 'S_position', 'S_released'),
                                                          PRELIM['logo']['S3'])),
        ' '.join('%+.2f' % (s2['S3'][k] - v) for k, v in zip(G.SCORES, PRELIM['loro']['S3']))))
    st = ens_check.stab(sub.make_sim(None, 0))
    res['stab'] = st
    say('ens_check.stab (submission): ' + ' '.join('%s %s' % (k, v['stable']) for k, v in st.items()))
    say('LB target 43.45: not decidable locally')

    failed = [n for n in range(1, 10) if not items[n]]
    res['items'] = items
    say('GATE_V10 VERDICT: ' + ('PASS (9/9)' if not failed else 'FAIL (%s)' % ', '.join('G%d' % n for n in failed)))
    finish(1 if failed else 0)


if __name__ == '__main__':
    main()
