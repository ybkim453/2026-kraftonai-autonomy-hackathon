"""Checks of the v3 ensembles (submission_ens3, submission_bag12); writes to _workspace/v3/.

    python ens_check.py

1   regression: a one-member ensemble is byte-identical to the single model (12 replays, the
    command sequences repeated twice at every tick, a -0.0 reset and its first step)
2   mean consistency: ensemble output vs the mean of independent member rollouts; synthetic
    heading cases; smallest circular-mean resultant length over the replays
2b  interface: reuse after reset, non-zero initial state, step() returns the object in .s
2c  bag12 members against the holdout JSON folds
3   120 s stability per ensemble and per member (holdout.py stability() rules + constant commands)
6   per-replay E of every member and of the ensemble -> compare.txt
The kit commands (validate-submission, replay-eval, speed-check) are run outside this script.
"""
import hashlib
import json
import math
import os
import shutil

import numpy as np

from usvsim import data, metric, plant
from usvsim.submission import load

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, '_workspace', 'v3')
HOLDOUT = os.path.join(ROOT, '_workspace', 'v2', 'holdout_tied_krev_a123_H40_vel_-.json')
ENS = {k: os.path.join(ROOT, 'submission_' + k) for k in ('ens3', 'bag12')}
SINGLE = {'free_krev_a123_H40': 'submission_diag_freea123H40', 'tied_krev_a123_H40': 'submission_diag_a123H40',
          'tied_krev_a123_H60': 'submission_diag_a123H60'}
LSET = data.load('released')
CMD = LSET.commands
V_FAIL = (10.0, 4.0, 5.0)
V_WARN = (3.0, 1.2, 1.4)
CONST = {'forward': [1, 0, 0], 'reverse': [-1, 0, 0], 'turn_left': [1, math.pi / 2, 0],
         'turn_right': [1, -math.pi / 2, 0], 'bow_pos': [1, 0, 1], 'bow_neg': [1, 0, -1],
         'reverse_turn': [-1, math.pi / 2, 0]}
S0 = np.array([1, -2, 0.5, 0.3, -0.1, 0.2])


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def ticks(sim, cmds, s0=None):
    """Every 20 Hz state of one rollout from reset(s0 or zeros)."""
    sim.reset(np.zeros(6) if s0 is None else s0)
    return np.array([np.asarray(sim.step(c, metric.DT), float).copy() for c in cmds])


def member_paths(sub):
    with open(os.path.join(sub, 'params.json')) as f:
        return [os.path.join(sub, p) for p in json.load(f)['members']]


def single_dir(sub, member):
    """A one-member copy of an ensemble submission under _workspace/v3/single_<member>/."""
    name = os.path.splitext(os.path.basename(member))[0]
    d = os.path.join(OUT, 'single_' + name)
    os.makedirs(os.path.join(d, 'members'), exist_ok=True)
    for f in ('manifest.json', 'sim.py'):
        shutil.copyfile(os.path.join(sub, f), os.path.join(d, f))
    shutil.copyfile(member, os.path.join(d, 'members', os.path.basename(member)))
    with open(os.path.join(d, 'params.json'), 'w') as f:
        json.dump({'members': ['members/' + os.path.basename(member)]}, f)
    return d


def regression(ens_mod):
    out = {}
    pairs = [(os.path.join(ENS['ens3'], 'members', k + '.json'), load(os.path.join(ROOT, v)).make_sim)
             for k, v in SINGLE.items()]
    for k in (0, 11):
        p = ens_mod['bag12'].load_params(member_paths(ENS['bag12'])[k])
        pairs.append((member_paths(ENS['bag12'])[k], lambda p=p: ens_mod['bag12'].Sim(p)))
    for member, ref_make in pairs:
        one = load(single_dir(ENS['ens3'] if 'fold' not in member else ENS['bag12'], member))
        a, b = one.make_sim(None, 0), ref_make()
        r = dict(replay=same(np.array([data.replay_one(a, c) for c in CMD]),
                             np.array([data.replay_one(b, c) for c in CMD])),
                 repeat_120s=all(same(ticks(a, np.concatenate([c, c])), ticks(b, np.concatenate([c, c]))) for c in CMD))
        nz = np.array([-0.0] * 6)
        a.reset(nz.copy()), b.reset(nz.copy())
        r['negzero_reset'] = same(a.s, b.s) and bool(np.signbit(np.asarray(a.s)).all())
        r['negzero_step'] = same(np.asarray(a.step(CMD[0][0], metric.DT)).copy(), np.asarray(b.step(CMD[0][0], metric.DT)).copy())
        out[os.path.basename(member)] = r
    return out


def resultant(sim):
    psi = np.array([m.psi for m in sim.members])
    return float(abs(np.exp(1j * psi).sum()) / len(psi))


def consistency(key, mod):
    sim = mod.make_sim(None, 0)
    members = [mod.Sim(mod.load_params(p)) for p in member_paths(ENS[key])]
    ens = np.array([data.replay_one(sim, c) for c in CMD])
    each = np.array([[data.replay_one(m, c) for c in CMD] for m in members])        # (n, 12, 600, 6)
    ref = each.mean(0)
    psi = np.arctan2(np.sin(each[..., 2]).sum(0), np.cos(each[..., 2]).sum(0))
    lin = [0, 1, 3, 4, 5]
    rmin = 1.0
    for c in CMD:
        sim.reset(np.zeros(6))
        for cmd in c:
            sim.step(cmd, metric.DT)
            rmin = min(rmin, resultant(sim))
    spread = each.std(0).mean((0, 1))
    return dict(allclose_xyuvr=bool(np.allclose(ens[..., lin], ref[..., lin], rtol=0, atol=1e-9)),
                max_abs_xyuvr=float(np.abs(ens[..., lin] - ref[..., lin]).max()),
                heading_max_wrap_diff=float(np.abs(wrap(ens[..., 2] - psi)).max()),
                heading_ok=bool(np.abs(wrap(ens[..., 2] - psi)).max() <= 1e-9),
                min_resultant_20Hz=rmin, member_std_mean=dict(zip('x y psi u v r'.split(), spread.tolist())))


def synthetic(mod):
    sim = mod.make_sim(None, 0)                     # ens3, 3 members

    def avg(psis):
        for m, p in zip(sim.members, psis):
            m.psi = p
        return float(sim.average()[2])

    pi = math.pi
    out = {'[0,pi-0.01,pi-0.01]': avg([0, pi - 0.01, pi - 0.01]), '[0,pi+0.01,pi+0.01]': avg([0, pi + 0.01, pi + 0.01])}
    for k, ps in (('[0,pi-0.01,pi-0.01]', [0, pi - 0.01, pi - 0.01]), ('[0,pi+0.01,pi+0.01]', [0, pi + 0.01, pi + 0.01])):
        absolute = math.atan2(sum(map(math.sin, ps)), sum(map(math.cos, ps)))
        out[k + '_matches_absolute_mod_2pi'] = abs(float(wrap(out[k] - absolute))) <= 1e-12
    for k, ps in (('[0,pi,0]', [0, pi, 0]), ('[0,2pi/3,4pi/3]', [0, 2 * pi / 3, 4 * pi / 3])):
        v = avg(ps)
        out[k] = dict(psi=v, finite=math.isfinite(v),
                      resultant=abs(sum(complex(math.cos(p), math.sin(p)) for p in ps)) / 3)
    two = mod.Ensemble(sim.members[:2])               # 2 members: the [0, pi] cancellation
    two.members[0].psi, two.members[1].psi = 0.0, pi
    v = float(two.average()[2])
    out['[0,pi]_n2'] = dict(psi=v, finite=math.isfinite(v), resultant=abs(complex(1, 0) + complex(math.cos(pi), math.sin(pi))) / 2)
    base = [0.3, 0.5, -0.2]
    b = avg(base)
    shifts = []
    for k in (-2, -1, 1, 3):
        shifts.append(abs(avg([base[0], base[1] + 2 * pi * k, base[2] - 2 * pi * k]) - b) <= 1e-9)
    out['shift_members_1_2_by_2pi_k_invariant'] = all(shifts)
    s2 = avg([base[0] + 2 * pi, base[1], base[2]])
    out['shift_member0_by_2pi'] = dict(diff=s2 - b, wrapped_equal=abs(float(wrap(s2 - b))) <= 1e-9)
    return out


def contract(mod):
    sim = mod.make_sim(None, 0)
    reused = np.array([data.replay_one(sim, c) for c in CMD])
    fresh = np.array([data.replay_one(mod.make_sim(None, 0), c) for c in CMD])
    sim.reset(S0)
    s_after = np.asarray(sim.s).copy()
    a = ticks(sim, CMD[3], S0)
    b = ticks(mod.make_sim(None, 0), CMD[3], S0)
    obj_ok = True
    sim.reset(np.zeros(6))
    for c in CMD:
        sim.reset(np.zeros(6))
        for cmd in c:
            ret = sim.step(cmd, metric.DT)
            obj_ok = obj_ok and ret is sim.s and sim.s.shape == (6,) and sim.s.dtype == np.float64
    return dict(reuse_after_reset_bytes=same(reused, fresh), nonzero_reset_allclose=bool(np.allclose(s_after, S0, rtol=0, atol=1e-12)),
                nonzero_traj_bytes=same(a, b), step_returns_s_float64_6=bool(obj_ok))


def extraction():
    with open(HOLDOUT, 'rb') as f:
        raw = f.read()
    folds = json.loads(raw)['loro']['folds']
    paths = member_paths(ENS['bag12'])
    ok = len(paths) == len(folds) == 12
    for k, (p, fold) in enumerate(zip(paths, folds)):
        with open(p) as f:
            m = json.load(f)
        ok = ok and os.path.basename(p) == 'fold%02d_%s.json' % (k, fold['held_out']) and m['held_out'] == fold['held_out'] \
            and len(m['params']) == 20 and m['params'] == fold['params']
    return dict(ok=bool(ok), holdout_sha256=hashlib.sha256(raw).hexdigest())


def stab(sim, n_members=None):
    """holdout.py stability() over the command sequences, plus 120 s constant commands."""
    rows = {}
    finite, vmax = True, np.zeros(3)
    for c in CMD:
        tr = ticks(sim, np.concatenate([c, c]))
        finite = finite and bool(np.isfinite(tr).all())
        with np.errstate(invalid='ignore'):
            vmax = np.maximum(vmax, np.nanmax(np.abs(tr[:, 3:6]), 0))
    rows['replays_x2'] = (finite, vmax)
    for k, cmd in CONST.items():
        tr = ticks(sim, np.tile(np.array(cmd, float), (2400, 1)))
        with np.errstate(invalid='ignore'):
            rows[k] = (bool(np.isfinite(tr).all()), np.nanmax(np.abs(tr[:, 3:6]), 0), float(tr[-200:, 3].mean()))
    out = {}
    for k, r in rows.items():
        f, vm = r[0], r[1]
        st = 'fail' if not f or (vm > V_FAIL).any() else 'warn' if (vm > V_WARN).any() else 'ok'
        out[k] = dict(finite=f, max_u=float(vm[0]), max_v=float(vm[1]), max_r=float(vm[2]), stable=st)
        if len(r) == 3:
            out[k]['u_last10s'] = r[2]
    return out


def stability(ens_mod):
    res = {}
    for key, mod in ens_mod.items():
        res[key] = stab(mod.make_sim(None, 0))
        for p in member_paths(ENS[key]):
            res[key + '/' + os.path.basename(p)] = stab(mod.Sim(mod.load_params(p)))
    return res


def compare(ens_mod):
    base = metric.error(data.replay(plant, LSET), LSET.states)

    def score(e):
        sk = {g: metric.skill(float(e[LSET.rows(g)].mean()), float(base[LSET.rows(g)].mean())) for g in LSET.scoring_groups()}
        return metric.s_sim(sk)

    lines = []
    for key, mod in ens_mod.items():
        rows = [(os.path.splitext(os.path.basename(p))[0], metric.error(np.array([data.replay_one(mod.Sim(mod.load_params(p)), c) for c in CMD]), LSET.states))
                for p in member_paths(ENS[key])]
        rows.append(('ENSEMBLE_' + key, metric.error(data.replay(mod, LSET), LSET.states)))
        lines.append('%-32s ' % key + ' '.join('%9s' % n[:9] for n in LSET.names) + '    E_mean   S_sim')
        for name, e in rows:
            lines.append('%-32s ' % name + ' '.join('%9.4f' % x for x in e) + '  %8.4f  %6.2f' % (e.mean(), score(e)))
        lines.append('')
    return '\n'.join(lines)


def main():
    os.makedirs(OUT, exist_ok=True)
    ens_mod = {k: load(v) for k, v in ENS.items()}
    check = dict(regression=regression(ens_mod),
                 consistency={k: consistency(k, m) for k, m in ens_mod.items()},
                 synthetic_heading=synthetic(ens_mod['ens3']),
                 contract={k: contract(m) for k, m in ens_mod.items()},
                 extraction=extraction())
    with open(os.path.join(OUT, 'check.json'), 'w') as f:
        json.dump(check, f, indent=2)
    print(json.dumps(check, indent=2))
    st = stability(ens_mod)
    with open(os.path.join(OUT, 'stability.json'), 'w') as f:
        json.dump(st, f, indent=2)
    for k, v in st.items():
        print('%-40s ' % k + ' '.join('%s:%s(%.2f,%.2f,%.2f%s)' % (c, r['stable'], r['max_u'], r['max_v'], r['max_r'],
                                                                  ',u10=%.2f' % r['u_last10s'] if 'u_last10s' in r else '')
                                         for c, r in v.items()))
    table = compare(ens_mod)
    with open(os.path.join(OUT, 'compare.txt'), 'w') as f:
        f.write(table + '\n')
    print(table)


if __name__ == '__main__':
    main()
