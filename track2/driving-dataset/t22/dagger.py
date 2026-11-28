"""Entry point 3 (design DAgger-1): the v3 policy drives, a shadow expert labels every decision, and a state rule hands
control to the expert for K decisions. `diag`: the pure policy (no handover) with traces and the threshold tables;
`rollout`: the handover pool; `assemble`: the reused v3 episodes plus a selection from the pool."""
import argparse
import hashlib
import itertools
import json
import os
import shutil
import time
from collections import Counter
from multiprocessing import get_context

import numpy as np
from usvsim.guide import closedloop as C, dataset as F, validate as V
from usvsim.guide.dataset import ACTION_HI, ACTION_LO

from . import config, episode, scenarios
from .expert import Expert, Gains

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_CONFIG = os.path.join(ROOT, 'configs', 'base.json')
FINAL_BASE = 20000
GRID = dict(e_long_hi=[1.0, 1.5, 2.0], e_long_lo=[-4.0, -6.0, -8.0], e_lat=[3.0, 4.0, 5.0], unseen=[1, 2, 3],
            da=[(0.3, 2), (0.3, 3), (0.5, 2), (0.5, 3)])
LEAD_MIN, LEAD_FRAC, OCC_MAX, OCC_RELAXED = 4, 0.8, 0.15, 0.20


class Handover:
    """On danger the expert drives exactly K decisions, K more while the danger lasts (at most extend_max * K in
    all), then `cooldown` decisions without a handover."""

    def __init__(self, K, extend_max, cooldown):
        self.K, self.extend_max, self.cooldown = K, extend_max, cooldown
        self.remaining = self.extended = self.cool = 0

    def step(self, danger):
        if self.remaining > 0:
            self.remaining -= 1
            if self.remaining == 0:
                if danger and self.extended < (self.extend_max - 1) * self.K:
                    self.remaining = self.K
                    self.extended += self.K
                    return 'expert', 'extend'
                self.cool = self.cooldown
                self.extended = 0
                return 'expert', 'end'
            return 'expert', None
        if self.cool > 0:
            self.cool -= 1
            return 'policy', None
        if danger:
            self.remaining = self.K - 1
            return 'expert', 'start'
        return 'policy', None


class Shadow:
    """Observation-only wrapper for run_episode: the policy (or, in a handover, the expert) drives; the expert runs
    alongside on every decision with its integrator carried through the episode and its previous azimuth synced to
    the applied one, and its output is the label."""
    privileged = False

    def __init__(self, env, policy, expert, rules, K=8, extend_max=3, cooldown=2, force=None):
        self.env, self.policy, self.expert, self.rules, self.force = env, policy, expert, rules, force
        expert.bind(env)
        self.machine = Handover(K, extend_max, cooldown)
        self.labels, self.a_pol, self.a_exec, self.who, self.da = [], [], [], [], []
        self.err, self.es, self.en, self.visible, self.lost_for, self.d = [], [], [], [], [], []
        self.handovers, self.n_extended, self.da_run = [], 0, 0

    def danger(self, e, lf, da):
        r = self.rules
        self.da_run = self.da_run + 1 if r['da'] is not None and np.abs(da).max() > r['da'] else 0
        on = (('e_long_hi', r['e_long_hi'] is not None and e[0] > r['e_long_hi']),
              ('e_long_lo', r['e_long_lo'] is not None and e[0] < r['e_long_lo']),
              ('e_lat', r['e_lat'] is not None and abs(e[1]) > r['e_lat']),
              ('unseen', r['unseen'] is not None and lf >= r['unseen']),
              ('da', r['da'] is not None and self.da_run >= r['da_n']))
        return '+'.join(name for name, x in on if x)

    def act(self, obs):
        env = self.env
        k, tick, s, act = env.k, env.tick, env.vessel.s.copy(), env.vessel.act.copy()
        e = env.error()
        vis = bool(env.guide_in_frame())
        lf = int(env.lost_for)
        es, en = env.track.errors(tick, env.d, s[:2])
        self.expert.prev_delta = float(act[1])
        a_exp = self.expert.act(tick, s, act)
        a_pol = np.asarray(self.policy.act(obs), np.float32)
        da = (a_pol - a_exp) / ACTION_HI
        reason = self.danger(e, lf, da)
        if self.force:
            who = self.force
        else:
            who, event = self.machine.step(bool(reason))
            if event == 'start':
                self.handovers.append(dict(k=k, reason=reason, length=None, recovered=None))
            elif event == 'extend':
                self.n_extended += 1
            elif event == 'end':
                h = self.handovers[-1]
                h['length'], h['recovered'] = k - h['k'] + 1, not reason
        a = a_exp if who == 'expert' else a_pol
        self.labels.append(a_exp)
        self.a_pol.append(a_pol)
        self.a_exec.append(a)
        self.who.append(who)
        self.da.append(da)
        self.err.append(e)
        self.es.append(es)
        self.en.append(en)
        self.visible.append(vis)
        self.lost_for.append(lf)
        self.d.append(env.d)
        return a

    def finish(self):
        """A handover still running when the episode ends: its length so far, recovery unknown."""
        if self.handovers and self.handovers[-1]['length'] is None:
            self.handovers[-1]['length'] = self.env.k - self.handovers[-1]['k']

    def trace(self):
        return dict(a_pol=np.array(self.a_pol, np.float32), a_exp=np.array(self.labels, np.float32),
                    da=np.array(self.da, np.float32), err=np.array(self.err, np.float32),
                    es=np.array(self.es, np.float32), en=np.array(self.en, np.float32),
                    visible=np.array(self.visible, bool), lost_for=np.array(self.lost_for, np.int32),
                    d=np.array(self.d, np.float32), who=np.array(self.who), a_exec=np.array(self.a_exec, np.float32))

    def summary(self):
        dm = np.abs(np.array(self.da)).max(1)
        n_exp = sum(w == 'expert' for w in self.who)
        return dict(n_policy=len(self.who) - n_exp, n_expert=n_exp, handovers=self.handovers,
                    n_extended=self.n_extended, handover_frac=n_exp / len(self.who),
                    recovered=[h['recovered'] for h in self.handovers], da_max=float(dm.max()),
                    da_mean=float(dm.mean()), da_p95=float(np.percentile(dm, 95)))


# ------------------------------------------------------------------ workers

_P = {}


def _init(cfg, eval_cfg):
    import torch
    torch.set_num_threads(1)
    from usvsim.guide import learner as L
    _P.update(cfg=cfg, eval_cfg=eval_cfg,
              pol=[L.load_policy(os.path.join(ROOT, p), device='cpu') for p in cfg['dagger']['policies']])


def _run(args):
    spec, pi, final, force, record = args
    cfg = _P['eval_cfg'] if final else _P['cfg']
    env = episode.build(spec, cfg, plant_kind='sim21', alpha=0.0) if final else episode.build(spec, cfg)
    dg = _P['cfg']['dagger']
    sh = Shadow(env, _P['pol'][pi], Expert(Gains(**cfg['gains'])), dg['rules'], dg['K'], dg['extend_max'],
                dg['cooldown'], force)
    r = C.run_episode(env, sh, record=record)
    sh.finish()
    info = dict(index=spec.index, block=spec.block, family=spec.family, start_kind=spec.start_kind,
                d_target=spec.d_target, seed=spec.seed, policy_seed=pi, done=r['done'], steps=int(r['steps']),
                score=float(r['score']), **sh.summary())
    if not record:
        return info, sh.trace(), None
    r['records']['action'] = np.stack(sh.labels)
    records, meta = episode.cut(r, np.array(env.q), np.array(env.es), np.array(env.en), np.array(sh.visible),
                                spec, cfg, plant_params=env.plant_params, n_bodies=len(env.bodies))
    meta.update(info, source='dagger1')
    return meta, sh.trace(), records


def _pool(cfg, runs, workers):
    ctx = get_context('spawn')
    t0 = time.time()
    with ctx.Pool(workers, initializer=_init, initargs=(cfg, config.load(EVAL_CONFIG))) as pool:
        out = list(pool.imap_unordered(_run, runs))
    secs = time.time() - t0
    out.sort(key=lambda x: (x[0]['policy_seed'], x[0]['index']) if runs[0][2] else x[0]['index'])
    n_dec = sum(x[0]['steps'] for x in out)
    busy = min(workers, len(runs))
    print(f'{len(out)} episodes, {n_dec} decisions, {secs:.0f} s, {busy} busy workers: '
          f'{secs * busy / n_dec:.3f} worker-s per decision')
    return out, dict(seconds=secs, workers=workers, decisions=n_dec, worker_s_per_decision=secs * busy / n_dec)


def _limit(specs, n):
    """The first round(n * share) specs of each block."""
    if n is None:
        return specs
    by = Counter(s.block for s in specs)
    take = {b: int(round(n * c / len(specs))) for b, c in by.items()}
    return [s for s in specs if s.index - min(x.index for x in specs if x.block == s.block) < take[s.block]]


def _save_traces(out_dir, items, name):
    os.makedirs(os.path.join(out_dir, 'trace'), exist_ok=True)
    for info, tr in items:
        np.savez_compressed(os.path.join(out_dir, 'trace', name(info) + '.npz'), **tr)


def _jsonable(o):
    return json.loads(json.dumps(o, default=lambda x: dict(x) if isinstance(x, Counter) else
                                 x.item() if isinstance(x, np.generic) else str(x)))


# ------------------------------------------------------------------ 1. diagnosis

def fire(tr, kind, val):
    e = tr['err']
    if kind == 'e_long_hi':
        return e[:, 0] > val
    if kind == 'e_long_lo':
        return e[:, 0] < val
    if kind == 'e_lat':
        return np.abs(e[:, 1]) > val
    if kind == 'unseen':
        return tr['lost_for'] >= val
    thr, n = val
    m = np.abs(tr['da']).max(1) > thr
    run, c = np.zeros(len(m), int), 0
    for i, x in enumerate(m):
        c = c + 1 if x else 0
        run[i] = c
    return run >= n


def lead(f):
    """Decisions from the start of the danger run that lasts to the end of the episode to the end (0: none)."""
    if not f[-1]:
        return 0
    i = len(f) - 1
    while i >= 0 and f[i]:
        i -= 1
    return len(f) - 1 - i


def occupancy(f, dg):
    m = Handover(dg['K'], dg['extend_max'], dg['cooldown'])
    return sum(m.step(bool(x))[0] == 'expert' for x in f)


def _q(x, qs):
    return [float(v) for v in np.percentile(x, qs)] if len(x) else None


def groups(rows, key):
    out = {}
    for r in rows:
        g = out.setdefault(str(key(r)), dict(n=0, early=0))
        g['n'] += 1
        g['early'] += r['done'] != 'horizon'
    return dict(sorted(out.items()))


def diag_stats(rows, traces, dg, calibrate):
    fail = [i for i, r in enumerate(rows) if r['done'] != 'horizon']
    ok = [i for i, r in enumerate(rows) if r['done'] == 'horizon']
    st = dict(n=len(rows), early=len(fail), done=Counter(r['done'] for r in rows),
              by_d=groups(rows, lambda r: int(np.floor(r['d_target']))), by_family=groups(rows, lambda r: r['family']),
              by_policy=groups(rows, lambda r: r['policy_seed']), by_start=groups(rows, lambda r: r['start_kind']),
              failures=[dict(index=rows[i]['index'], policy_seed=rows[i]['policy_seed'], family=rows[i]['family'],
                             d_target=rows[i]['d_target'], start_kind=rows[i]['start_kind'], done=rows[i]['done'],
                             steps=rows[i]['steps'], score=rows[i]['score'],
                             e_long_last=float(traces[i]['err'][-1, 0]), e_lat_last=float(traces[i]['err'][-1, 1]))
                        for i in fail])
    qs = [5, 50, 95]
    prof = []
    for j in range(1, 13):
        at = [traces[i] for i in fail if rows[i]['steps'] >= j]
        if not at:
            continue
        el = np.array([t['err'][-j, 0] for t in at])
        lat = np.array([abs(t['err'][-j, 1]) for t in at])
        da = np.array([t['da'][-j] for t in at])
        prof.append(dict(j=j, n=len(at), e_long=_q(el, qs), abs_e_lat=_q(lat, qs), da_inf=_q(np.abs(da).max(1), qs),
                         da_T=_q(da[:, 0], qs), da_delta=_q(da[:, 1], qs), da_bow=_q(da[:, 2], qs)))
    st['failure_profile'] = prof
    if ok:
        qd = [50, 90, 95, 99]
        cat = lambda key: np.concatenate([traces[i][key] for i in ok])
        st['all_decisions'] = dict(q=qd, e_long=_q(cat('err')[:, 0], qd), e_lat=_q(cat('err')[:, 1], qd),
                                   abs_e_lat=_q(np.abs(cat('err')[:, 1]), qd),
                                   da_inf=_q(np.abs(cat('da')).max(1), qd), lost_for=_q(cat('lost_for'), qd))
    if calibrate:
        st['grid'] = grid(rows, traces, fail, ok, dg)
    return st


def grid(rows, traces, fail, ok, dg):
    singles = [(k, v) for k, vs in GRID.items() for v in vs]
    fires = [{s: fire(t, *s) for s in singles} for t in traces]
    n_ok = sum(rows[i]['steps'] for i in ok)
    res = []
    for combo in itertools.product(*[[None] + vs for vs in GRID.values()]):
        active = [(k, v) for k, v in zip(GRID, combo) if v is not None]
        if not active:
            continue
        union = lambda i: np.logical_or.reduce([fires[i][s] for s in active])
        leads = [lead(union(i)) for i in fail]
        occ = sum(occupancy(union(i), dg) for i in ok) / n_ok if n_ok else None
        fire_frac = sum(int(union(i).sum()) for i in ok) / n_ok if n_ok else None
        res.append(dict(rules={k: (list(v) if isinstance(v, tuple) else v) for k, v in active}, n_rules=len(active),
                        leads=leads, lead_frac=float(np.mean([x >= LEAD_MIN for x in leads])) if leads else None,
                        occupancy=occ, fire_frac=fire_frac))
    chosen, status = None, None
    if len(fail) < 3:
        status = f'uncalibrated (hypothesis values): {len(fail)} early terminations < 3'
    else:
        for cap in (OCC_MAX, OCC_RELAXED):
            cand = [r for r in res if r['lead_frac'] >= LEAD_FRAC and r['occupancy'] <= cap]
            if cand:
                chosen = min(cand, key=lambda r: (r['occupancy'], r['n_rules']))
                status = f'calibrated: lead >= {LEAD_MIN} in >= {LEAD_FRAC:.0%} of failures, occupancy <= {cap:.0%}'
                break
        if chosen is None:
            status = 'uncalibrated (hypothesis values): no union meets the criteria with occupancy <= 20 %'
    return dict(results=res, chosen=chosen, status=status)


def diag_md(st, title):
    f = lambda x: 'n/a' if x is None else ' / '.join(f'{v:.2f}' for v in x)
    L = [f'# {title}', '', f"- episodes {st['n']}, early terminations {st['early']}; done: "
         + ', '.join(f'{k} {v}' for k, v in sorted(st['done'].items()))]
    for key in ('by_d', 'by_family', 'by_policy', 'by_start'):
        L.append(f'- {key} (early / n): ' + ', '.join(f"{k} {g['early']}/{g['n']}" for k, g in st[key].items()))
    L += ['', '## failures', '', '| index | policy | family | d | start | done | steps | score | e_long last | e_lat last |',
          '|---|---|---|---|---|---|---|---|---|---|']
    L += [f"| {x['index']} | s{x['policy_seed']} | {x['family']} | {x['d_target']:.2f} | {x['start_kind']} | {x['done']} | "
          f"{x['steps']} | {x['score']:.2f} | {x['e_long_last']:+.2f} | {x['e_lat_last']:+.2f} |" for x in st['failures']]
    L += ['', '## decisions before the end of a failure (p5 / p50 / p95)', '',
          '| j | n | e_long | abs e_lat | abs da inf | da T | da delta | da bow |', '|---|---|---|---|---|---|---|---|']
    L += [f"| {p['j']} | {p['n']} | {f(p['e_long'])} | {f(p['abs_e_lat'])} | {f(p['da_inf'])} | {f(p['da_T'])} | "
          f"{f(p['da_delta'])} | {f(p['da_bow'])} |" for p in st['failure_profile']]
    if 'all_decisions' in st:
        a = st['all_decisions']
        L += ['', f"## all decisions of completed episodes (p{' / p'.join(map(str, a['q']))})", '']
        L += [f"- {k}: {f(a[k])}" for k in ('e_long', 'e_lat', 'abs_e_lat', 'da_inf', 'lost_for')]
    if 'grid' in st:
        g = st['grid']

        def row(r):
            lf = 'n/a' if r['lead_frac'] is None else f"{r['lead_frac']:.2f}"
            return f"| {r['rules']} | {lf} | {sorted(r['leads'])} | {r['occupancy']:.3f} | {r['fire_frac']:.3f} |"
        L += ['', f'## rule grid (lead = decisions of the last danger run up to a failure; occupancy = expert share of '
                  f'completed episodes with the K / extension / cooldown machine applied offline)', '',
              '### single rules', '', '| rules | lead >= 4 frac | leads | occupancy | fire frac |', '|---|---|---|---|---|']
        L += [row(r) for r in g['results'] if r['n_rules'] == 1]
        hyp = dict(e_long_hi=1.5, e_long_lo=-6.0, e_lat=4.0, unseen=2)
        L += ['', '### hypothesis union (G13)', '', '| rules | lead >= 4 frac | leads | occupancy | fire frac |',
              '|---|---|---|---|---|'] + [row(r) for r in g['results'] if r['rules'] == hyp]
        best = sorted([r for r in g['results'] if r['lead_frac'] is not None and r['lead_frac'] >= LEAD_FRAC],
                      key=lambda r: (r['occupancy'], r['n_rules']))[:15]
        L += ['', f'### unions with lead >= 4 in >= {LEAD_FRAC:.0%} of failures, lowest occupancy (15)', '',
              '| rules | lead >= 4 frac | leads | occupancy | fire frac |', '|---|---|---|---|---|'] + [row(r) for r in best]
        L += ['', f"## decision: {g['status']}", '', f"- chosen: {g['chosen']['rules'] if g['chosen'] else None}"]
    return '\n'.join(L) + '\n'


def cmd_diag(a, cfg):
    if a.set == 'pool':
        runs = [(s, s.index % 3, False, 'policy', False) for s in _limit(scenarios.specs(cfg), a.limit)]
    else:
        specs = scenarios.eval_specs(config.load(EVAL_CONFIG), FINAL_BASE)
        runs = [(s, p, True, 'policy', False) for p in range(3) for s in specs]
    out, timing = _pool(cfg, runs, a.workers)
    rows, traces = [x[0] for x in out], [x[1] for x in out]
    os.makedirs(a.out, exist_ok=True)
    if a.set == 'pool':
        _save_traces(a.out, zip(rows, traces), lambda r: f"ep_{r['index']:05d}")
    st = diag_stats(rows, traces, cfg['dagger'], calibrate=a.set == 'pool')
    json.dump(_jsonable(dict(set=a.set, timing=timing, stats=st, rows=rows)), open(os.path.join(a.out, 'diag.json'), 'w'), indent=1)
    md = diag_md(st, f'diagnosis ({a.set}): pure policy, shadow expert labels; {timing["seconds"]:.0f} s')
    open(os.path.join(a.out, 'diag.md'), 'w').write(md)
    print(md)


# ------------------------------------------------------------------ 2. rollout

def rollout_summary(metas, K, timing, diag_early):
    hs = [h for m in metas for h in m['handovers']]
    ended = [h for h in hs if h['recovered'] is not None]
    gaps = [(b['k'] - (a['k'] + a['length'])) for m in metas for a, b in zip(m['handovers'], m['handovers'][1:])]
    occ = sum(m['n_expert'] for m in metas) / sum(m['steps'] for m in metas)
    rec = float(np.mean([h['recovered'] for h in ended])) if ended else None
    st = dict(n=len(metas), early=sum(m['done'] != 'horizon' for m in metas), diag_early=diag_early,
              done=Counter(m['done'] for m in metas), n_handovers=len(hs), n_extended=sum(m['n_extended'] for m in metas),
              handover_lengths=Counter(h['length'] for h in hs), occupancy=occ, recovery=rec, n_open=len(hs) - len(ended),
              rehandover_3K=sum(g <= 3 * K for g in gaps) / len(ended) if ended else None,
              reasons=Counter(h['reason'] for h in hs), episodes_with_handover=sum(m['n_expert'] > 0 for m in metas),
              discarded=[dict(index=m['index'], reason=m['reason'], done=m['done'], steps=m['steps']) for m in metas if 'reason' in m],
              records=sum(m.get('n', 0) for m in metas if 'reason' not in m), timing=timing,
              by_policy=groups(metas, lambda m: m['policy_seed']), by_d=groups(metas, lambda m: int(np.floor(m['d_target']))))
    st['stop'] = occ > 0.25 or (rec is not None and rec < 0.5)
    return st


def rollout_md(st):
    L = [f"# DAgger-1 rollout: {st['n']} episodes, {st['records']} records kept, {st['timing']['seconds']:.0f} s", '',
         f"- early terminations {st['early']} (stage-1 pure policy: {st['diag_early']}); done: "
         + ', '.join(f'{k} {v}' for k, v in sorted(st['done'].items())),
         f"- handovers {st['n_handovers']} in {st['episodes_with_handover']} episodes, extensions {st['n_extended']}, "
         f"lengths {dict(sorted(st['handover_lengths'].items()))}",
         f"- occupancy (expert decisions / all) {st['occupancy']:.3f} (target 0.10-0.20)",
         f"- recovery (rules all off when a handover ends) {st['recovery']}, handovers open at episode end {st['n_open']}",
         f"- re-handover within 3K after an ended handover {st['rehandover_3K']}",
         '- reasons: ' + ', '.join(f'{k} {v}' for k, v in st['reasons'].most_common()),
         '- by policy (early / n): ' + ', '.join(f"s{k} {g['early']}/{g['n']}" for k, g in st['by_policy'].items()),
         '- by d (early / n): ' + ', '.join(f"{k} {g['early']}/{g['n']}" for k, g in st['by_d'].items()),
         f"- discarded {len(st['discarded'])}: {st['discarded']}",
         f"- stop criterion (occupancy > 0.25 or recovery < 0.5): {'STOP' if st['stop'] else 'pass'}"]
    return '\n'.join(L) + '\n'


def cmd_rollout(a, cfg):
    specs = _limit(scenarios.specs(cfg), a.limit)
    out, timing = _pool(cfg, [(s, s.index % 3, False, None, True) for s in specs], a.workers)
    metas = [x[0] for x in out]
    kept = [(m, rec) for m, _, rec in out if rec is not None]
    man = F.write(a.out, [rec for _, rec in kept], meta=dict(generator='t22-dagger1-pool', config=cfg,
                                                             discarded=[m for m in metas if 'reason' in m]))
    for entry, (m, _) in zip(man['episodes'], kept):
        entry.update(m)
    json.dump(_jsonable(man), open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    _save_traces(a.out, [(m, tr) for m, tr, _ in out], lambda m: f"ep_{m['index']:05d}")
    diag_early = json.load(open(os.path.join(a.diag, 'diag.json')))['stats']['early'] if a.diag else None
    st = rollout_summary(metas, cfg['dagger']['K'], timing, diag_early)
    json.dump(_jsonable(st), open(os.path.join(a.out, 'rollout.json'), 'w'), indent=1)
    md = rollout_md(st)
    open(os.path.join(a.out, 'rollout.md'), 'w').write(md)
    print(md)


# ------------------------------------------------------------------ 3. selection and assembly

def sha256(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def reuse_set(v3_man, drop):
    B = sorted((e for e in v3_man['episodes'] if e['block'] == 'B'), key=lambda e: e['index'])
    dropped = []
    for fam in dict.fromkeys(e['family'] for e in B):
        dropped += [e['index'] for e in B if e['family'] == fam and e['start_kind'] == drop['start']][:drop['per_family']]
    keep = [e for e in v3_man['episodes'] if e['block'] in ('A', 'D') or (e['block'] == 'B' and e['index'] not in dropped)]
    return sorted(keep, key=lambda e: e['index']), dropped


def select(entries, quota, hard_frac, seed):
    hard = lambda e: e['done'] != 'horizon' or e['n_expert'] > 0
    rank = sorted(entries, key=lambda e: (hard(e), e['da_max']), reverse=True)
    chosen, tot = {}, 0
    for e in rank:
        if tot + e['n'] <= hard_frac * quota:
            chosen[e['index']] = 'hard' if hard(e) else 'top_da'
            tot += e['n']
    rest = [e for e in entries if e['index'] not in chosen]
    for i in np.random.default_rng([seed, 11]).permutation(len(rest)):
        if tot + rest[i]['n'] <= quota:
            chosen[rest[i]['index']] = 'random'
            tot += rest[i]['n']
    return chosen, tot, [dict(index=e['index'], hard=hard(e), da_max=e['da_max'], n=e['n']) for e in rank]


def cmd_assemble(a, cfg):
    sel = cfg['dagger']['select']
    v3dir = os.path.join(ROOT, sel['v3'])
    v3 = F.read_manifest(v3dir)
    reuse, dropped = reuse_set(v3, sel['drop_B'])
    n_reuse = sum(e['n'] for e in reuse)
    quota = sel['quota'] if sel['quota'] is not None else cfg['budget'] - n_reuse
    pm = F.read_manifest(a.pool)
    chosen, tot, rank = select(pm['episodes'], quota, sel['hard_frac'], cfg['seed'])
    picked = [e for e in pm['episodes'] if e['index'] in chosen]
    episodes = [F.read_episode(v3dir, e) for e in reuse] + [F.read_episode(a.pool, e) for e in picked]
    reuse_meta = dict(dropped_B=dropped, n_episodes=len(reuse), n_records=n_reuse)
    selection = dict(quota=quota, selected_records=tot, shortfall=quota - tot, hard_frac=sel['hard_frac'],
                     reasons=Counter(chosen.values()))
    man = F.write(a.out, episodes, meta=dict(generator='t22-dagger1', config=cfg, source_v3=sel['v3'],
                                             reuse=reuse_meta, selection=selection))
    for entry, e in zip(man['episodes'], reuse):
        entry.update({k: v for k, v in e.items() if k not in ('file', 'n')}, source='v3', source_file=e['file'])
    for entry, e in zip(man['episodes'][len(reuse):], picked):
        entry.update({k: v for k, v in e.items() if k not in ('file', 'n')}, source='dagger1', source_file=e['file'],
                     selected=chosen[e['index']])
    same, copied = 0, []
    for entry in man['episodes'][:len(reuse)]:
        new, old = os.path.join(a.out, entry['file']), os.path.join(v3dir, entry['source_file'])
        if sha256(new) == sha256(old):
            same += 1
        else:
            shutil.copyfile(old, new)
            copied.append(entry['file'])
    man['reuse'].update(resaved_identical=same, copied_original=copied)
    json.dump(_jsonable(man), open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    json.dump(_jsonable(dict(reuse=man['reuse'], selection=selection, chosen=chosen, rank=rank)),
              open(os.path.join(os.path.dirname(os.path.normpath(a.pool)), 'select.json'), 'w'), indent=1)
    rep = V.validate(a.out)
    print(rep.text())
    st = stats(man, episodes, a.pool, pm, rep)
    json.dump(st, open(os.path.join(a.out, 'stats.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'stats.md'), 'w').write(stats_md(st))
    print(stats_md(st))


# ------------------------------------------------------------------ 6. statistics

def _act_stats(acts):
    act = np.concatenate(acts)
    sat = ((act <= ACTION_LO + 1e-3) | (act >= ACTION_HI - 1e-3)).mean(0)
    return dict(mean=act.mean(0).tolist(), std=act.std(0).tolist(), saturation=sat.tolist())


def stats(man, episodes, pool, pm, rep):
    ents = man['episodes']
    dag = [(e, ep) for e, ep in zip(ents, episodes) if e['source'] == 'dagger1']
    da = np.concatenate([np.load(os.path.join(pool, 'trace', f"ep_{e['index']:05d}.npz"))['da'] for e, _ in dag]) if dag else np.zeros((0, 3))
    n = sum(e['n'] for e in ents)
    out = dict(
        n_episodes=len(ents), n_records=n,
        by_source={s: dict(episodes=sum(e['source'] == s for e in ents), records=sum(e['n'] for e in ents if e['source'] == s))
                   for s in ('v3', 'dagger1')},
        records_by_block={f"{e_s}:{b}": sum(e['n'] for e in ents if e['block'] == b and e['source'] == e_s)
                          for e_s in ('v3', 'dagger1') for b in sorted(set(e['block'] for e in ents))},
        dagger_policy_seed=Counter(e['policy_seed'] for e, _ in dag), dagger_done=Counter(e['done'] for e, _ in dag),
        dagger_handovers=sum(len(e['handovers']) for e, _ in dag),
        dagger_handover_decision_frac=sum(e['n_expert'] for e, _ in dag) / max(1, sum(e['steps'] for e, _ in dag)),
        da=dict(mean=da.mean(0).tolist() if len(da) else None, p50=np.percentile(da, 50, axis=0).tolist() if len(da) else None,
                p95=np.percentile(np.abs(da), 95, axis=0).tolist() if len(da) else None,
                max=np.abs(da).max(0).tolist() if len(da) else None),
        action_all=_act_stats([ep['action'] for ep in episodes]),
        action_by_source={s: _act_stats([ep['action'] for e, ep in zip(ents, episodes) if e['source'] == s])
                          for s in ('v3', 'dagger1') if any(e['source'] == s for e in ents)},
        d_target_hist=np.histogram(np.concatenate([ep['d_target'] for ep in episodes]), bins=np.arange(8, 19))[0].tolist(),
        selection=man['selection'], reuse=man['reuse'],
        discarded=[dict(index=m['index'], reason=m['reason'], done=m['done'], steps=m['steps']) for m in pm.get('discarded', [])],
        validate=dict(ok=rep.ok, errors=rep.errors, warnings=rep.warnings, stats=rep.stats),
        near_duplicate_frac=rep.stats.get('near_duplicate_frames', 0) / max(1, n))
    return _jsonable(out)


def stats_md(st):
    r = lambda x: np.round(x, 3).tolist() if x is not None else None
    L = [f"# stats: {st['n_episodes']} episodes, {st['n_records']} records", '',
         '- by source: ' + ', '.join(f"{k} {v['episodes']} ep / {v['records']} rec" for k, v in st['by_source'].items()),
         '- records by source:block: ' + ', '.join(f'{k} {v}' for k, v in st['records_by_block'].items() if v),
         f"- DAgger policy seeds {st['dagger_policy_seed']}, done {st['dagger_done']}, handovers {st['dagger_handovers']}, "
         f"handover decision frac {st['dagger_handover_decision_frac']:.3f}",
         f"- da (policy - expert) / ACTION_HI: mean {r(st['da']['mean'])} p50 {r(st['da']['p50'])} |p95| {r(st['da']['p95'])} "
         f"|max| {r(st['da']['max'])}",
         f"- action all: mean {r(st['action_all']['mean'])} std {r(st['action_all']['std'])} sat {r(st['action_all']['saturation'])}"]
    L += [f"- action {s}: mean {r(v['mean'])} std {r(v['std'])} sat {r(v['saturation'])}" for s, v in st['action_by_source'].items()]
    L += [f"- d_target hist 8..18: {st['d_target_hist']}",
          f"- selection: {st['selection']}", f"- reuse: {st['reuse']}", f"- pool discarded: {st['discarded']}",
          f"- validate: {'PASS' if st['validate']['ok'] else 'FAIL'} errors {st['validate']['errors']} "
          f"warnings {st['validate']['warnings']} stats {st['validate']['stats']}",
          f"- near-duplicate frame fraction {st['near_duplicate_frac']:.3f} (warning above 0.30)"]
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('diag', 'rollout', 'assemble'))
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=48)
    ap.add_argument('--set', default='pool', choices=('pool', 'final'), help='diag: the rollout specs or final x 3 policies')
    ap.add_argument('--limit', type=int, default=None, help='the first round(N * share) specs of each block (timing, checks)')
    ap.add_argument('--pool', default=None, help='assemble: the rollout pool')
    ap.add_argument('--diag', default=None, help='rollout: the stage-1 diag dir, for the early-termination comparison')
    a = ap.parse_args(argv)
    cfg = config.load(a.config)
    dict(diag=cmd_diag, rollout=cmd_rollout, assemble=cmd_assemble)[a.cmd](a, cfg)


if __name__ == '__main__':
    main()
