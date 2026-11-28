"""Expert gain search over three plant sets (sim21 nominal, the config's randomised plants -- one per tuning
episode --, kit public), family x d score tables, stability tests (i)-(iv) on six plants with command vs actual
wrench, allocation unit tests, post-selection re-check on other randomised plants (plant_seed=1), and the
lost/edge re-acquisition check (--lost-check). No rendering: env.step only (the Driver is privileged)."""
import argparse
import json
import os
import sys
import time
from collections import Counter
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np
from usvsim.guide import closedloop as C, path as P
from usvsim.guide.ego import ARM, K_BOW, K_STERN

from t22 import config, episode, plant as PL, scenarios as SC
from t22.expert import Driver, Expert, Gains

ROOT = os.path.dirname(os.path.abspath(__file__))
CFG = config.load(os.path.join(ROOT, 'configs', 'base.json'))
CFG_TAG = 'base'
PLANTS = (('sim21', 'nominal'), ('sim21', 'cfg'), ('public', None))       # (kind, mode); 'cfg' = config ranges per episode
RANGES = dict(lookahead=(4, 14), k_psi=(0.3, 1.5), k_r=(0.8, 4.0), k_u=(0.4, 2.0), k_s=(0.15, 0.7),
              delta_step=(0.15, 0.6), r_max=(0.3, 0.6), u_max=(1.4, 1.9), lam=(0.2, 0.6))
STAB_SEEDS = (41, 42, 43, 44)                                             # config-randomised stability plants
T_NOM, T_RAND, T_PUB = 90.0, 85.0, 88.0


def drive(env, drv, trace=False):
    drv.bind(env)
    rows = []
    while env.done is None:
        a = drv.act(env.tick, env.vessel.s.copy(), env.vessel.act.copy())
        env.step(a)
        if trace:
            ex = drv.expert
            rows.append(dict(k=env.k - 1, a=a.tolist(), cmd=ex.last_wrench_cmd, demand=ex.last_demand,
                             residual=ex.last_residual, errors=ex.last_errors, actual=PL.actual_wrench(env.vessel),
                             es=env.es[-1], en=env.en[-1], state=env.vessel.s.tolist()))
    return rows


def tune_specs():
    out = []
    for fam in SC.FAMILIES:
        for d in (8.0, 13.0, 18.0):
            for start in ('nominal', 'offset'):
                for _ in range(2):
                    i = len(out)
                    out.append(SC._spec(CFG, i, 30000 + i, fam, 180, start, (0, 0), 'tune', d_target=d))
    return out


SPECS = None


def set_config(path):
    """Module globals read by the pool workers (fork): the config, its tag and the tuning specs."""
    global CFG, CFG_TAG, SPECS
    CFG = config.load(path)
    CFG_TAG = os.path.splitext(os.path.basename(path))[0]
    SPECS = tune_specs()


class TracedDriver(Driver):
    def bind(self, env):
        super().bind(env)
        self._actions = []

    def act(self, tick, state, actuator):
        a = super().act(tick, state, actuator)
        self._actions.append(a.copy())
        return a


def build_set(spec, kind, mode, plant_seed=0, bodies=False):
    """The three plant sets: nominal sim21, the config's randomised plant of this episode (spec.plant_kind as drawn,
    plant_seed > 0 another draw from the same ranges), kit public."""
    if mode == 'nominal':
        return episode.build(spec, CFG, plant_kind='sim21', alpha=0.0, bodies=bodies)
    if mode == 'cfg':
        return episode.build(spec, CFG, alpha=None, plant_seed=plant_seed, bodies=bodies)
    return episode.build(spec, CFG, plant_kind='public', alpha=0.0, bodies=bodies)


def run_one(args):
    gi, gains, ei, kind, mode, plant_seed = args
    spec = SPECS[ei]
    env = build_set(spec, kind, mode, plant_seed)
    drv = TracedDriver(Expert(Gains(**gains)), 0, np.random.default_rng([spec.seed, 5]))
    drive(env, drv)
    acts = np.array(drv._actions)
    dl = acts[:, 1]
    return dict(gi=gi, ei=ei, family=spec.family, d=spec.d_target, start=spec.start_kind, score=env.score(),
                done=env.done, steps=env.k, ddelta=float(np.mean(np.abs(np.diff(dl)))) if len(dl) > 1 else 0.0,
                sat=float(np.mean((np.abs(acts[:, 0]) >= 0.999) | (np.abs(acts[:, 2]) >= 0.999))),
                es_rms=float(np.sqrt(np.mean(np.square(env.es)))), en_rms=float(np.sqrt(np.mean(np.square(env.en)))),
                plant=env.plant_label)


def summarise(rows):
    sc = np.array([r['score'] for r in rows])
    fam = {f: float(np.mean([r['score'] for r in rows if r['family'] == f])) for f in SC.FAMILIES}
    return dict(mean=float(sc.mean()), min=float(sc.min()), early=float(np.mean([r['done'] != 'horizon' for r in rows])),
                ddelta=float(np.mean([r['ddelta'] for r in rows])), sat=float(np.mean([r['sat'] for r in rows])),
                es_rms=float(np.mean([r['es_rms'] for r in rows])), en_rms=float(np.mean([r['en_rms'] for r in rows])),
                family=fam, family_min=float(min(fam.values())))


def set_key(kind, mode):
    return f'{kind}/{mode}' if mode else kind


def objective(summ):
    r, p = summ['sim21/cfg'], summ['public']
    return float(0.5 * (r['mean'] + p['mean']) + min(r['family_min'], p['family_min']) - 10 * r['ddelta'] - 20 * r['sat'])


def violations(summ, t_nom, t_rand, t_pub):
    v = []
    for key, sm in summ.items():
        if sm['early'] > 0:
            v.append(f'{key} early {sm["early"]:.3f}')
    if summ['sim21/nominal']['family_min'] < t_nom:
        v.append(f'nominal family_min {summ["sim21/nominal"]["family_min"]:.1f} < {t_nom}')
    if summ['sim21/cfg']['family_min'] < t_rand:
        v.append(f'cfg family_min {summ["sim21/cfg"]["family_min"]:.1f} < {t_rand}')
    if summ['public']['family_min'] < t_pub:
        v.append(f'public family_min {summ["public"]["family_min"]:.1f} < {t_pub}')
    return v


def evaluate_sets(gains, pool, plant_seed=0, gi=0):
    """Summary per plant set for one gain set."""
    out = {}
    for kind, mode in PLANTS:
        rows = pool.map(run_one, [(gi, gains, ei, kind, mode, plant_seed) for ei in range(len(SPECS))])
        out[set_key(kind, mode)] = summarise(rows)
    return out


def candidates(n, rng):
    base = asdict(Gains(**CFG['gains']))
    out = [dict(base)]
    for _ in range(n):
        g = dict(base)
        for k, (lo, hi) in RANGES.items():
            g[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        g['k_i'] = float(rng.uniform(0.0, 0.06))
        out.append(g)
    return out


def table(gains, pool, plant_seed=0):
    out = {}
    for kind, mode in PLANTS:
        rows = pool.map(run_one, [(0, gains, ei, kind, mode, plant_seed) for ei in range(len(SPECS))])
        key = set_key(kind, mode)
        t = {}
        for f in SC.FAMILIES:
            t[f] = {str(d): float(np.mean([r['score'] for r in rows if r['family'] == f and r['d'] == d])) for d in (8.0, 13.0, 18.0)}
        out[key] = dict(summary=summarise(rows), by_family_d=t,
                        by_start={s: float(np.mean([r['score'] for r in rows if r['start'] == s])) for s in ('nominal', 'offset')},
                        early=[dict(ei=r['ei'], family=r['family'], d=r['d'], start=r['start'], done=r['done'], steps=r['steps'],
                                    plant=r['plant']) for r in rows if r['done'] != 'horizon'],
                        plants=dict(Counter(r['plant'].split('/')[0] for r in rows)))
    return out


# ------------------------------------------------------------------ stability tests

def _env(path, kind, alpha, init_state, d=12.0, horizon=120, seed=1, ranges=None, log=False):
    ep = C.Episode(path, [], boundary=np.array([[-500, -500], [1500, -500], [1500, 500], [-500, 500]], float),
                   init_state=init_state, d_target=d, horizon=horizon, seed=seed)
    factory, _ = PL.make_factory(kind, alpha, seed, ranges=ranges, log=log)
    return C.Env(factory, ep, plant_label=kind)


def stability_plants():
    """(label, kind, alpha, seed, ranges, log): sim21 nominal, public, four config-randomised plants."""
    out = [('sim21/nominal', 'sim21', 0.0, 1, None, False), ('public', 'public', 0.0, 1, None, False)]
    for sd in STAB_SEEDS:
        out.append((f'sim21/cfg_s{sd}', 'sim21', CFG['plant_alpha'], sd, CFG['plant_factor_range'], CFG['plant_log_uniform']))
    return out


def _straight(v, secs):
    n = int(secs / P.DT)
    return P.GuidePath.from_rates(np.full(n, v), np.zeros(n))


def _wrench_report(rows, mask):
    sel = [r for r, m in zip(rows, mask) if m]
    if not sel:
        return dict(n=0)
    res = np.array([r['residual'] for r in sel])
    diff = np.array([np.subtract(r['cmd'], r['actual']) for r in sel])
    return dict(n=len(sel), residual_fx_mean=float(res[:, 0].mean()), residual_n_mean=float(res[:, 1].mean()),
                residual_fx_absmax=float(np.abs(res[:, 0]).max()), residual_n_absmax=float(np.abs(res[:, 1]).max()),
                cmd_minus_actual_abs_mean=np.abs(diff).mean(0).tolist(), cmd_minus_actual_abs_max=np.abs(diff).max(0).tolist())


def stability(gains, kind, alpha, seed=1, ranges=None, log=False):
    g = Gains(**gains)
    out = {}
    mk = lambda path, s0: _env(path, kind, alpha, s0, horizon=120, seed=seed, ranges=ranges, log=log)
    # (i) u = 1.8 straight, yaw-rate perturbation +0.4 rad/s
    path = _straight(1.6, 120)
    s0, _ = P.nominal(path, None, 12.0)
    s0[3], s0[5] = 1.8, 0.4
    env = mk(path, s0)
    rows = drive(env, Driver(Expert(g), 0, np.random.default_rng(0)), trace=True)
    n = np.array([r['en'] for r in rows])
    back = [r['k'] for r in rows if abs(r['en']) < 1.0]
    out['i'] = dict(first_k_n_below_1=int(back[0]) if back else None, n_max_after_10s=float(np.abs(n[20:]).max()),
                    done=env.done, steps=env.k, score=env.score(),
                    passed=bool(back and back[0] <= 20 and env.done == 'horizon' and np.all(np.abs(n[20:]) < 1.0)),
                    wrench_saturated=_wrench_report(rows, [abs(r['a'][0]) >= 0.999 or abs(r['a'][2]) >= 0.999 for r in rows]))
    # (ii) from rest, S-curve entry (sign reversal of delta demand)
    v = np.concatenate([np.zeros(40), np.linspace(0, 1.2, 240), np.full(1600, 1.2)])
    r = np.zeros_like(v)
    r[280:280 + 300] = 1.2 / 15.0
    r[580 + 60:580 + 60 + 300] = -1.2 / 15.0
    path = P.GuidePath.from_rates(v, r)
    s0, _ = P.nominal(path, None, 12.0)
    env = mk(path, s0)
    rows = drive(env, Driver(Expert(g), 0, np.random.default_rng(0)), trace=True)
    sat = [abs(r['a'][2]) >= 0.999 for r in rows]
    run, best = 0, 0
    for sflag in sat:
        run = run + 1 if sflag else 0
        best = max(best, run)
    flips = [i for i in range(1, len(rows)) if rows[i]['a'][1] * rows[i - 1]['a'][1] < 0]      # adjacent commands cross zero
    out['ii'] = dict(max_consecutive_tbow_saturated=int(best), passed=bool(best <= 2 and env.done == 'horizon'), done=env.done, score=env.score(),
                     n_delta_sign_flips=len(flips),
                     wrench_at_flips=_wrench_report(rows, [i in set(flips) for i in range(len(rows))]))
    # (iii) 8 m behind, thrust saturation, e_s < 2 m within 15 s
    path = _straight(1.2, 120)
    s0, _ = P.nominal(path, None, 12.0)
    s0[0] -= 8.0 * np.cos(s0[2]); s0[1] -= 8.0 * np.sin(s0[2])
    env = mk(path, s0)
    rows = drive(env, Driver(Expert(g), 0, np.random.default_rng(0)), trace=True)
    es = [r['es'] for r in rows]
    ok = [r['k'] for r in rows if r['es'] < 2.0]
    out['iii'] = dict(first_k_es_below_2=int(ok[0]) if ok else None, T_max=float(max(r['a'][0] for r in rows)),
                      passed=bool(ok and ok[0] <= 30 and env.done == 'horizon'), done=env.done, score=env.score(), es0=float(es[0]),
                      wrench_saturated=_wrench_report(rows, [abs(r['a'][0]) >= 0.999 for r in rows]))
    # (iv) brake: stop, hold, restart
    v = np.concatenate([np.full(200, 1.2), np.linspace(1.2, 0.0, 48), np.zeros(160), np.linspace(0.0, 1.2, 240), np.full(1600, 1.2)])
    path = P.GuidePath.from_rates(v, np.zeros_like(v))
    s0, _ = P.nominal(path, None, 12.0)
    env = mk(path, s0)
    rows = drive(env, Driver(Expert(g), 0, np.random.default_rng(0)), trace=True)
    stop = [r for r in rows if 248 <= r['k'] * C.PER < 408]
    restart_k = 408 // C.PER
    after = [r for r in rows if r['k'] >= restart_k]
    ok = [r['k'] for r in after if r['es'] < 2.0]
    n_stop = np.array([r['en'] for r in stop]) if stop else np.array([np.nan])     # short trace (early end): fails below
    rev = [i for i, r in enumerate(rows) if r['a'][0] < 0]
    trans = [i for i in rev if abs(rows[i]['a'][1]) > 1e-3]
    out['iv'] = dict(n_at_stop_start=float(n_stop[0]), n_max_during_stop=float(n_stop.max()),
                     n_increase=float(n_stop.max() - n_stop[0]),
                     first_k_es_below_2_after_restart=int(ok[0] - restart_k) if ok else None,
                     passed=bool(stop and after and env.done == 'horizon' and n_stop.max() - n_stop[0] <= 0.2
                                 and ok and ok[0] - restart_k <= 20), done=env.done,
                     score=env.score(), T_min=float(min(r['a'][0] for r in rows)), n_reverse_decisions=len(rev),
                     n_reverse_with_delta_nonzero=len(trans),
                     wrench_reverse_transition=_wrench_report(rows, [i in set(trans) for i in range(len(rows))]),
                     wrench_reverse=_wrench_report(rows, [i in set(rev) for i in range(len(rows))]))
    return out


# ------------------------------------------------------------------ allocation unit tests

def allocation_tests(gains):
    ex = Expert(Gains(**gains))
    ex.prev_delta = 0.3
    res = {}
    T, d, B = ex.allocate(0.0, 0.0)
    res['singular_keeps_prev_delta'] = dict(delta=d, T=T, T_bow=B, passed=bool(d == 0.3 and T == 0.0 and B == 0.0))
    ex.prev_delta = 0.0
    T, d, B = ex.allocate(0.0, 100.0)
    res['fx0_n_bow_only'] = dict(delta=d, T=T, T_bow=B, residual=ex.last_residual,
                                 passed=bool(T == 0.0 and abs(ex.last_residual[1] - (100.0 - ARM * K_BOW * B)) < 1e-9))
    ex.prev_delta = np.pi / 2 - 0.05
    T, d, B = ex.allocate(5.0, -300.0)           # fy_s_d = +125, delta_d = 1.53 -> lateral-first branch (|cos| < 0.2)
    res['cos_small_lateral_first'] = dict(delta=d, T=T, T_bow=B, residual=ex.last_residual,
                                          passed=bool(abs(np.cos(d)) < 0.2 and abs(K_STERN * T * np.sin(d) - 125.0) < 1e-6))
    ex.prev_delta = 0.0
    T, d, B = ex.allocate(-200.0, 0.0)
    res['reverse_branch'] = dict(delta=d, T=T, T_bow=B, cmd=ex.last_wrench_cmd,
                                 passed=bool(d == 0.0 and T < 0 and abs(T - (-200.0 / (K_STERN * ex.p['k_rev']))) < 1e-9
                                             and abs(ex.last_wrench_cmd[0] + 200.0) < 1e-6))
    ex.prev_delta = 0.0
    T, d, B = ex.allocate(2000.0, 1000.0)
    res['saturation_residual_sign'] = dict(T=T, T_bow=B, residual=ex.last_residual,
                                           passed=bool(T == 1.0 and B == 1.0 and ex.last_residual[0] > 0 and ex.last_residual[1] > 0))
    ex.prev_delta = 1.2                         # above delta_step, so the rate limit binds
    T, d, B = ex.allocate(-100.0, 0.0)
    res['reverse_delta_rate_limited'] = dict(delta=d, T=T, T_bow=B, cmd=ex.last_wrench_cmd, residual=ex.last_residual,
                                             passed=bool(abs(d - (1.2 - ex.g.delta_step)) < 1e-9 and T < 0))
    return res


def _stability_scan(args):
    gi, gains = args
    return gi, all(v['passed'] for _, kind, alpha, sd, rg, lg in stability_plants()
                   for v in stability(gains, kind, alpha, seed=sd, ranges=rg, log=lg).values())


def print_tables(tabs):
    for key, t in tabs.items():
        sm = t['summary']
        print(f'\n## {key}: mean {sm["mean"]:.1f} family_min {sm["family_min"]:.1f} early {sm["early"]:.3f} '
              f'ddelta {sm["ddelta"]:.3f} sat {sm["sat"]:.3f} es_rms {sm["es_rms"]:.2f} en_rms {sm["en_rms"]:.2f} '
              f'plants {t["plants"]} early_list {t["early"]}')
        print('| family | d=8 | d=13 | d=18 |\n|---|---|---|---|')
        for f, dd in t['by_family_d'].items():
            print(f'| {f} | {dd["8.0"]:.1f} | {dd["13.0"]:.1f} | {dd["18.0"]:.1f} |')
        print('by start:', t['by_start'])


# ------------------------------------------------------------------ lost / edge re-acquisition check (test v)

def _lost_one(args):
    spec, label, mode, plant_seed = args            # the spec travels with the job (the pool forked before lost_check)
    env = build_set(spec, 'sim21', mode, plant_seed, bodies=True)
    drv = episode.driver(spec, CFG)
    drive(env, drv)
    vis = np.array(drv.visible, bool)
    k_in = int(np.argmax(vis)) if vis.any() else None
    after = int((~vis[k_in:]).sum()) if k_in is not None else int((~vis).sum())
    if spec.start_kind == 'lost':
        passed = env.done == 'horizon' and k_in is not None and k_in <= 5 and after == 0
    else:
        passed = env.done == 'horizon' and not (~vis).any()
    return dict(index=spec.index, start=spec.start_kind, family=spec.family, plant=label, plant_label=env.plant_label,
                done=env.done, steps=env.k, k_in=k_in, unseen_after=after, n_unseen=int((~vis).sum()),
                score=env.score(), passed=bool(passed))


def lost_check(pool):
    """Every lost/edge episode of the config's specs on its own plant (path a), plant_seed 1..3 (path c) and public."""
    specs = [s for s in SC.specs(CFG) if s.start_kind in ('lost', 'edge')]
    plants = [('own', 'cfg', 0)] + [(f'cfg_p{s}', 'cfg', s) for s in (1, 2, 3)] + [('public', None, 0)]
    jobs = [(spec, label, mode, ps) for spec in specs for label, mode, ps in plants]
    rows = pool.map(_lost_one, jobs)
    fails = [r for r in rows if not r['passed']]
    print(f'lost-check: {len(specs)} episodes x {len(plants)} plants = {len(rows)} runs, failed {len(fails)}')
    print('| index | start | family | plant | done | steps | k_in | unseen_after | score | pass |\n|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        print(f'| {r["index"]} | {r["start"]} | {r["family"]} | {r["plant"]} ({r["plant_label"]}) | {r["done"]} | {r["steps"]} | '
              f'{r["k_in"]} | {r["unseen_after"]} | {r["score"]:.1f} | {"PASS" if r["passed"] else "FAIL"} |')
    k_in = [r['k_in'] for r in rows if r['start'] == 'lost' and r['k_in'] is not None]
    print(f'lost k_in distribution: {dict(Counter(k_in))}; overall {"PASS" if not fails else "FAIL"}')
    return rows, not fails


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=os.path.join(ROOT, 'configs', 'base.json'))
    ap.add_argument('--t-nom', type=float, default=T_NOM)
    ap.add_argument('--t-rand', type=float, default=T_RAND)
    ap.add_argument('--t-pub', type=float, default=T_PUB)
    ap.add_argument('--lost-check', action='store_true', help='test (v): lost/edge episodes of the config on 5 plants')
    a = ap.parse_args(argv)
    set_config(a.config)
    out_dir = os.path.join(ROOT, '_workspace', 'tune')
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    if a.lost_check:
        with Pool(64) as pool:
            rows, ok = lost_check(pool)
        json.dump(dict(config=a.config, rows=rows, passed=ok, elapsed_s=time.time() - t0),
                  open(os.path.join(out_dir, f'lost_check_{CFG_TAG}.json'), 'w'), indent=1, default=float)
        sys.exit(0 if ok else 1)
    cands = candidates(300, np.random.default_rng(2026))
    with Pool(64) as pool:
        jobs = [(gi, g, ei, kind, mode, 0) for gi, g in enumerate(cands) for kind, mode in PLANTS for ei in range(len(SPECS))]
        rows = pool.map(run_one, jobs, chunksize=8)
        per = {}                                    # candidate -> plant set -> rows (job order)
        for j, r in zip(jobs, rows):
            per.setdefault(j[0], {}).setdefault(set_key(j[3], j[4]), []).append(r)
        summ = {gi: {k: summarise(v) for k, v in sets.items()} for gi, sets in per.items()}
        print(f'search: {len(cands)} candidates x {len(SPECS)} episodes x {len(PLANTS)} plant sets in {time.time() - t0:.0f} s')
        viol = {gi: violations(summ[gi], a.t_nom, a.t_rand, a.t_pub) for gi in summ}
        J = {gi: objective(summ[gi]) for gi in summ}
        feasible = [gi for gi in summ if not viol[gi]]
        print(f'candidate 0 (config gains): ' + json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items() if kk != "family"}
                                                             for k, v in summ[0].items()}))
        print(f'candidate 0 violations: {viol[0]}')
        tab0 = table(cands[0], pool)
        print('\n# candidate 0 tables')
        print_tables(tab0)
        if not feasible:
            print(f'\nno candidate satisfies the constraints (early 0 on all sets, nominal family_min >= {a.t_nom}, '
                  f'cfg family_min >= {a.t_rand}, public family_min >= {a.t_pub}). top 10 by objective:')
            for gi in sorted(J, key=J.get, reverse=True)[:10]:
                print(f'  gi={gi} J={J[gi]:.2f} violations={viol[gi]}')
            json.dump(dict(config=a.config, candidate0=summ[0], candidate0_tables=tab0, n_feasible=0,
                           top10=[dict(gi=gi, gains=cands[gi], summary=summ[gi], objective=J[gi], violations=viol[gi])
                                  for gi in sorted(J, key=J.get, reverse=True)[:10]], elapsed_s=time.time() - t0),
                      open(os.path.join(out_dir, f'tune_expert_{CFG_TAG}.json'), 'w'), indent=1, default=float)
            sys.exit(1)
        scan = dict(pool.map(_stability_scan, [(gi, cands[gi]) for gi in range(len(cands))]))
        stable = [gi for gi in range(len(cands)) if scan[gi]]
        both = sorted([gi for gi in feasible if scan[gi]], key=J.get, reverse=True)
        print(f'\nfeasible: {len(feasible)}; stability (i)-(iv) on 6 plants: {len(stable)}; both: {len(both)}; '
              f'top by objective: {[(gi, round(J[gi], 2)) for gi in both[:10]]}')
        if not both:
            print('no feasible candidate passes the stability tests')
            sys.exit(1)
        # post-selection re-check on other randomised plants (plant_seed=1) and public, up to 5 candidates
        best, recheck = None, {}
        for gi in both[:5]:
            s1 = evaluate_sets(cands[gi], pool, plant_seed=1, gi=gi)
            v1 = violations(s1, a.t_nom, a.t_rand, a.t_pub)
            recheck[gi] = dict(summary=s1, violations=v1)
            print(f'recheck gi={gi} (plant_seed=1): cfg mean {s1["sim21/cfg"]["mean"]:.2f} family_min {s1["sim21/cfg"]["family_min"]:.1f} '
                  f'early {s1["sim21/cfg"]["early"]:.3f}; public family_min {s1["public"]["family_min"]:.1f}; violations {v1}')
            if not v1:
                best = gi
                break
        if best is None:
            print('all re-checked candidates violate the constraints on plant_seed=1')
            sys.exit(1)
        c0, cb = summ[0]['sim21/cfg'], summ[best]['sim21/cfg']
        print(f'\nbest gi={best} J={J[best]:.2f} (candidate 0 J={J[0]:.2f}, violations {viol[0]})')
        print('best gains:', json.dumps(cands[best]))
        print('conservativeness on sim21/cfg (candidate 0 -> best): ' + ', '.join(
            f'{k} {c0[k]:.4f} -> {cb[k]:.4f}' for k in ('ddelta', 'sat', 'es_rms', 'en_rms')))
        if cb['ddelta'] > c0['ddelta'] and cb['sat'] > c0['sat']:
            print('NOTE: the selected gains are less conservative than candidate 0 on both ddelta and sat')
        tabs = table(cands[best], pool)
        tabs_p1 = table(cands[best], pool, plant_seed=1)
    print('\n# best tables (plant_seed 0)')
    print_tables(tabs)
    print('\n# best tables (plant_seed 1)')
    print_tables(tabs_p1)
    stab = {label: stability(cands[best], kind, alpha, seed=sd, ranges=rg, log=lg) for label, kind, alpha, sd, rg, lg in stability_plants()}
    for key, s in stab.items():
        print(f'\n## stability {key}: ' + ', '.join(f'{t} {"PASS" if v["passed"] else "FAIL"}' for t, v in s.items()))
        print(json.dumps(s, indent=1, default=float))
    alloc = allocation_tests(cands[best])
    print('\n## allocation unit tests: ' + ', '.join(f'{k} {"PASS" if v["passed"] else "FAIL"}' for k, v in alloc.items()))
    print(json.dumps(alloc, indent=1, default=float))
    json.dump(dict(config=a.config, thresholds=dict(t_nom=a.t_nom, t_rand=a.t_rand, t_pub=a.t_pub),
                   best_gains=cands[best], best_index=best, best_summary=summ[best], best_objective=J[best],
                   candidate0=summ[0], candidate0_objective=J[0], candidate0_violations=viol[0], candidate0_tables=tab0,
                   n_feasible=len(feasible), n_stable=len(stable), n_both=len(both), recheck=recheck,
                   top10=[dict(gi=gi, gains=cands[gi], summary=summ[gi], objective=J[gi], violations=viol[gi])
                          for gi in sorted(J, key=J.get, reverse=True)[:10]],
                   tables=tabs, tables_plant_seed1=tabs_p1, stability=stab, allocation=alloc, elapsed_s=time.time() - t0),
              open(os.path.join(out_dir, f'tune_expert_{CFG_TAG}.json'), 'w'), indent=1, default=float)
    print(f'\ntotal {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
