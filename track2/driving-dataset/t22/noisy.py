"""Entry point 4 (design NoisyExec): v3 episodes of blocks B and C re-run on the same spec with Gaussian noise on the
executed command, labelled with the noise-free expert output; assembled with the remaining v3 episodes."""
import argparse
import json
import os
import shutil
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
from usvsim.guide import closedloop as C, dataset as F, validate as V
from usvsim.guide.dataset import ACTION_HI, ACTION_LO

from . import config, episode, scenarios
from .dagger import _jsonable, _save_traces, sha256

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAG_NOISE, TAG_PICK = 10, 12


class Noisy:
    """Wraps the v3 Driver. From the take-over decision on, the expert's previous azimuth is synced to the previous
    applied (clipped) command before it labels; the plant gets label + sigma * z, the label is recorded apart."""
    privileged = True

    def __init__(self, driver, sigma, rng):
        self.driver = driver
        self.sigma = np.asarray(sigma, float)
        self.rng = rng

    def bind(self, env):
        self.env = env
        self.driver.bind(env)
        self.labels, self.a_exec, self.z = [], [], []

    def act(self, tick, state, actuator):
        k = self.env.k
        drv = self.driver
        if k >= drv.warmup:
            drv.expert.prev_delta = float(actuator[1])
        label = drv.act(tick, state, actuator)
        if k < drv.warmup:
            a, z = label, np.zeros(3)
        else:
            z = self.rng.normal(size=3)
            a = np.clip(label.astype(np.float64) + self.sigma * z, ACTION_LO, ACTION_HI).astype(np.float32)
        self.labels.append(label)
        self.a_exec.append(a)
        self.z.append(z)
        return a

    def trace(self):
        return dict(label=np.stack(self.labels), a_exec=np.stack(self.a_exec), z=np.stack(self.z))


def sigma_of(k):
    return k * (ACTION_HI.astype(np.float64) - ACTION_LO.astype(np.float64))


def pick(v3_man, nc, seed):
    """Per block, the first round(frac * n) of a seeded permutation of the block's episodes (index order)."""
    rng = np.random.default_rng([seed, TAG_PICK])
    out = []
    for b in nc['blocks']:
        ents = sorted((e for e in v3_man['episodes'] if e['block'] == b), key=lambda e: e['index'])
        out += [ents[i] for i in rng.permutation(len(ents))[:int(round(nc['frac'] * len(ents)))]]
    return sorted(out, key=lambda e: e['index'])


def _run(args):
    spec, cfg, sigma, entry = args
    assert spec.seed == entry['seed']
    env = episode.build(spec, cfg)
    pol = Noisy(episode.driver(spec, cfg), sigma, np.random.default_rng([spec.seed, TAG_NOISE]))
    r = C.run_episode(env, pol, record=True)
    r['records']['action'] = np.stack(pol.labels)
    records, meta = episode.cut(r, np.array(env.q), np.array(env.es), np.array(env.en), np.array(pol.driver.visible),
                                spec, cfg, plant_params=env.plant_params, n_bodies=len(env.bodies))
    tr = pol.trace()
    w = pol.driver.warmup
    lab, ax = tr['label'][w:], tr['a_exec'][w:]
    meta.update(source='noisy', k=cfg['noisy']['k'], sigma=sigma.tolist(), n_noisy=int(len(lab)),
                exec_label_abs_mean=np.abs(ax.astype(np.float64) - lab).mean(0).tolist(),
                exec_eq_label=int(np.all(ax == lab, axis=1).sum()),
                v3_file=entry['file'], v3_n=entry['n'], v3_done=entry['done'])
    return meta, tr, records


def _branch(acts):
    """Allocation-branch statistics of label sequences: T < 0, T sign flips, |d delta| > 0.3, |T| saturated."""
    T = np.concatenate([a[:, 0] for a in acts])
    flips = sum(int((np.sign(a[1:, 0]) != np.sign(a[:-1, 0])).sum()) for a in acts)
    dd = np.concatenate([np.abs(np.diff(a[:, 1])) for a in acts])
    pairs = sum(len(a) - 1 for a in acts)
    return dict(T_neg=float((T < 0).mean()), T_sign_flip=flips / max(1, pairs), ddelta_gt_03=float((dd > 0.3).mean()),
                T_sat=float((np.abs(T) >= 1 - 1e-3).mean()))


def _act_stats(acts):
    act = np.concatenate(acts)
    sat = ((act <= ACTION_LO + 1e-3) | (act >= ACTION_HI - 1e-3)).mean(0)
    return dict(mean=act.mean(0).tolist(), std=act.std(0).tolist(), saturation=sat.tolist())


def stats(man, episodes, R, fallback, traces, v3dir, rep, secs):
    ents = man['episodes']
    noisy = [(e, ep) for e, ep in zip(ents, episodes) if e['source'] == 'noisy']
    d = np.concatenate([traces[e['index']]['a_exec'][e['n_front']:].astype(np.float64)
                        - traces[e['index']]['label'][e['n_front']:] for e, _ in noisy]) if noisy else np.zeros((0, 3))
    v3_pair = [F.read_episode(v3dir, e)['action'] for e in R if e['index'] not in fallback]
    n = sum(e['n'] for e in ents)
    out = dict(
        n_episodes=len(ents), n_records=n, generation_s=secs,
        by_source={s: dict(episodes=sum(e['source'] == s for e in ents), records=sum(e['n'] for e in ents if e['source'] == s))
                   for s in ('v3', 'noisy')},
        records_by_block={f"{s}:{b}": sum(e['n'] for e in ents if e['block'] == b and e['source'] == s)
                          for s in ('v3', 'noisy') for b in sorted(set(e['block'] for e in ents))},
        replaced=dict(n=len(R), by_block=Counter(e['block'] for e in R), by_family=Counter(e['family'] for e in R),
                      by_start=Counter(e['start_kind'] for e in R), by_d=Counter(e['d_target'] for e in R)),
        fallback=fallback,
        noisy_done=Counter(e['done'] for e, _ in noisy),
        noisy_cut_back=int(sum(e['n_back'] for e, _ in noisy)),
        noisy_records_vs_v3=dict(noisy=sum(e['n'] for e, _ in noisy), v3_same_episodes=sum(e['v3_n'] for e, _ in noisy)),
        exec_minus_label=dict(abs_mean=np.abs(d).mean(0).tolist() if len(d) else None,
                              abs_p95=np.percentile(np.abs(d), 95, axis=0).tolist() if len(d) else None,
                              exec_eq_label=int(sum(e['exec_eq_label'] for e, _ in noisy)),
                              n_noisy=int(sum(e['n_noisy'] for e, _ in noisy))),
        action_all=_act_stats([ep['action'] for ep in episodes]),
        action_by_source={s: _act_stats([ep['action'] for e, ep in zip(ents, episodes) if e['source'] == s])
                          for s in ('v3', 'noisy') if any(e['source'] == s for e in ents)},
        branch=dict(noisy=_branch([ep['action'] for _, ep in noisy]) if noisy else None,
                    v3_same=_branch(v3_pair) if v3_pair else None,
                    reference=dict(v3_T_sign_flip=0.029, v3_T_sat=0.030, dagger1_T_sign_flip=0.038, dagger1_T_sat=0.060)),
        reuse=man['reuse'],
        validate=dict(ok=rep.ok, errors=rep.errors, warnings=rep.warnings, stats=rep.stats),
        near_duplicate_frac=rep.stats.get('near_duplicate_frames', 0) / max(1, n))
    return _jsonable(out)


def stats_md(st):
    r = lambda x: np.round(x, 4).tolist() if x is not None else None
    L = [f"# stats: {st['n_episodes']} episodes, {st['n_records']} records, {st['generation_s']:.0f} s", '',
         '- by source: ' + ', '.join(f"{k} {v['episodes']} ep / {v['records']} rec" for k, v in st['by_source'].items()),
         '- records by source:block: ' + ', '.join(f'{k} {v}' for k, v in st['records_by_block'].items() if v),
         f"- replaced: {st['replaced']}", f"- fallback (v3 kept): {st['fallback']}",
         f"- noisy done {st['noisy_done']}, cut back {st['noisy_cut_back']}, records {st['noisy_records_vs_v3']}",
         f"- |a_exec - label| after warm-up: mean {r(st['exec_minus_label']['abs_mean'])} p95 {r(st['exec_minus_label']['abs_p95'])}; "
         f"exec == label {st['exec_minus_label']['exec_eq_label']} / {st['exec_minus_label']['n_noisy']} decisions",
         f"- action all: mean {r(st['action_all']['mean'])} std {r(st['action_all']['std'])} sat {r(st['action_all']['saturation'])}"]
    L += [f"- action {s}: mean {r(v['mean'])} std {r(v['std'])} sat {r(v['saturation'])}" for s, v in st['action_by_source'].items()]
    L += [f"- branch (labels, report only): noisy {st['branch']['noisy']}", f"  same episodes in v3: {st['branch']['v3_same']}",
          f"  reference: {st['branch']['reference']}",
          f"- reuse: {st['reuse']}",
          f"- validate: {'PASS' if st['validate']['ok'] else 'FAIL'} errors {st['validate']['errors']} "
          f"warnings {st['validate']['warnings']} stats {st['validate']['stats']}",
          f"- near-duplicate frame fraction {st['near_duplicate_frac']:.3f} (warning above 0.30)"]
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--trace', required=True)
    ap.add_argument('--workers', type=int, default=36)
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args(argv)
    cfg = config.load(a.config)
    nc = cfg['noisy']
    sigma = sigma_of(nc['k'])
    v3dir = os.path.join(ROOT, nc['v3'])
    v3 = F.read_manifest(v3dir)
    R = pick(v3, nc, cfg['seed'])[:a.limit]
    specs = scenarios.specs(cfg)
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=50) as pool:
        out = list(pool.imap_unordered(_run, [(specs[e['index']], cfg, sigma, e) for e in R]))
    secs = time.time() - t0
    out.sort(key=lambda x: x[0]['index'])
    _save_traces(a.trace, [(m, tr) for m, tr, _ in out], lambda m: f"ep_{m['index']:05d}")
    traces = {m['index']: tr for m, tr, _ in out}
    new = {m['index']: (m, rec) for m, _, rec in out if rec is not None}
    fallback = [dict(index=m['index'], reason=m['reason'], done=m['done'], steps=m['steps']) for m, _, rec in out if rec is None]
    ents = sorted(v3['episodes'], key=lambda e: e['index'])
    episodes = [new[e['index']][1] if e['index'] in new else F.read_episode(v3dir, e) for e in ents]
    man = F.write(a.out, episodes, meta=dict(generator='t22-noisy', config=cfg, source_v3=nc['v3'],
                                             replaced=[e['index'] for e in R], fallback=fallback, k=nc['k'],
                                             sigma=sigma.tolist()))
    for entry, e in zip(man['episodes'], ents):
        if e['index'] in new:
            entry.update({k: v for k, v in new[e['index']][0].items() if k not in ('file', 'n')}, source_file=e['file'])
        else:
            entry.update({k: v for k, v in e.items() if k not in ('file', 'n')}, source='v3', source_file=e['file'])
    same, copied = 0, []
    for entry in man['episodes']:
        if entry['source'] != 'v3':
            continue
        p_new, p_old = os.path.join(a.out, entry['file']), os.path.join(v3dir, entry['source_file'])
        if sha256(p_new) == sha256(p_old):
            same += 1
        else:
            shutil.copyfile(p_old, p_new)
            copied.append(entry['file'])
    man['reuse'] = dict(n_episodes=sum(e['source'] == 'v3' for e in man['episodes']), resaved_identical=same,
                        copied_original=copied)
    json.dump(_jsonable(man), open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    rep = V.validate(a.out)
    print(rep.text())
    st = stats(man, episodes, R, [f['index'] for f in fallback], traces, v3dir, rep, secs)
    json.dump(st, open(os.path.join(a.out, 'stats.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'stats.md'), 'w').write(stats_md(st))
    print(stats_md(st))


if __name__ == '__main__':
    main()
