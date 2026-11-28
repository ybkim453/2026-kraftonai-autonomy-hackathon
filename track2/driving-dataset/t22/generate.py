"""Entry point 1: specs -> parallel episodes -> dataset.write -> manifest meta -> validate -> stats."""
import argparse
import json
import os
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
from usvsim.guide import dataset as F, validate as V
from usvsim.guide.dataset import ACTION_HI, ACTION_LO

from . import config, episode, scenarios


def _worker(args):
    spec, cfg = args
    records, meta = episode.run(spec, cfg)
    return spec.index, records, meta


def select(specs, budget):
    """Specs within `budget` expected records, taken stratified across blocks (each block's fraction grows together)."""
    order = sorted(specs, key=lambda s: (s.index - min(x.index for x in specs if x.block == s.block))
                   / sum(1 for x in specs if x.block == s.block))
    out, total = [], 0
    for s in order:
        if total + s.horizon > budget:
            continue
        out.append(s)
        total += s.horizon
    return sorted(out, key=lambda s: s.index)


def stats(episodes, metas, discards, report, cfg, secs):
    n = sum(len(e['action']) for e in episodes)
    lost = [m for m in metas if m['start_kind'] == 'lost']
    edge = [m for m in metas if m['start_kind'] == 'edge']
    sim = [m for m in metas if m['plant_factors'] is not None]
    act = np.concatenate([e['action'] for e in episodes])
    sat = ((act <= ACTION_LO + 1e-3) | (act >= ACTION_HI - 1e-3)).mean(0)
    ddelta = [np.abs(np.diff(e['action'][:, 1])).mean() for e in episodes if len(e['action']) > 1]
    d = np.concatenate([e['d_target'] for e in episodes])
    sc = np.array([m['expert_score'] for m in metas])
    out = dict(
        n_episodes=len(episodes), n_records=n, generation_s=secs,
        by_block=Counter(m['block'] for m in metas), by_family=Counter(m['family'] for m in metas),
        by_start=Counter(m['start_kind'] for m in metas), by_scene=Counter(m['scene_kind'] for m in metas),
        by_day=Counter(m['day'] for m in metas),
        severity_hist=np.histogram([m['severity'] for m in metas], bins=[0, 0.01, 0.6, 0.9, 1.2, 1.51])[0].tolist(),
        d_target_hist=np.histogram(d, bins=np.arange(8, 19))[0].tolist(),
        records_by_block={b: int(sum(m['n'] for m in metas if m['block'] == b)) for b in sorted(set(m['block'] for m in metas))},
        action_mean=act.mean(0).tolist(), action_std=act.std(0).tolist(), action_saturation=sat.tolist(),
        mean_abs_ddelta=float(np.mean(ddelta)),
        visible_frac=float(np.mean([m['visible_frac'] for m in metas])),
        expert_score=dict(mean=float(sc.mean()), min=float(sc.min()), p10=float(np.percentile(sc, 10)),
                          p50=float(np.percentile(sc, 50)), by_family={f: float(np.mean([m['expert_score'] for m in metas if m['family'] == f]))
                                                                        for f in sorted(set(m['family'] for m in metas))}),
        es_rms=float(np.mean([m['es_rms'] for m in metas])), en_rms=float(np.mean([m['en_rms'] for m in metas])),
        done=Counter(m['done'] for m in metas), cut_front=int(sum(m['n_front'] for m in metas)),
        cut_back=int(sum(m['n_back'] for m in metas)),
        discarded=[dict(index=m['index'], reason=m['reason'], done=m['done'], steps=m['steps'], family=m['family'],
                        start_kind=m['start_kind']) for m in discards],
        # v4: plant mix, factor spread, lost / edge starts (the window k-9, k-6, k-3, k holds an unseen decision for
        # the first n_unseen_front + 9 records when all unseen decisions are leading, which lost_edge checks)
        by_plant=Counter(m['plant_kind'] for m in metas),
        plant_factor_range={k: [float(min(m['plant_factors'][k] for m in sim)), float(max(m['plant_factors'][k] for m in sim))]
                            for k in (sim[0]['plant_factors'] if sim else {})},
        severity_max=float(max(m['severity'] for m in metas)),
        n_bodies_hist=Counter(m['n_bodies'] for m in metas),
        lost_edge=dict(n_lost=len(lost), n_edge=len(edge),
                       lost_unseen_front=Counter(m['n_unseen_front'] for m in lost),
                       lost_unseen_after_front=int(sum(m['n_unseen'] - m['n_unseen_front'] for m in lost)),
                       edge_unseen=int(sum(m['n_unseen'] for m in edge)),
                       lost_done=Counter(m['done'] for m in lost), edge_done=Counter(m['done'] for m in edge),
                       records_window_unseen=int(sum(min(m['n_unseen_front'] + 9, m['n']) for m in lost)),
                       visible_lt1_not_lost=int(sum(m['visible_frac'] < 1.0 for m in metas if m['start_kind'] != 'lost')),
                       expert_score_excl=float(np.mean([m['expert_score'] for m in metas if m['start_kind'] not in ('lost', 'edge')]))),
        d_target_near_frac=float(np.mean(d < 10.0)),
        validate=dict(ok=report.ok, errors=report.errors, warnings=report.warnings, stats=report.stats),
    )
    return json.loads(json.dumps(out, default=lambda o: dict(o) if isinstance(o, Counter) else str(o)))


def markdown(st):
    L = [f"# stats: {st['n_episodes']} episodes, {st['n_records']} records, {st['generation_s']:.0f} s", '']
    for key in ('by_block', 'records_by_block', 'by_family', 'by_start', 'by_scene', 'by_day', 'done'):
        L.append(f"- {key}: " + ', '.join(f"{k} {v}" for k, v in sorted(st[key].items())))
    L += [f"- severity hist [0, (0,0.6), (0.6,0.9), (0.9,1.2), (1.2,1.5]]: {st['severity_hist']}",
          f"- d_target hist 8..18: {st['d_target_hist']}",
          f"- action mean {np.round(st['action_mean'], 3).tolist()} std {np.round(st['action_std'], 3).tolist()} "
          f"saturation {np.round(st['action_saturation'], 3).tolist()}",
          f"- mean |d delta| per decision {st['mean_abs_ddelta']:.3f} rad; visible fraction {st['visible_frac']:.3f}",
          f"- expert score (recorded part): mean {st['expert_score']['mean']:.1f} min {st['expert_score']['min']:.1f} "
          f"p10 {st['expert_score']['p10']:.1f} p50 {st['expert_score']['p50']:.1f}",
          '- expert by family: ' + ', '.join(f"{k} {v:.1f}" for k, v in st['expert_score']['by_family'].items()),
          f"- es_rms {st['es_rms']:.2f} en_rms {st['en_rms']:.2f}; cut front {st['cut_front']} back {st['cut_back']}; "
          f"discarded {len(st['discarded'])}",
          f"- plants: " + ', '.join(f"{k} {v}" for k, v in sorted(st['by_plant'].items())) + '; factor range '
          + ', '.join(f"{k} [{lo:.3f}, {hi:.3f}]" for k, (lo, hi) in st['plant_factor_range'].items()),
          f"- severity max {st['severity_max']:.3f}; bodies per episode: "
          + ', '.join(f"{k} {v}" for k, v in sorted(st['n_bodies_hist'].items(), key=lambda kv: int(kv[0]))),
          f"- d_target < 10 record fraction {st['d_target_near_frac']:.3f}; lost/edge: {st['lost_edge']}",
          f"- validate: {'PASS' if st['validate']['ok'] else 'FAIL'} warnings {st['validate']['warnings']} "
          f"stats {st['validate']['stats']}"]
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--budget', type=int, default=None)
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--only-starts', default=None, help='comma-separated start kinds kept before select (checks only)')
    a = ap.parse_args(argv)
    cfg = config.load(a.config)
    specs = scenarios.specs(cfg)
    if a.only_starts:
        keep = set(a.only_starts.split(','))
        specs = [s for s in specs if s.start_kind in keep]
    budget = a.budget or cfg['budget']
    specs = select(specs, budget)
    workers = a.workers or cfg['workers']
    t0 = time.time()
    with Pool(workers, maxtasksperchild=50) as pool:
        results = list(pool.imap_unordered(_worker, [(s, cfg) for s in specs]))
    results.sort(key=lambda r: r[0])
    episodes = [r[1] for r in results if r[1] is not None]
    metas = [r[2] for r in results if r[1] is not None]
    discards = [r[2] for r in results if r[1] is None]
    secs = time.time() - t0
    man = F.write(a.out, episodes, meta=dict(generator='t22', config=cfg, budget=budget,
                                            notes='privileged expert on the 2-1 plant; reference-camera model; see stats.md'))
    for entry, m in zip(man['episodes'], metas):
        entry.update({k: v for k, v in m.items() if k != 'steps'})
    json.dump(man, open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    rep = V.validate(a.out)
    print(rep.text())
    st = stats(episodes, metas, discards, rep, cfg, secs)
    json.dump(st, open(os.path.join(a.out, 'stats.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'stats.md'), 'w').write(markdown(st))
    print(markdown(st))


if __name__ == '__main__':
    main()
