"""Entry point 2: train the fixed learner on a dataset, roll the policy (or the expert) out on the dev/final
evaluation set with our camera and plant, aggregate."""
import argparse
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import get_context

import numpy as np
from usvsim.guide import closedloop as C, dataset as F

from . import config, episode, scenarios

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = dict(dev=9000, final=20000)
WORKERS = 16
EVAL_CONFIG = os.path.join(ROOT, 'configs', 'base.json')     # the evaluation episodes are always built from base.json


def train(dataset_dir, seed, out_path, log=print):
    from usvsim.guide import learner as L
    t0 = time.time()
    data, _ = F.read(dataset_dir)
    ds = L.Dataset(data['rgb'], data['ego_motion'], data['actuator_state'], data['action'], data['episode'],
                   data['step'], d_target=data['d_target'], device='cuda')
    t1 = time.time()
    model, hist = L.train(ds, seed=seed, log=log)
    t2 = time.time()
    L.save(model, out_path, dict(frames='all', numeric='full', dataset=dataset_dir, seed=seed))
    return dict(n_records=len(ds), load_s=t1 - t0, train_s=t2 - t1, loss=hist)


_POLICY = None


def _init(model_path, cfg, eval_cfg):
    global _POLICY, _CFG, _EVAL_CFG
    import torch
    torch.set_num_threads(1)
    _CFG = cfg                  # expert gains / warmup_sigma only
    _EVAL_CFG = eval_cfg        # the episodes
    if model_path:
        from usvsim.guide import learner as L
        _POLICY = L.load_policy(model_path, device='cpu')


def _rollout(args):
    spec, kind, alpha, plant_seed = args
    env = episode.build(spec, _EVAL_CFG, plant_kind=kind, alpha=alpha, plant_seed=plant_seed)
    pol = _POLICY if _POLICY is not None else episode.driver(spec, _CFG)
    r = C.run_episode(env, pol)
    err = np.array(env.err)
    tail = err[-12:] if r['done'] != 'horizon' else np.zeros((0, 3))
    return dict(index=spec.index, family=spec.family, d=spec.d_target, start=spec.start_kind, day=spec.day,
                severity=spec.severity, scene=spec.scene_kind, score=r['score'], done=r['done'], steps=r['steps'],
                rms=r['rms'], fail_tail=tail.tolist(), es_rms=float(np.sqrt(np.mean(np.square(env.es)))),
                en_rms=float(np.sqrt(np.mean(np.square(env.en)))))


def aggregate(rows):
    sc = np.array([r['score'] for r in rows])
    def by(key):
        ks = sorted(set(r[key] for r in rows), key=str)
        return {str(k): float(np.mean([r['score'] for r in rows if r[key] == k])) for k in ks}
    tails = np.array([t for r in rows for t in r['fail_tail']]).reshape(-1, 3)
    q = [5, 25, 50, 75, 95]
    return dict(mean=float(sc.mean()), min=float(sc.min()), by_family=by('family'), by_d=by('d'), by_day=by('day'),
                by_start=by('start'), by_scene=by('scene'), done=dict(Counter(r['done'] for r in rows)),
                early_frac=float(np.mean([r['done'] != 'horizon' for r in rows])),
                mean_steps=float(np.mean([r['steps'] for r in rows])),
                failure_tail_quantiles=None if not len(tails) else dict(
                    q=q, e_long=np.percentile(tails[:, 0], q).tolist(), e_lat=np.percentile(tails[:, 1], q).tolist(),
                    e_psi=np.percentile(tails[:, 2], q).tolist(), abs_e_lat=np.percentile(np.abs(tails[:, 1]), q).tolist()),
                es_rms=float(np.mean([r['es_rms'] for r in rows])), en_rms=float(np.mean([r['en_rms'] for r in rows])))


def rollout(cfg, specs, model_path, kind, alpha, workers, eval_cfg, plant_seed=0):
    ctx = get_context('spawn')
    with ctx.Pool(workers, initializer=_init, initargs=(model_path, cfg, eval_cfg)) as pool:
        rows = pool.map(_rollout, [(s, kind, alpha, plant_seed) for s in specs])
    return sorted(rows, key=lambda r: r['index'])


def result_name(tag, set_name, kind, alpha, plant_seed, seed):
    return (f'{tag}_{set_name}_{kind}_a{alpha:g}' + ('' if plant_seed == 0 else f'_p{plant_seed}')
            + ('' if seed is None else f'_s{seed}'))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default=None)
    ap.add_argument('--config', default=None)
    ap.add_argument('--set', nargs='+', default=['dev'], choices=list(SETS))
    ap.add_argument('--seeds', type=int, nargs='*', default=[0])
    ap.add_argument('--plant', default='sim21', choices=('sim21', 'public', 's3'))
    ap.add_argument('--alpha', type=float, default=0.0)
    ap.add_argument('--expert', action='store_true', help='roll the expert (Driver) out instead of a policy')
    ap.add_argument('--model', default=None, help='evaluate this saved model (no training); exclusive with --dataset')
    ap.add_argument('--plant-seed', type=int, nargs='+', default=[0], help='plant draw [spec.seed, 1, S] when alpha > 0 (0: [spec.seed, 1])')
    ap.add_argument('--workers', type=int, default=WORKERS)
    ap.add_argument('--out-dir', default=os.path.join(ROOT, '_workspace', 'eval'))
    a = ap.parse_args(argv)
    assert not (a.dataset and a.model), '--dataset and --model are exclusive'
    cfg = config.load(a.config)
    eval_cfg = config.load(EVAL_CONFIG)
    mdir = os.path.join(ROOT, '_workspace', 'models')
    edir = a.out_dir
    os.makedirs(mdir, exist_ok=True)
    os.makedirs(edir, exist_ok=True)
    if a.expert:
        tag = 'expert-' + (os.path.splitext(os.path.basename(a.config))[0] if a.config else 'default')
        runs = [(None, None)]
    elif a.model:
        from usvsim.guide import learner as L
        _, meta = L.load(a.model)
        tag = os.path.basename(os.path.normpath(meta['dataset']))
        runs = [(int(meta['seed']), a.model)]
    else:
        tag = os.path.basename(os.path.normpath(a.dataset))
        runs = [(seed, os.path.join(mdir, f'{tag}_s{seed}.pt')) for seed in a.seeds]
    names = [result_name(tag, set_name, a.plant, a.alpha, ps, seed) for seed, _ in runs for set_name in a.set for ps in a.plant_seed]
    existing = [n for n in names if os.path.exists(os.path.join(edir, n + '.json'))]
    if existing:
        print(f'result files exist, not overwriting: {existing}')
        sys.exit(1)
    for seed, model in runs:
        info = {}
        if a.dataset:
            info = train(a.dataset, seed, model)
            print(f'train seed {seed}: {info["n_records"]} records, load {info["load_s"]:.0f} s, '
                  f'train {info["train_s"]:.0f} s, final loss {info["loss"][-1]:.4f}')
        for set_name in a.set:
            specs = scenarios.eval_specs(eval_cfg, SETS[set_name])
            for ps in a.plant_seed:
                t0 = time.time()
                rows = rollout(cfg, specs, model, a.plant, a.alpha, a.workers, eval_cfg, plant_seed=ps)
                agg = aggregate(rows)
                agg.update(rollout_s=time.time() - t0, train=info, set=set_name, plant=a.plant, alpha=a.alpha,
                           plant_seed=ps, seed=seed, tag=tag, model=model)
                name = result_name(tag, set_name, a.plant, a.alpha, ps, seed)
                json.dump(dict(summary=agg, episodes=rows), open(os.path.join(edir, name + '.json'), 'w'), indent=1)
                print(f'{name}: mean {agg["mean"]:.1f} min {agg["min"]:.1f} early {agg["early_frac"]:.3f} '
                      f'done {agg["done"]} rollout {agg["rollout_s"]:.0f} s')
                print('  by family:', {k: round(v, 1) for k, v in agg['by_family'].items()})
                print('  by d:', {k: round(v, 1) for k, v in agg['by_d'].items()}, ' by start:', {k: round(v, 1) for k, v in agg['by_start'].items()})
                print('  by day:', {k: round(v, 1) for k, v in agg['by_day'].items()})


if __name__ == '__main__':
    main()
