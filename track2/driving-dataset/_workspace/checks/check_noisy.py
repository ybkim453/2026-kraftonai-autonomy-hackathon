"""design.md NoisyExec verification (read-only). Exit 1 on any failed comparison.
  regress  CONFIG                   Noisy(sigma=0) on the replaced set == the v3 episode files (8 arrays, done, n_front, n_back;
                                    delta-saturated: within TOL) and its replay alignment passes
  dataset  SUB CONFIG TRACE         noise stream, exec = clip(label + sigma z), replay alignment, reuse sha256, seeds, budget
  seeds    SUB...                   regenerated datasets: spec seeds >= 5,000,000, no clash with v3 / evaluation seeds
  det      SUB_A TRACE_A SUB_B TRACE_B   two runs: manifests, all arrays, all traces equal"""
import glob
import hashlib
import json
import os
import re
import sys
from multiprocessing import Pool

import numpy as np

ROOT = '.'
sys.path.insert(0, ROOT)
from usvsim.guide import closedloop as C, dataset as F  # noqa: E402
from usvsim.guide.dataset import ACTION_HI, ACTION_LO  # noqa: E402
from usvsim.guide.ego import DELTA_MAX  # noqa: E402

from t22 import config, episode, scenarios  # noqa: E402
from t22.noisy import TAG_NOISE, Noisy, pick, sigma_of  # noqa: E402

ARRAYS = ('rgb', 'ego_motion', 'actuator_state', 'd_target', 'action', 'step', 'timestamp', 'reset')
CLASH = set(range(171)) | set(range(9000, 9064)) | set(range(20000, 20064))


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def _regress_one(args):
    cfg, entry = args
    spec = scenarios.specs(cfg)[entry['index']]
    assert spec.seed == entry['seed']
    ref = F.read_episode(os.path.join(ROOT, 'submission'), entry)
    env = episode.build(spec, cfg)
    pol = Noisy(episode.driver(spec, cfg), np.zeros(3), np.random.default_rng([spec.seed, TAG_NOISE]))
    r = C.run_episode(env, pol, record=True)
    r['records']['action'] = np.stack(pol.labels)
    rec, meta = episode.cut(r, np.array(env.q), np.array(env.es), np.array(env.en), np.array(pol.driver.visible), spec,
                            cfg, plant_params=env.plant_params, n_bodies=len(env.bodies))
    sat = bool(np.any(np.abs(ref['action'][:, 1]) >= DELTA_MAX - 1e-6))
    replay = _regress_replay(spec, cfg, pol, rec, meta)
    if rec is None:
        return dict(index=entry['index'], sat=sat, structural=True, exact=False, within_tol=False, maxdiff=None,
                    replay=replay, why='discarded')
    struct = {k: meta[k] == entry[k] for k in ('done', 'n_front', 'n_back', 'n')}
    struct.update({f'shape_{k}': rec[k].shape == ref[k].shape for k in ARRAYS})
    eq = {k: rec[k].shape == ref[k].shape and bool(np.array_equal(rec[k], ref[k])) for k in ARRAYS}
    maxdiff = {k: float(np.abs(rec[k].astype(np.float64) - ref[k]).max()) for k in ARRAYS
               if not eq[k] and rec[k].shape == ref[k].shape}
    within = all(k in TOL_KEYS and d <= TOL for k, d in maxdiff.items())
    return dict(index=entry['index'], sat=sat, structural=not all(struct.values()), exact=all(eq.values()),
                within_tol=within, maxdiff=maxdiff, replay=replay, why={k: v for k, v in struct.items() if not v})


# Allowed numeric difference on delta-saturated episodes: the v3 Driver keeps prev_delta = float32(+-pi/2)
# (1.5707963705), the wrapper syncs it to the applied float64 clip +-pi/2 (1.5707963268) -- 4.4e-8 apart, under one
# float32 ulp at pi/2 (1.19e-7). TOL = 1e-5 (about 84 ulp) leaves room for that offset to pass through the
# allocation and the plant; frames, d_target, step, timestamp and reset must stay identical.
TOL = 1e-5
TOL_KEYS = ('action', 'ego_motion', 'actuator_state')


def _regress_replay(spec, cfg, pol, rec, meta):
    """Replay alignment of the k=0 run: a fresh Driver (prev_delta synced from the take-over on) driven by the run's
    applied commands must reproduce every label, the recorded windows and the command feedback."""
    env = episode.build(spec, cfg)
    drv = episode.driver(spec, cfg)
    drv.bind(env)
    a_exec = np.stack(pol.a_exec)
    w = drv.warmup
    labs, ob = [], []
    while env.done is None:
        k = env.k
        obs = env.observe()
        s, act = env.vessel.s.copy(), env.vessel.act.copy()
        if k >= w:
            drv.expert.prev_delta = float(act[1])
        labs.append(drv.act(env.tick, s, act))
        ob.append({key: obs[key][-1] for key in ('rgb', 'ego_motion', 'actuator_state', 'd_target')})
        env.step(a_exec[k])
    labs = np.array(labs)
    res = dict(steps=env.k == len(a_exec), labels=np.array_equal(labs, np.stack(pol.labels)),
               exec_is_label=np.array_equal(a_exec, labs))
    if rec is not None:
        lo, hi = meta['n_front'], meta['steps'] - meta['n_back']
        ks = range(lo, hi)
        res['action'] = all(np.array_equal(rec['action'][t], labs[k]) for t, k in enumerate(ks))
        for key in ('rgb', 'ego_motion', 'actuator_state', 'd_target'):
            res[key] = all(np.array_equal(rec[key][t], ob[k][key]) for t, k in enumerate(ks))
        nxt = lambda a: np.array([a[0], np.clip(np.float64(a[1]), -DELTA_MAX, DELTA_MAX), a[2]], np.float32)
        res['command_feedback'] = all(np.array_equal(rec['actuator_state'][t + 1], nxt(a_exec[k]))
                                      for t, k in enumerate(ks) if t + 1 < len(rec['action']))
    res['ok'] = all(res.values())
    return res


def regress(cfg_path):
    cfg = config.load(cfg_path)
    R = pick(F.read_manifest(os.path.join(ROOT, cfg['noisy']['v3'])), cfg['noisy'], cfg['seed'])
    with Pool(16) as p:
        res = p.map(_regress_one, [(cfg, e) for e in R])
    plain = [r for r in res if not r['sat']]
    sat = [r for r in res if r['sat']]
    ok = (all(r['exact'] and r['replay']['ok'] for r in plain)
          and all(not r['structural'] and r['within_tol'] and r['replay']['ok'] for r in sat))
    print(f"k=0 regression on R ({len(R)} episodes): unsaturated {sum(r['exact'] for r in plain)}/{len(plain)} exact; "
          f"delta-saturated {len(sat)}: exact {sum(r['exact'] for r in sat)}, numeric difference within {TOL:g} "
          f"{sum(not r['exact'] and not r['structural'] and r['within_tol'] for r in sat)}, beyond {TOL:g} "
          f"{sum(not r['exact'] and not r['structural'] and not r['within_tol'] for r in sat)}, structural mismatch "
          f"{sum(r['structural'] for r in sat)}; replay alignment {sum(r['replay']['ok'] for r in res)}/{len(res)} "
          f"(saturated {sum(r['replay']['ok'] for r in sat)}/{len(sat)})")
    for r in res:
        if not r['exact'] or not r['replay']['ok']:
            print('  ', r)
    print('REGRESS PASS' if ok else 'REGRESS FAIL')
    return ok


def _align(args):
    sub, cfg, trace_dir, entry = args
    spec = scenarios.specs(cfg)[entry['index']]
    assert spec.seed == entry['seed']
    sigma = sigma_of(cfg['noisy']['k'])
    arr = F.read_episode(sub, entry)
    tr = np.load(os.path.join(trace_dir, 'trace', f"ep_{entry['index']:05d}.npz"))
    a_exec = tr['a_exec']
    env = episode.build(spec, cfg)
    drv = episode.driver(spec, cfg)
    drv.bind(env)
    zr = np.random.default_rng([spec.seed, TAG_NOISE])
    w = drv.warmup
    labs, zs, ob = [], [], []
    while env.done is None:
        k = env.k
        obs = env.observe()
        s, act = env.vessel.s.copy(), env.vessel.act.copy()
        if k >= w:
            drv.expert.prev_delta = float(act[1])
        labs.append(drv.act(env.tick, s, act))
        zs.append(zr.normal(size=3) if k >= w else np.zeros(3))
        ob.append({key: obs[key][-1] for key in ('rgb', 'ego_motion', 'actuator_state', 'd_target')})
        env.step(a_exec[k])
    labs, zs = np.array(labs), np.array(zs)
    lo, hi = entry['n_front'], entry['steps'] - entry['n_back']
    T = len(arr['action'])
    expect = np.clip(labs[w:].astype(np.float64) + sigma * zs[w:], ACTION_LO, ACTION_HI).astype(np.float32)
    res = dict(index=entry['index'], steps=env.k == entry['steps'] == len(a_exec), done=env.done == entry['done'],
               len=hi - lo == T, front_is_warmup=lo == w,
               z_regenerated=np.array_equal(zs, tr['z']),
               exec_is_clip_label_plus_noise=np.array_equal(a_exec[w:], expect),
               warmup_exec_is_driver=np.array_equal(a_exec[:w], labs[:w]),
               trace_labels=np.array_equal(labs, tr['label']))
    ks = range(lo, hi)
    res['action_is_label'] = all(np.array_equal(arr['action'][t], labs[k]) for t, k in enumerate(ks))
    for key in ('rgb', 'ego_motion', 'actuator_state', 'd_target'):
        res[key] = all(np.array_equal(arr[key][t], ob[k][key]) for t, k in enumerate(ks))
    nxt = lambda a: np.array([a[0], np.clip(np.float64(a[1]), -DELTA_MAX, DELTA_MAX), a[2]], np.float32)
    res['command_feedback'] = all(np.array_equal(arr['actuator_state'][t + 1], nxt(a_exec[k]))
                                  for t, k in enumerate(ks) if t + 1 < T)
    eq = np.all(a_exec[w:] == labs[w:], axis=1)
    clipped = np.any((expect != (labs[w:].astype(np.float64) + sigma * zs[w:]).astype(np.float32)), axis=1)
    res['exec_ne_label_some'] = bool(len(eq) == 0 or not eq.all())
    res['n_noisy'], res['exec_eq_label'], res['n_clipped'] = int(len(eq)), int(eq.sum()), int(clipped.sum())
    res['abs_diff_mean'] = np.abs(a_exec[w:].astype(np.float64) - labs[w:]).mean(0).tolist() if len(eq) else None
    res['ok'] = all(v for v in res.values() if isinstance(v, bool))
    return res


def _tag_uses():
    """Other uses of the noise / pick tags in t22/*.py (spec.rng(tag) or default_rng([seed, tag]))."""
    hits = []
    for f in sorted(glob.glob(os.path.join(ROOT, 't22', '*.py'))):
        if f.endswith('noisy.py'):
            continue
        for i, line in enumerate(open(f), 1):
            if re.search(r'rng\(\s*(10|12)\s*[,)]', line) or re.search(r'default_rng\(\[[^\]]*,\s*(10|12)\s*[\],]', line):
                hits.append(f'{os.path.basename(f)}:{i}: {line.strip()}')
    return hits


def dataset(sub, cfg_path, trace_dir):
    cfg = config.load(cfg_path)
    man = F.read_manifest(sub)
    ents = man['episodes']
    v3dir = os.path.join(ROOT, cfg['noisy']['v3'])
    v3 = [e for e in ents if e['source'] == 'v3']
    nz = [e for e in ents if e['source'] == 'noisy']
    ok = True
    same = sum(sha(os.path.join(sub, e['file'])) == sha(os.path.join(v3dir, e['source_file'])) for e in v3)
    print(f"reuse: {len(v3)} episodes, {sum(e['n'] for e in v3)} records; sha256 equal to the v3 file {same}/{len(v3)}; "
          f"assembly re-save identical {man['reuse']['resaved_identical']}, copied {len(man['reuse']['copied_original'])}")
    ok &= same == len(v3)
    with Pool(36) as p:
        res = p.map(_align, [(sub, cfg, trace_dir, e) for e in nz])
    bad = [r for r in res if not r['ok']]
    print(f"noise replay: {len(res) - len(bad)}/{len(res)} PASS (z regenerated from [seed, {TAG_NOISE}], exec == "
          f"float32(clip(label + sigma z)), warm-up exec == Driver output, action == noise-free label, obs windows, "
          f"command feedback alignment)")
    for r in bad:
        print('  FAIL', {k: v for k, v in r.items() if v is not True})
    ok &= not bad
    n_noisy = sum(r['n_noisy'] for r in res)
    print(f"exec != label (after warm-up): {n_noisy - sum(r['exec_eq_label'] for r in res)}/{n_noisy} decisions differ; "
          f"exec == label {sum(r['exec_eq_label'] for r in res)}, decisions with a clip {sum(r['n_clipped'] for r in res)}; "
          f"mean |exec - label| per channel {np.round(np.mean([r['abs_diff_mean'] for r in res if r['abs_diff_mean']], 0), 4).tolist()} "
          f"(sigma {np.round(sigma_of(cfg['noisy']['k']), 4).tolist()}, report only)")
    R = pick(F.read_manifest(v3dir), cfg['noisy'], cfg['seed'])
    fb = {f['index'] for f in man['fallback']}
    seeds_ok = {e['seed'] for e in nz} == {e['seed'] for e in R if e['index'] not in fb}
    hits = _tag_uses()
    print(f"seeds: noisy spec seeds == the replaced v3 seeds (intended) {seeds_ok}; fallback {sorted(fb)}; "
          f"tags {TAG_NOISE}/12 used elsewhere in t22: {hits or 'none'}")
    ok &= seeds_ok and not hits
    n_files = sum(len(F.read_episode(sub, e)['action']) for e in ents)
    print(f"budget: n_records {man['n_records']} (files {n_files}) <= 18000: {n_files <= 18000}; n_episodes {man['n_episodes']} "
          f"= {len(v3)} + {len(nz)}")
    ok &= n_files <= 18000 and man['n_records'] == n_files and man['n_episodes'] == len(v3) + len(nz) == 171
    print('DATASET PASS' if ok else 'DATASET FAIL')
    return ok


def seeds(subs):
    ok = True
    for sub in subs:
        man = F.read_manifest(sub)
        s = {e['seed'] for e in man['episodes']}
        n_files = sum(len(F.read_episode(sub, e)['action']) for e in man['episodes'])
        good = min(s) >= 5_000_000 and not (s & CLASH) and n_files <= 18000 and man['n_records'] == n_files
        print(f"{sub}: {len(s)} seeds, min {min(s)} max {max(s)}, clash {sorted(s & CLASH)}, n_episodes {man['n_episodes']}, "
              f"n_records {man['n_records']} (files {n_files}) -> {'PASS' if good else 'FAIL'}")
        ok &= good
    return ok


def det(sa, ta, sb, tb):
    ma, mb = F.read_manifest(sa), F.read_manifest(sb)
    ok = ma == mb
    print(f'manifest equal {ok}')
    for e in ma['episodes']:
        xa, xb = F.read_episode(sa, e), F.read_episode(sb, e)
        if not all(np.array_equal(xa[k], xb[k]) for k in ARRAYS):
            ok = False
            print(f"episode {e['file']} differs")
    fa = sorted(os.listdir(os.path.join(ta, 'trace')))
    fb = sorted(os.listdir(os.path.join(tb, 'trace')))
    ok &= fa == fb
    for f in fa:
        xa, xb = np.load(os.path.join(ta, 'trace', f)), np.load(os.path.join(tb, 'trace', f))
        if sorted(xa.files) != sorted(xb.files) or not all(np.array_equal(xa[k], xb[k]) for k in xa.files):
            ok = False
            print(f'trace {f} differs')
    print(f"{len(ma['episodes'])} episodes, {len(fa)} traces: {'DET PASS' if ok else 'DET FAIL'}")
    return ok


if __name__ == '__main__':
    cmd, *args = sys.argv[1:]
    ok = dict(regress=regress, dataset=dataset, det=det)[cmd](*args) if cmd != 'seeds' else seeds(args)
    sys.exit(0 if ok else 1)
