"""plan_v7 selection rule (_workspace/plan_v7/RULE_PREREG.md, fixed before training; read-only).
Nominal sim21 alpha 0, dev + final, 128 (set, index) keys. Baseline key score = mean over the v6 6 runs (`submission`
and `v3fresh`, seeds 0-2). Candidates k010 / k010_f050 / k010_cb use every seed 0-5 whose dev and final files both
exist; fewer than 6 runs -> no verdict. Eligible: delta > 0, paired-bootstrap 95 % CI lower bound > 0, d8 / d18 early
terminations per run <= the baseline's (2.833 / 0.333). SUBMIT_0230 = eligible 6-run candidate with the largest delta
(no 6-run candidate -> the existing decision k010). SUBMIT_1016 = the largest-delta eligible candidate other than
SUBMIT_0230, only if its delta is above SUBMIT_0230's 6-run delta. Logic of load / boot / early / summary from
paired_compare_v6.py. Prints the report; exit 0 regardless of the verdict (an input check failure raises)."""
import json
import os

import numpy as np

ROOT = '.'
EVAL = os.path.join(ROOT, '_workspace', 'eval')
BASE = ('submission', 'v3fresh')
K010 = 'submission_noisy_k010'
CANDS = (K010, 'submission_noisy_k010_f050', 'submission_noisy_k010_cb')
SETS = ('dev', 'final')
BASE_SEEDS = (0, 1, 2)
CAND_SEEDS = (0, 1, 2, 3, 4, 5)
NEED = 6
WATCH = [('final', 24), ('final', 31), ('final', 42)]
DESC = ('family', 'd', 'start', 'day', 'severity', 'scene')


def load(tag, seeds, plant='sim21'):
    """[{(set, index): row} per seed] for the seeds whose dev and final files both exist; asserts the condition and keys."""
    out = []
    for s in seeds:
        paths = [os.path.join(EVAL, f'{tag}_{st}_{plant}_a0_s{s}.json') for st in SETS]
        if not all(os.path.exists(p) for p in paths):
            continue
        rows = {}
        for st, p in zip(SETS, paths):
            d = json.load(open(p))
            m = d['summary']
            cond = (m['set'], m['plant'], m['alpha'], m.get('plant_seed') or 0, m['seed'], m['tag'])
            assert cond == (st, plant, 0.0, 0, s, tag), f'{p}: condition {cond}'
            keys = [(st, e['index']) for e in d['episodes']]
            assert len(keys) == len(set(keys)) == 64, f'{p}: {len(keys)} rows, {len(set(keys))} unique'
            rows.update({(st, e['index']): e for e in d['episodes']})
        out.append((s, rows))
    return out


def check_keys(runs, keys, ref, tag):
    for r in runs:
        assert sorted(r) == keys, f'{tag}: keys differ'
        for k in keys:
            assert tuple(r[k][c] for c in DESC) == tuple(ref[k][c] for c in DESC), f'{tag} {k}: episode condition differs'


def per_key(runs, keys):
    return np.array([np.mean([r[k]['score'] for r in runs]) for k in keys])


def early(runs):
    c = dict(d8=0, d13=0, d18=0, offset=0, other=0)
    for rows in runs:
        for r in rows.values():
            if r['done'] == 'horizon':
                continue
            if r['start'] == 'offset':
                c['offset'] += 1
            elif r['d'] in (8.0, 13.0, 18.0):
                c[f"d{int(r['d'])}"] += 1
            else:
                c['other'] += 1
    return c


def boot(diff, n=10000):
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    m = diff[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summary(runs, keys, base):
    sc = per_key(runs, keys)
    diff = sc - base
    dev = np.array([k[0] == 'dev' for k in keys])
    e = early(runs)
    return dict(n=len(runs), mean=float(sc.mean()), delta=float(diff.mean()), median=float(np.median(diff)), ci=boot(diff),
                delta_dev=float(diff[dev].mean()), delta_final=float(diff[~dev].mean()),
                run_means=[float(np.mean([r[k]['score'] for k in keys])) for r in runs], early=e,
                e8=e['d8'] / len(runs), e18=e['d18'] / len(runs),
                watch={f'{st}:{i}': ''.join('H' if r[(st, i)]['done'] == 'horizon' else 'x' for r in runs) for st, i in WATCH})


def main():
    base_runs = {t: load(t, BASE_SEEDS) for t in BASE}
    for t in BASE:
        assert [s for s, _ in base_runs[t]] == list(BASE_SEEDS), f'baseline {t}: seeds {[s for s, _ in base_runs[t]]}'
    ref = base_runs['submission'][0][1]
    keys = sorted(ref)
    assert len(keys) == 128
    brun = [r for t in BASE for _, r in base_runs[t]]
    check_keys(brun, keys, ref, 'baseline')
    base = per_key(brun, keys)
    b = summary(brun, keys, base)
    assert (round(b['e8'], 3), round(b['e18'], 3)) == (2.833, 0.333), f"baseline early per run {b['e8']}, {b['e18']}"
    res, seeds, runs_of = {}, {}, {}
    for tag in CANDS:
        lr = load(tag, CAND_SEEDS)
        if not lr:
            continue
        runs = [r for _, r in lr]
        check_keys(runs, keys, ref, tag)
        seeds[tag], runs_of[tag] = [s for s, _ in lr], runs
        res[tag] = summary(runs, keys, base)
    L = ['# v7 paired comparison (nominal sim21 alpha 0, dev + final, 128 keys; rule: plan_v7/RULE_PREREG.md)', '',
         f"baseline: {' + '.join(BASE)} = {len(brun)} runs per key; candidates: seeds 0-5, verdict only with {NEED} runs",
         'CI: paired bootstrap over the 128 keys (10,000, rng 0); exploratory, conditional on episode resampling. '
         'Several candidates against the same baseline (no multiplicity correction).', '',
         '| tag | runs (seeds) | mean | delta | median | 95 % CI | delta dev | delta final | run means | '
         'early d8/d13/d18/offset/other (sum) | d8 per run | d18 per run | final 24/31/42 |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    rows = [('baseline', b, '6 (0-2 x 2)')] + [(t, r, f"{r['n']} ({','.join(map(str, seeds[t]))})") for t, r in res.items()]
    for t, r, n in rows:
        e = r['early']
        L.append(f"| {t} | {n} | {r['mean']:.2f} | {r['delta']:+.3f} | {r['median']:+.3f} | "
                 f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | {r['delta_dev']:+.3f} | {r['delta_final']:+.3f} | "
                 f"{', '.join(f'{x:.2f}' for x in r['run_means'])} | {e['d8']}/{e['d13']}/{e['d18']}/{e['offset']}/{e['other']} | "
                 f"{r['e8']:.3f} | {r['e18']:.3f} | {' '.join(r['watch'].values())} |")
    L += ['', f"baseline early per run: d8 {b['e8']:.3f}, d18 {b['e18']:.3f}", '']
    elig, six = [], []
    for t in CANDS:
        if t not in res:
            L.append(f'{t}: not evaluated')
            continue
        r = res[t]
        if r['n'] < NEED:
            L.append(f"{t}: {r['n']} runs -- not 6 runs, no verdict (delta {r['delta']:+.3f})")
            continue
        assert r['n'] == NEED
        six.append(t)
        c = (r['delta'] > 0, r['ci'][0] > 0, r['e8'] <= b['e8'], r['e18'] <= b['e18'])
        L.append(f"{t}: delta {r['delta']:+.3f} > 0 {c[0]}; CI low {r['ci'][0]:+.3f} > 0 {c[1]}; "
                 f"d8/run {r['e8']:.3f} <= {b['e8']:.3f} {c[2]}; d18/run {r['e18']:.3f} <= {b['e18']:.3f} {c[3]} "
                 f"-> {'ELIGIBLE' if all(c) else 'not eligible'}")
        if all(c):
            elig.append(t)
    L.append('')
    if K010 in six:
        kd = per_key(runs_of[K010], keys)
        for t in six:
            if t == K010:
                continue
            diff = per_key(runs_of[t], keys) - kd
            ci = boot(diff)
            L.append(f"reference (not used in the verdict): {t} - {K010} (6 vs 6 runs) delta {diff.mean():+.3f} "
                     f"CI [{ci[0]:+.3f}, {ci[1]:+.3f}]; d8/run {res[t]['e8']:.3f} vs {res[K010]['e8']:.3f}")
        L.append('')
    elig.sort(key=lambda t: (-res[t]['delta'], CANDS.index(t)))
    L.append('eligible (delta order): ' + (', '.join(f"{t} {res[t]['delta']:+.3f}" for t in elig) or 'none'))
    if not six:
        s0230, why = K010, 'no 6-run candidate yet -> existing decision kept'
    elif elig:
        s0230, why = elig[0], 'largest-delta eligible 6-run candidate'
    else:
        s0230, why = None, (f"6-run candidates {six} but none eligible; RULE_PREREG does not cover this case -- "
                            f"user decision (existing decision {K010})")
    L.append(f"SUBMIT_0230: {s0230 or 'NONE'}  ({why})")
    if s0230 is None or s0230 not in six:
        L.append(f"SUBMIT_1016: NONE  (no 6-run delta for the 02:30 candidate)")
    else:
        rest = [t for t in elig if t != s0230]
        if rest and res[rest[0]]['delta'] > res[s0230]['delta']:
            L.append(f"SUBMIT_1016: {rest[0]}  (delta {res[rest[0]]['delta']:+.3f} > 02:30 candidate "
                     f"{res[s0230]['delta']:+.3f})")
        else:
            L.append(f"SUBMIT_1016: NONE  (no other eligible candidate above the 02:30 candidate's 6-run delta "
                     f"{res[s0230]['delta']:+.3f})")
    print('\n'.join(L))


if __name__ == '__main__':
    main()
