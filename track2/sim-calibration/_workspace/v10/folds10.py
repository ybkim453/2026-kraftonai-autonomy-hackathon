"""v10 batch fits for the GATE_V10 evaluation (design.md v10 core logic 3).

    python _workspace/v10/folds10.py [--procs 16]

Candidates freeA / S1 / S2 / S3 (fit.py variants free_krev_a123 / _s1 / _s2 / _s3) x schemes full, loro (12),
logo (6), seed (2), inner (outer LOGO group g x held-out row i outside g) = 294 fit.fit runs from x0_of(variant),
H 40, stride 10, objective 'vel' (no current). Dynamics = sim10.py. Writes fits10.json; one log line per fit.
The fold integrity checks run before any fit (and again in gate10.py).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(OUT, '..', '..'))
sys.path.insert(0, ROOT)
import fit as F                                        # noqa: E402

SIM10 = os.path.join(OUT, 'sim10.py')
CANDS = {'freeA': 'free_krev_a123', 'S1': 'free_krev_s1', 'S2': 'free_krev_s2', 'S3': 'free_krev_s3'}
SCHEMES = {'full': ('freeA', 'S3'), 'loro': ('freeA', 'S3'), 'logo': tuple(CANDS), 'seed': ('freeA', 'S3'),
           'inner': tuple(CANDS)}
N_JOBS = {'freeA': 81, 'S1': 66, 'S2': 66, 'S3': 81}
NAMES = list(F.LSET.names)
GROUPS = sorted(set(F.LSET.groups))
GROUP_ROWS = {g: [NAMES[i] for i in F.LSET.rows(g)] for g in GROUPS}
SUFFIX = {n: n.rsplit('_', 1)[1] for n in NAMES}


def jobs():
    out = []
    for scheme, cands in SCHEMES.items():
        for c in cands:
            if scheme == 'full':
                out.append(dict(cand=c, scheme=scheme, outer_group=None, train=list(NAMES), held_out=[]))
            elif scheme == 'loro':
                out += [dict(cand=c, scheme=scheme, outer_group=None, train=[m for m in NAMES if m != n], held_out=[n])
                        for n in NAMES]
            elif scheme == 'logo':
                out += [dict(cand=c, scheme=scheme, outer_group=g,
                             train=[m for m in NAMES if m not in GROUP_ROWS[g]], held_out=list(GROUP_ROWS[g]))
                        for g in GROUPS]
            elif scheme == 'seed':
                out += [dict(cand=c, scheme=scheme, outer_group=None, train=[m for m in NAMES if SUFFIX[m] == s],
                             held_out=[m for m in NAMES if SUFFIX[m] != s]) for s in sorted(set(SUFFIX.values()))]
            else:
                out += [dict(cand=c, scheme=scheme, outer_group=g,
                             train=[m for m in NAMES if m not in GROUP_ROWS[g] and m != n], held_out=[n])
                        for g in GROUPS for n in NAMES if n not in GROUP_ROWS[g]]
    for k, j in enumerate(out):
        j['index'] = k
        j['variant'] = CANDS[j['cand']]
    return out


def check_folds(js):
    """Fold integrity (design.md v10 core logic 3); AssertionError on the first violation."""
    allset = set(NAMES)
    for j in js:
        tr, ho = set(j['train']), set(j['held_out'])
        assert tr and not tr & ho and tr | ho <= allset, ('overlap/empty/unknown', j['cand'], j['scheme'])
        assert len(tr) == len(j['train']) and len(ho) == len(j['held_out']), ('duplicate row', j['cand'], j['scheme'])
    sfx = sorted(set(SUFFIX.values()))
    assert len(sfx) == 2, sfx
    for s in sfx:
        rows = [n for n in NAMES if SUFFIX[n] == s]
        assert len(rows) == 6 and sorted(F.LSET.groups[NAMES.index(n)] for n in rows) == GROUPS, ('seed split', s)
    for c in CANDS:
        mine = [j for j in js if j['cand'] == c]
        assert len(mine) == N_JOBS[c], ('job count', c, len(mine))
        by = {s: [j for j in mine if j['scheme'] == s] for s in SCHEMES}
        if c in SCHEMES['full']:
            assert len(by['full']) == 1 and sorted(by['full'][0]['train']) == sorted(NAMES), ('full', c)
        for s, nf in (('loro', 12), ('logo', 6), ('seed', 2)):
            if c not in SCHEMES[s]:
                assert not by[s], (s, c)
                continue
            fo = by[s]
            assert len(fo) == nf, (s, c, len(fo))
            assert sorted(sum((j['held_out'] for j in fo), [])) == sorted(NAMES), ('cover once', s, c)
            for j in fo:
                assert sorted(j['train']) == sorted(allset - set(j['held_out'])), ('train = complement', s, c)
                if s == 'loro':
                    assert len(j['held_out']) == 1, ('loro size', c)
                if s == 'logo':
                    assert sorted(j['held_out']) == sorted(GROUP_ROWS[j['outer_group']]), ('logo group', c)
                if s == 'seed':
                    assert len(j['held_out']) == 6 and len({SUFFIX[n] for n in j['held_out']}) == 1, ('seed fold', c)
        assert sorted(j['outer_group'] for j in by['logo']) == GROUPS, ('logo groups', c)
        for g in GROUPS:
            fo = [j for j in by['inner'] if j['outer_group'] == g]
            outside = [n for n in NAMES if n not in GROUP_ROWS[g]]
            assert sorted(sum((j['held_out'] for j in fo), [])) == sorted(outside), ('inner cover', c, g)
            for j in fo:
                assert not set(GROUP_ROWS[g]) & (set(j['train']) | set(j['held_out'])), ('inner leak', c, g)
                assert len(j['held_out']) == 1 and sorted(j['train']) == sorted(set(outside) - set(j['held_out'])), \
                    ('inner train', c, g)
                assert len(j['train']) == 9, ('inner size', c, g)


def job(j):
    t = time.time()
    rows = [NAMES.index(n) for n in j['train']]
    p, cost, nfev, status, _ = F.fit(rows, j['variant'], x0=F.x0_of(j['variant']), H=40)
    return dict(j, params={k: float(v) for k, v in p.items()}, cost=float(cost), nfev=int(nfev), status=int(status),
                seconds=time.time() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=16)
    a = ap.parse_args()
    js = jobs()
    check_folds(js)
    print('fold integrity ok: %d jobs (%s)' % (len(js), ', '.join('%s %d' % (c, N_JOBS[c]) for c in CANDS)), flush=True)
    F.use_sim(SIM10)
    t = time.time()
    res = []
    with Pool(a.procs) as pool:
        for r in pool.imap_unordered(job, js):
            res.append(r)
            print('%3d/%d %-5s %-5s %-12s held=%-40s cost=%.1f nfev=%d status=%d %.0f s' % (
                len(res), len(js), r['cand'], r['scheme'], r['outer_group'] or '-', ','.join(r['held_out']) or '-',
                r['cost'], r['nfev'], r['status'], r['seconds']), flush=True)
    res.sort(key=lambda r: r['index'])
    with open(os.path.join(OUT, 'fits10.json'), 'w') as f:
        json.dump(dict(sim=SIM10, sim_sha256=hashlib.sha256(open(SIM10, 'rb').read()).hexdigest(),
                       wall_seconds=time.time() - t, fits=res), f, indent=1)
    print('wrote fits10.json, %d fits, wall %.0f s' % (len(res), time.time() - t), flush=True)


if __name__ == '__main__':
    main()
