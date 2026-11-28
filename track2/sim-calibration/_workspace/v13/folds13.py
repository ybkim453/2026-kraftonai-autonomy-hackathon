"""v13 fixed S3/MC/BQ/MCBQ x full/LORO/LOGO/seed/nested-inner (324 fits).
Copied from v10/folds10.py; all fits start from structural x0, H40, stride10, velocity objective.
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
import fit13 as F                                        # noqa: E402

SIM13 = os.path.join(OUT, 'sim13.py')
CANDS = {'S3': 'free_krev_s3', 'RT': 'free_krev_v13_rt', 'SC': 'free_krev_v13_sc', 'RTSC': 'free_krev_v13_rtsc'}
SCHEMES = {s: tuple(CANDS) for s in ('full', 'loro', 'logo', 'seed', 'inner')}
N_JOBS = {c: 81 for c in CANDS}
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
    import integrity13
    integrity13.check()
    F.use_sim(SIM13)
    t = time.time()
    res = []
    with Pool(a.procs) as pool:
        for r in pool.imap_unordered(job, js):
            res.append(r)
            with open(os.path.join(OUT, 'fits13.partial.jsonl'), 'a') as checkpoint:
                checkpoint.write(json.dumps(r) + '\n')
            print('%3d/%d %-5s %-5s %-12s held=%-40s cost=%.1f nfev=%d status=%d %.0f s' % (
                len(res), len(js), r['cand'], r['scheme'], r['outer_group'] or '-', ','.join(r['held_out']) or '-',
                r['cost'], r['nfev'], r['status'], r['seconds']), flush=True)
    integrity13.check()
    res.sort(key=lambda r: r['index'])
    with open(os.path.join(OUT, 'fits13.json'), 'w') as f:
        json.dump(dict(sim=SIM13, sim_sha256=hashlib.sha256(open(SIM13, 'rb').read()).hexdigest(),
                       wall_seconds=time.time() - t, fits=res), f, indent=1)
    print('wrote fits13.json, %d fits, wall %.0f s' % (len(res), time.time() - t), flush=True)


if __name__ == '__main__':
    main()
