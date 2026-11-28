"""Method 1: freeA structure refit per region (window-start state), 2 s windows stride 0.2 s, weak prior to the
all-data fit, block bootstrap (replay x 10 s blocks). Reports coefficients and the region-averaged local Jacobian
of (du,dv,dr) wrt (u,v,r,T,d,B) -- region fit minus all-data fit at the same states.

    python regime.py [--boots 40] [--procs 14]
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xmodel as X                                     # noqa: E402

H, STRIDE, LAM, REL = 40, 2, 300.0, 0.5
FREE = os.environ.get("RFREE", ",".join(X.BASE_FREE)).split(",")
TAG = os.environ.get("RTAG", "")
WALL = X.make_W(range(12), H, STRIDE)
P0 = X.full(X.F.expand(np.array([]), []))
ACT0 = None


def feats(p):
    T, d, B = X.actuators(X.full({**P0, **p}), X.CMD)
    i, j = WALL[:, 0], WALL[:, 1]
    tk = 2 * j + 1
    return dict(u=X.ST[i, j, 3], r=X.ST[i, j, 5], T=T[i, tk], d=d[i, tk], B=B[i, tk], i=i, j=j)


def regions(f):
    u, d, T, i = f['u'], np.abs(f['d']), f['T'], f['i']
    R = {}
    for g in X.LSET.scoring_groups():
        R['grp:' + g] = np.isin(i, X.LSET.rows(g))
    R['spd:<0.3'] = np.abs(u) < 0.3
    R['spd:0.3-1.2'] = (u >= 0.3) & (u <= 1.2)
    R['spd:>1.2'] = u > 1.2
    R['dir:reverse'] = (T < 0) | (u < 0)
    R['dir:forward'] = (T > 0) & (u > 0.3)
    R['turn:|d|<.1,u>.5'] = (d < 0.1) & (u > 0.5)
    R['turn:.1-.5,u>.5'] = (d >= 0.1) & (d < 0.5) & (u > 0.5)
    R['turn:>=.5,u>.5'] = (d >= 0.5) & (u > 0.5)
    return R


def jac(p, S):
    """mean d(du,dv,dr)/d(u,v,r,T,d,B) over states S (n,6) by central differences."""
    p = X.full({**P0, **p})
    for k, ref in (('X_u_rev', 'X_u'), ('X_uu_rev', 'X_uu')):
        if k not in FREE:
            p[k] = p[ref]
    J = np.zeros((3, 6))
    h = np.array([1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4])
    for k in range(6):
        a, b = S.copy(), S.copy()
        a[:, k] += h[k]
        b[:, k] -= h[k]
        fa = np.array(X.deriv(p, *a.T))
        fb = np.array(X.deriv(p, *b.T))
        J[:, k] = ((fa - fb) / (2 * h[k])).mean(1)
    return J


def job(a):
    key, idx, seed, ref = a
    W = WALL[idx]
    if seed >= 0:
        rng = np.random.default_rng(seed)
        blk = WALL[idx, 0] * 10 + WALL[idx, 1] // 100
        ub = np.unique(blk)
        pick = rng.choice(ub, len(ub), replace=True)
        W = np.concatenate([WALL[idx][blk == b] for b in pick])
    sc = {k: max(abs(ref[k]), 1.0) * REL for k in FREE}
    p, c, nf, st = X.fit(None, FREE, start=ref, W=W, H=H, prior=(LAM, ref, sc))
    return key, seed, {k: float(p[k]) for k in FREE}, c, int(nf)


def main():
    boots = 40
    procs = 14
    a = sys.argv[1:]
    if '--boots' in a:
        boots = int(a[a.index('--boots') + 1])
    if '--procs' in a:
        procs = int(a[a.index('--procs') + 1])
    t = time.time()
    ref, c, nf, st = X.fit(range(12), FREE, W=WALL, H=H)
    ref = {k: float(ref[k]) for k in FREE}
    f = feats(ref)
    R = regions(f)
    jobs = []
    for key, m in R.items():
        idx = np.where(m)[0]
        for s in [-1] + list(range(boots)):
            jobs.append((key, idx, 1000 + s if s >= 0 else -1, ref))
    with Pool(procs) as pool:
        out = pool.map(job, jobs)
    T, d, B = X.actuators(X.full({**P0, **ref}), X.CMD)
    res = dict(ref=ref, ref_cost=c, regions={})
    for key, m in R.items():
        idx = np.where(m)[0]
        S = np.stack([X.ST[WALL[idx, 0], WALL[idx, 1], 3], X.ST[WALL[idx, 0], WALL[idx, 1], 4],
                      X.ST[WALL[idx, 0], WALL[idx, 1], 5], T[WALL[idx, 0], 2 * WALL[idx, 1] + 1],
                      d[WALL[idx, 0], 2 * WALL[idx, 1] + 1], B[WALL[idx, 0], 2 * WALL[idx, 1] + 1]], 1)
        Jr = jac(ref, S)
        pts = [o for o in out if o[0] == key and o[1] < 0][0]
        bs = [o for o in out if o[0] == key and o[1] >= 0]
        res['regions'][key] = dict(
            n=int(len(idx)), params=pts[2], cost=pts[3], boots=[o[2] for o in bs],
            J_ref=Jr.tolist(), J_fit=jac(pts[2], S).tolist(), J_boots=[jac(o[2], S).tolist() for o in bs],
            state_mean=S.mean(0).tolist(), state_absmean=np.abs(S).mean(0).tolist())
    json.dump(res, open(os.path.join(HERE, 'regime%s.json' % TAG), 'w'), indent=1)
    print('done %.0f s' % (time.time() - t))


if __name__ == '__main__':
    main()
