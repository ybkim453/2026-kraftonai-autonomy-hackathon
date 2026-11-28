"""Method 2/4: each candidate = freeA free set + extra keys; full fit + 12 LORO folds (start F.X0, extras 0).
Reports in-sample shooting cost, held-out shooting cost (2 s stride 1 s; 1 s stride 0.1 s), gate scores in-sample and
OOF (gate7.scores), b4 bin biases (cause7 bins) in-sample and OOF rows.

    python screen.py NAME=key1,key2 [...] [--procs 13] [--tag T]
NAME=base means no extras. Writes screen_<NAME>.json and appends screen.txt.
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
sys.path.insert(0, os.path.join(X.ROOT, '_workspace', 'v7'))
import gate7 as G                                      # noqa: E402
import cause7 as C7                                    # noqa: E402

N = 12
W40 = {i: X.make_W([i], 40, 10) for i in range(N)}
W20 = {i: X.make_W([i], 20, 1) for i in range(N)}


def job(a):
    name, extras, hold = a
    rows = [k for k in range(N) if k != hold]
    drop = [k[1:] for k in extras if k.startswith('-')]
    free = [k for k in X.BASE_FREE if k not in drop] + [k for k in extras if not k.startswith('-')]
    p, c, nf, st = X.fit(rows, free)
    out = dict(hold=hold, params={k: float(v) for k, v in p.items()}, cost=c, nfev=int(nf), status=int(st))
    if hold >= 0:
        out['ho40'] = X.cost(p, W40[hold], 40)
        out['ho20'] = X.cost(p, W20[hold], 20)
    else:
        out['in40'] = c
        out['in20'] = sum(X.cost(p, W20[i], 20) for i in range(N))
        out['in40_rows'] = [X.cost(p, W40[i], 40) for i in range(N)]
    return out


def c7_pred(p):
    p = X.full(p)
    return X.windows(p, C7.W, X.actuators(p, X.CMD), 2 * C7.K)[:, -1]


def evaluate(name, extras, procs=13):
    t = time.time()
    with Pool(procs) as pool:
        res = pool.map(job, [(name, extras, h) for h in [-1] + list(range(N))])
    full = res[0]
    folds = res[1:]
    pf = full['params']
    tr = X.rollout(pf)
    sc = G.scores(tr)
    otr = np.stack([X.rollout(fo['params'])[i] for i, fo in enumerate(folds)])
    osc = G.scores(otr)
    res_in = C7.MEAS - c7_pred(pf)
    ro = np.empty_like(res_in)
    for i, fo in enumerate(folds):
        m = C7.W[:, 0] == i
        ro[m] = C7.MEAS[m] - c7_pred(fo['params'])[m]
    out = dict(name=name, extras=extras, full=full, folds=folds,
               ho40=sum(f['ho40'] for f in folds), ho20=sum(f['ho20'] for f in folds),
               ho40_rows=[f['ho40'] for f in folds], ho20_rows=[f['ho20'] for f in folds],
               scores=sc, oof_scores=osc, bins=C7.stats(res_in), oof_bins=C7.stats(ro),
               rms_in=np.sqrt((res_in ** 2).mean(0)).tolist(), rms_oof=np.sqrt((ro ** 2).mean(0)).tolist(),
               extra_vals={k: pf[k] for k in extras if not k.startswith('-')},
               extra_folds={k: [f['params'][k] for f in folds] for k in extras if not k.startswith('-')},
               seconds=time.time() - t)
    json.dump(out, open(os.path.join(HERE, 'screen_%s.json' % name), 'w'), indent=1)
    return out


def line(o, b=None):
    s = '%-14s in40 %9.0f in20 %9.0f ho40 %9.0f ho20 %9.0f | S %6.2f %6.2f %6.2f | oof %6.2f %6.2f %6.2f' % (
        o['name'], o['full']['in40'], o['full']['in20'], o['ho40'], o['ho20'],
        o['scores']['S_proxy120'], o['scores']['S_win40_60'], o['scores']['S_position'],
        o['oof_scores']['S_proxy120'], o['oof_scores']['S_win40_60'], o['oof_scores']['S_position'])
    if b is not None:
        s += ' | d_in40 %+6.2f%% d_ho40 %+6.2f%% d_ho20 %+6.2f%% nfold_ho40_better %d' % (
            100 * (o['full']['in40'] / b['full']['in40'] - 1), 100 * (o['ho40'] / b['ho40'] - 1),
            100 * (o['ho20'] / b['ho20'] - 1), sum(x < y for x, y in zip(o['ho40_rows'], b['ho40_rows'])))
    if o['extras']:
        s += ' | ' + ' '.join('%s=%.4g[%.3g,%.3g]' % (k, o['extra_vals'][k], min(o['extra_folds'][k]),
                                                    max(o['extra_folds'][k])) for k in o['extras'] if not k.startswith('-'))
    return s


def main():
    args = sys.argv[1:]
    procs = 13
    if '--procs' in args:
        i = args.index('--procs')
        procs = int(args[i + 1])
        del args[i:i + 2]
    bpath = os.path.join(HERE, 'screen_base.json')
    b = json.load(open(bpath)) if os.path.exists(bpath) else None
    for spec in args:
        name, keys = spec.split('=', 1) if '=' in spec else (spec, spec)
        extras = [] if keys == 'base' else keys.split(',')
        o = evaluate(name, extras, procs)
        if name == 'base':
            b = o
        ln = line(o, b)
        print(ln, '(%.0f s)' % o['seconds'], flush=True)
        open(os.path.join(HERE, 'screen.txt'), 'a').write(ln + '\n')


if __name__ == '__main__':
    main()
