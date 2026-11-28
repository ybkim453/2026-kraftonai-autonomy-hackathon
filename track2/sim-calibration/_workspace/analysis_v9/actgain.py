"""Exogenous-input gain check on the equation error (wforce.npz): per region and per |input| bin,
w_r = a_B * nB + a_S * nS + c, where nB, nS are freeA's yaw accelerations from the bow and stern side forces
(ARM*KB*B/izz, -ARM*KS*T_eff*sin d/izz). a = fractional model gain error (truth gain = (1+a) model gain).
Inputs are exogenous (commands only) -> no feedback bias. Block-bootstrap CI over (replay, 10 s) blocks.
Same for w_v with sway accelerations."""
import json
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xmodel as X                                     # noqa: E402

P = X.full(json.load(open(os.path.join(X.ROOT, 'submission_diag_freea123H40', 'params.json')))['params'])
Z = np.load(os.path.join(HERE, 'wforce.npz'))
w, vel, Ts, ds, Bs = Z['w'], Z['vel'], Z['Ts'], Z['ds'], Z['Bs']
u = vel[..., 0]
g = np.maximum(P['k_rev'] + P['k_u_rev'] * u, 0.0)
Te = np.where(Ts < 0, Ts * g, Ts)
nB = X.ARM * X.KB * Bs / P['izz']
nS = -X.ARM * X.KS * Te * np.sin(ds) / P['izz']
m22 = P['mass'] + P['m_ay']
yB = X.KB * Bs / m22
yS = X.KS * Te * np.sin(ds) / m22
ok = np.zeros((12, 600), bool)
ok[:, 20:580] = True
rep = np.repeat(np.arange(12)[:, None], 600, 1)
blk = rep * 10 + np.arange(600)[None] // 60
cmd = X.CMD[:, 1::2]
ad = np.abs(ds)
REG = {
    'all': ok,
    'straight+accel': ok & np.isin(rep, [0, 1, 8, 9]),
    'turn+scurve': ok & np.isin(rep, [6, 7, 10, 11]),
    'lowspeed': ok & np.isin(rep, [4, 5]),
    'brake': ok & np.isin(rep, [2, 3]),
    '|d|<.1 u>1': ok & (ad < .1) & (u > 1),
    '|d|>=.3 u>.5': ok & (ad >= .3) & (u > .5),
    'u<0.3': ok & (np.abs(u) < .3),
    '|B|<.15': ok & (np.abs(Bs) < .15),
    '|B|>=.3': ok & (np.abs(Bs) >= .3),
}


def fitab(y, xs, m, boots=200, seed=0):
    A = np.column_stack([x[m] for x in xs] + [np.ones(m.sum())])
    b = np.linalg.lstsq(A, y[m], rcond=None)[0]
    rng = np.random.default_rng(seed)
    bl = blk[m]
    ub = np.unique(bl)
    idx = {k: np.where(bl == k)[0] for k in ub}
    bs = []
    for _ in range(boots):
        sel = np.concatenate([idx[k] for k in rng.choice(ub, len(ub))])
        bs.append(np.linalg.lstsq(A[sel], y[m][sel], rcond=None)[0])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return b, lo, hi


lines = ['equation-error gain check: truth gain = (1 + a) x freeA gain; 95 % block bootstrap CI']
for name, m in REG.items():
    b, lo, hi = fitab(w[..., 2], [nB, nS], m)
    b2, lo2, hi2 = fitab(w[..., 1], [yB, yS], m)
    lines.append('  %-15s n %5d  yaw: a_B %+.2f [%+.2f,%+.2f] a_S %+.2f [%+.2f,%+.2f] | sway: a_B %+.2f [%+.2f,%+.2f] a_S %+.2f [%+.2f,%+.2f]' % (
        name, m.sum(), b[0], lo[0], hi[0], b[1], lo[1], hi[1], b2[0], lo2[0], hi2[0], b2[1], lo2[1], hi2[1]))
print('\n'.join(lines))
open(os.path.join(HERE, 'actgain.txt'), 'w').write('\n'.join(lines) + '\n')

# 2D: speed bin x |input| bin, single-input regressions (other input as nuisance)
lines = ['2D bins: a_B (yaw) by |u| x |B|, and a_S (yaw) by |u| x |d|; n in ()']
ub = [(-9, .3), (.3, .8), (.8, 1.2), (1.2, 9)]
Bb = [(0, .05), (.05, .1), (.1, .15), (.15, .25), (.25, .45), (.45, 2)]
db = [(0, .03), (.03, .06), (.06, .1), (.1, .2), (.2, .4), (.4, .8), (.8, 2)]
for nm, xb, sig, other, bins in (('B', nB, np.abs(Bs), nS, Bb), ('S', nS, ad, nB, db)):
    for ch, yy, xx, oo in (('yaw', w[..., 2], xb, other), ('sway', w[..., 1], yB if nm == 'B' else yS, yS if nm == 'B' else yB)):
        lines.append(' a_%s %s' % (nm, ch) + ''.join('   |x| %.2f-%.2f' % b for b in bins))
        for lo_, hi_ in ub:
            cells = []
            for b0, b1 in bins:
                m = ok & (np.abs(u) >= lo_) & (np.abs(u) < hi_) & (sig >= b0) & (sig < b1)
                if m.sum() < 60:
                    cells.append('%16s' % '-')
                    continue
                b, l, h = fitab(yy, [xx, oo], m, boots=100)
                cells.append('%+.2f[%+.2f,%+.2f]' % (b[0], l[0], h[0]) + '*' if (l[0] > 0 or h[0] < 0) else '%+.2f[%+.2f,%+.2f] ' % (b[0], l[0], h[0]))
            lines.append('   u %4.1f-%-4.1f ' % (max(lo_, 0), min(hi_, 3)) + ' '.join(cells))
print('\n'.join(lines))
open(os.path.join(HERE, 'actgain.txt'), 'a').write('\n'.join(lines) + '\n')
