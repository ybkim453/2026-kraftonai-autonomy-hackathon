import os, sys, json
import numpy as np
KIT = '../kit/track2-kit'
sys.path.insert(0, KIT)
from usvsim import data, metric

OUT = '_workspace/analysis_v5'
L = data.load('released')
ST = L.states
GROUPS = ['straight', 'accel_decel', 'turn', 'scurve', 'brake', 'lowspeed']
CH = ['position', 'heading', 'surge', 'yawrate']
MODELS = json.load(open(os.path.join(OUT, 'models.json')))
SHORT = {'submission': 'v1', 'submission_v2': 'v2', 'submission_diag_H160': 'H160',
         'submission_diag_a2H40': 'a2H40', 'submission_diag_a123H40': 'a123H40', 'submission_diag_a2H20': 'a2H20',
         'submission_diag_a123H60': 'a123H60', 'submission_diag_freea123H40': 'freeA123', 'submission_ens3': 'ens3',
         'submission_bag12': 'bag12', 'submission_v4_reg400': 'reg400'}
R = np.load(os.path.join(OUT, 'rollouts.npz'))
T_LOG = np.arange(ST.shape[1]) * 0.1


def current(i):
    s = ST[i]
    vg = (s[2:, :2] - s[:-2, :2]) / 0.2
    psi, u, v = s[1:-1, 2], s[1:-1, 3], s[1:-1, 4]
    vw = np.stack([u * np.cos(psi) - v * np.sin(psi), u * np.sin(psi) + v * np.cos(psi)], 1)
    return (vg - vw).mean(0)


CUR = np.array([current(i) for i in range(len(L))])


def add_current(traj):
    out = traj.copy()
    out[:, :, :2] += CUR[:, None, :] * T_LOG[None, :out.shape[1], None]
    return out


def chan_err(traj, ref):
    """(4, N, T) normalised capped per-sample errors and raw (unnormalised, uncapped) errors."""
    with np.errstate(invalid='ignore', over='ignore'):
        d = traj[..., 2] - ref[..., 2]
        raw = [np.linalg.norm(traj[..., :2] - ref[..., :2], axis=-1), np.abs(np.arctan2(np.sin(d), np.cos(d))),
               np.abs(traj[..., 3] - ref[..., 3]), np.abs(traj[..., 5] - ref[..., 5])]
        z = [np.clip(np.where(np.isfinite(r / metric.NORM[c]), r / metric.NORM[c], 3), 0, 3) for r, c in zip(raw, CH)]
    return np.array(z), np.array(raw)


def group_mean(x):  # x (..., N) -> dict
    return {g: x[..., L.rows(g)].mean(-1) for g in GROUPS}


def S_from(E, Eb):
    """E, Eb per-replay arrays (N,) -> S using group means of each."""
    return 100 * np.mean([np.clip(1 - E[L.rows(g)].mean() / Eb[L.rows(g)].mean(), 0, 1) for g in GROUPS])
