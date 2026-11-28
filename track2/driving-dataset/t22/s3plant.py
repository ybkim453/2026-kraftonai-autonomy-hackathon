"""Scalar Sim (sim.py style) of freeA + the v9 candidate terms, each skipped when 0 so freeA is reproduced bit for bit.
Analysis copy only (not a submission). Terms:
  bl_d  azimuth backlash: d_act moves (rate-limited) only toward cmd -/+ bl_d when |cmd - d_act| > bl_d
  dz_T  stern thrust command dead-zone  sign(T) max(|T| - dz_T, 0)      (before the lag)
  dz_B  bow thrust command dead-zone    sign(B) max(|B| - dz_B, 0)      (before the lag)
  X_dd  surge drag of the turned azimuth  -X_dd u|u| sin(d)^2
  Y_uv  speed-proportional sway damping   -Y_uv |u| v
  t_u, N_uur, L_d, N_rrr as xmodel.py
"""
import math

import numpy as np

ARM = 1.2
K_STERN = 400.0
K_BOW = 150.0
DELTA_MAX = math.pi / 2
KEYS = ('mass', 'm_ay', 'izz', 'X_u', 'X_uu', 'Y_v', 'Y_vv', 'N_r', 'N_rr', 'c_vr', 'c_ur', 'c_uv', 'tau_T', 'rate_d',
        'k_rev', 'k_u_rev', 'X_u_rev', 'X_uu_rev', 'Y_vr', 'N_vr')
NEW = ('bl_d', 'dz_T', 'dz_B', 'X_dd', 'Y_uv', 't_u', 'N_uur', 'L_d', 'N_rrr')


def _dz(x, w):
    if not w:
        return x
    return math.copysign(max(abs(x) - w, 0.0), x)


class Sim:
    def __init__(self, p):
        self.p = {k: float(p[k]) for k in KEYS}
        self.p.update({k: float(p.get(k, 0.0)) for k in NEW})
        self.reset()

    def reset(self, initial_state=None):
        s = np.zeros(6) if initial_state is None else np.array(initial_state, float)
        self.x, self.y, self.psi, self.u, self.v, self.r = [float(c) for c in s]
        self.d_act = self.T_act = self.B_act = 0.0
        self.s = s
        return self.s.copy()

    def step(self, command, dt=0.05):
        p = self.p
        T_cmd, d_cmd, B_cmd = _dz(float(command[0]), p['dz_T']), float(command[1]), _dz(float(command[2]), p['dz_B'])
        d_cmd = min(max(d_cmd, -DELTA_MAX), DELTA_MAX)
        lim = p['rate_d'] * dt
        if p['bl_d']:
            e = d_cmd - self.d_act
            tgt = d_cmd - p['bl_d'] if e > p['bl_d'] else d_cmd + p['bl_d'] if e < -p['bl_d'] else self.d_act
            self.d_act += min(max(tgt - self.d_act, -lim), lim)
        else:
            self.d_act += min(max(d_cmd - self.d_act, -lim), lim)
        a = dt / p['tau_T'] if p['tau_T'] > dt else 1.0
        self.T_act += a * (T_cmd - self.T_act)
        self.B_act += a * (B_cmd - self.B_act)
        g = max(p['k_rev'] + p['k_u_rev'] * self.u, 0.0)
        T_eff = self.T_act * g if self.T_act < 0 else self.T_act
        if p['t_u'] and T_eff > 0:
            T_eff = T_eff * (1 - p['t_u'] * self.u)
        sd = math.sin(self.d_act)
        fy_s = K_STERN * T_eff * sd
        fy_b = K_BOW * self.B_act
        fx = K_STERN * T_eff * math.cos(self.d_act)
        lat = p['L_d'] * self.u * abs(self.u) * sd if p['L_d'] else 0.0
        fy = fy_s + fy_b + lat if p['L_d'] else fy_s + fy_b
        n = ARM * (fy_b - fy_s - lat) if p['L_d'] else ARM * (fy_b - fy_s)

        u, v, r, psi = self.u, self.v, self.r, self.psi
        dX = (p['X_u_rev'] - p['X_u']) * u + (p['X_uu_rev'] - p['X_uu']) * u * abs(u) if u < 0 else 0.0
        X = fx + p['c_vr'] * v * r - p['X_u'] * u - p['X_uu'] * u * abs(u) - dX
        if p['X_dd']:
            X = X - p['X_dd'] * u * abs(u) * sd * sd
        Y = fy - p['c_ur'] * u * r - p['Y_v'] * v - p['Y_vv'] * v * abs(v) - p['Y_vr'] * v * abs(r)
        if p['Y_uv']:
            Y = Y - p['Y_uv'] * abs(u) * v
        N = n - p['c_uv'] * u * v - p['N_r'] * r - p['N_rr'] * r * abs(r) - p['N_vr'] * r * abs(v)
        if p['N_rrr']:
            N = N - p['N_rrr'] * r ** 3
        if p['N_uur']:
            N = N - p['N_uur'] * u * u * r
        du = X / p['mass']
        dv = Y / (p['mass'] + p['m_ay'])
        dr = N / p['izz']
        cp, sp = math.cos(psi), math.sin(psi)
        self.x += dt * (u * cp - v * sp)
        self.y += dt * (u * sp + v * cp)
        self.psi += dt * r
        self.u += dt * du
        self.v += dt * dv
        self.r += dt * dr
        self.s = np.array([self.x, self.y, self.psi, self.u, self.v, self.r])
        return self.s


# Frozen S3 coefficients; generation uses the f050 coefficient stream.
import json
from pathlib import Path
from usvsim.guide import ego
from .plant import PARAM_KEYS

WIDTHS = ('bl_d', 'dz_T', 'dz_B')
TAG_WIDTH = 13
LO, HI = 0.5, 1.5
_full = json.loads((Path(__file__).resolve().parents[1] / 'configs/plant_s3.json').read_text())['params']
assert all(v == 0.0 for k, v in _full.items() if k not in KEYS + NEW)
S3 = {k: _full[k] for k in KEYS + NEW}


def params_for(kind, alpha, seed):
    p = dict(S3)
    if alpha > 0:
        rng = np.random.default_rng([seed, 1])
        f = {k: 1 + rng.uniform(-alpha, alpha) for k in PARAM_KEYS if k != 'c_ur'}
        f['c_ur'] = f['c_vr']
        for k in PARAM_KEYS:
            p[k] = S3[k] * f[k]
        p['X_u_rev'], p['X_uu_rev'] = p['X_u'], p['X_uu']
    if kind == 's3r':
        g = np.random.default_rng([seed, TAG_WIDTH]).uniform(LO, HI, size=3)
        for k, x in zip(WIDTHS, g):
            p[k] = S3[k] * x
    return p


def make_factory(kind, alpha, seed, ranges=None, log=False, plant_seed=0):
    assert ranges is None and not log and plant_seed == 0
    p = params_for(kind, alpha, seed)
    return (lambda: ego.SimPlant(Sim(p))), p
