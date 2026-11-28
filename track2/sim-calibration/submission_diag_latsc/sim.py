"""Track 2-1 submission v10 (S3): the freeA model plus actuator non-linearities and two drag terms.

freeA (`../submission_diag_freea123H40/sim.py`): nominal plant + azimuth rate limit, first-order thrust lag,
quadratic damping, free centripetal couplings, u v yaw moment, separate sway inertia, reverse-thrust gain and the
optional reverse-regime terms. v10 adds, each skipped when its coefficient is 0 so freeA is reproduced bit for bit:
  bl_d  azimuth backlash: d_act moves (rate-limited) toward cmd -/+ bl_d only when |cmd - d_act| > bl_d
  dz_T  stern thrust command dead-zone   sign(T) max(|T| - dz_T, 0)   (before the lag)
  dz_B  bow thrust command dead-zone     sign(B) max(|B| - dz_B, 0)   (before the lag)
  X_dd  surge drag of the turned azimuth  -X_dd u|u| sin(d)^2
  Y_uv  speed-proportional sway damping   -Y_uv |u| v
Coefficients are read from `params.json` beside this file.
"""
import json
import math
import os

import numpy as np

ARM = 1.2
K_STERN = 400.0
K_BOW = 150.0
DELTA_MAX = math.pi / 2

PARAMS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params.json')
PARAM_KEYS = ('mass', 'm_ay', 'izz', 'X_u', 'X_uu', 'Y_v', 'Y_vv', 'N_r', 'N_rr',
              'c_vr', 'c_ur', 'c_uv', 'tau_T', 'rate_d', 'k_rev',
              'k_u_rev', 'X_u_rev', 'X_uu_rev', 'Y_vr', 'N_vr')
NEW_KEYS = ('bl_d', 'dz_T', 'dz_B', 'X_dd', 'Y_uv', 'logtau_rev', 'sat_T')
V13_KEYS = ('logtau_rev', 'sat_T')
ACCEL_SD = True


def _dz(x, w):
    if not w:
        return x
    return math.copysign(max(abs(x) - w, 0.0), x)


def effective_thrust(p, T, u):
    """Reverse-thrust gain, linear in the current surge, on the lagged stern demand. Scalar or array."""
    g = np.maximum(p['k_rev'] + p['k_u_rev'] * u, 0.0)
    if np.ndim(T) == 0:
        return T * g if T < 0 else T
    out = T.copy()
    mask = T < 0
    out[mask] = (T * g)[mask]
    return out


def reverse_damping(p, u):
    """Extra surge damping that applies for u < 0 (the caller gates it: `if u < 0` scalar, np.where vector)."""
    return (p['X_u_rev'] - p['X_u']) * u + (p['X_uu_rev'] - p['X_uu']) * u * abs(u)


def accel(p, u, v, r, fx, fy, n, dX, sd=0.0):
    """Body accelerations (du, dv, dr) from the wrench; dX = gated reverse_damping, sd = sin(d_act). Scalar or array."""
    X = fx + p['c_vr'] * v * r - p['X_u'] * u - p['X_uu'] * u * abs(u) - dX
    if p.get('X_dd'):
        X = X - p['X_dd'] * u * abs(u) * sd * sd
    Y = fy - p['c_ur'] * u * r - p['Y_v'] * v - p['Y_vv'] * v * abs(v) - p['Y_vr'] * v * abs(r)
    if p.get('Y_uv'):
        Y = Y - p['Y_uv'] * abs(u) * v
    N = n - p['c_uv'] * u * v - p['N_r'] * r - p['N_rr'] * r * abs(r) - p['N_vr'] * r * abs(v)
    return X / p['mass'], Y / (p['mass'] + p['m_ay']), N / p['izz']


class Sim:
    def __init__(self, p):
        self.p = {k: float(p[k]) for k in PARAM_KEYS}
        self.p.update({k: float(p.get(k, 0.0)) for k in NEW_KEYS})
        self.tau_T = self.p['tau_T']
        self.rate_d = self.p['rate_d']
        self.k_rev = self.p['k_rev']
        self.k_u_rev = self.p['k_u_rev']
        self.reset()

    def reset(self, initial_state=None):
        s = np.zeros(6) if initial_state is None else np.array(initial_state, float)
        self.x, self.y, self.psi, self.u, self.v, self.r = [float(c) for c in s]
        self.d_act = 0.0
        self.T_act = 0.0
        self.B_act = 0.0
        self.s = s
        return self.s.copy()

    def step(self, command, dt=0.05):
        p = self.p
        T_cmd, d_cmd, B_cmd = _dz(float(command[0]), p['dz_T']), float(command[1]), _dz(float(command[2]), p['dz_B'])

        if p['sat_T']:
            T_cmd = T_cmd / (1.0 + p['sat_T'] * abs(T_cmd))

        d_cmd = min(max(d_cmd, -DELTA_MAX), DELTA_MAX)
        lim = self.rate_d * dt
        b = p['bl_d']
        if b:
            e = d_cmd - self.d_act
            tgt = d_cmd - b if e > b else d_cmd + b if e < -b else self.d_act
            self.d_act += min(max(tgt - self.d_act, -lim), lim)
        else:
            self.d_act += min(max(d_cmd - self.d_act, -lim), lim)
        a = dt / self.tau_T if self.tau_T > dt else 1.0
        aT = a
        if p['logtau_rev'] and T_cmd < 0.0:
            tau = self.tau_T * math.exp(p['logtau_rev'])
            aT = dt / tau if tau > dt else 1.0
        self.T_act += aT * (T_cmd - self.T_act)
        self.B_act += a * (B_cmd - self.B_act)
        g = max(self.k_rev + self.k_u_rev * self.u, 0.0)
        T_eff = self.T_act * g if self.T_act < 0 else self.T_act

        sd = math.sin(self.d_act)
        fy_s = K_STERN * T_eff * sd
        fy_b = K_BOW * self.B_act
        fx = K_STERN * T_eff * math.cos(self.d_act)
        fy = fy_s + fy_b
        n = ARM * (fy_b - fy_s)

        u, v, r, psi = self.u, self.v, self.r, self.psi
        dX = reverse_damping(p, u) if u < 0 else 0.0
        du, dv, dr = accel(p, u, v, r, fx, fy, n, dX, sd)
        cp, sp = math.cos(psi), math.sin(psi)
        self.x += dt * (u * cp - v * sp)
        self.y += dt * (u * sp + v * cp)
        self.psi += dt * r
        self.u += dt * du
        self.v += dt * dv
        self.r += dt * dr
        self.s = np.array([self.x, self.y, self.psi, self.u, self.v, self.r])
        return self.s


def load_params(path=None):
    with open(path or PARAMS_PATH) as f:
        return json.load(f)['params']


def make_sim(config=None, seed=0):
    """`config` and `seed` are ignored: coefficients come from params.json and the model is deterministic."""
    return Sim(load_params())
