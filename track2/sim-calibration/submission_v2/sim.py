"""Track 2-1 submission v2: the v1 model plus optional reverse-regime terms.

v1 (`../submission/sim.py`): nominal plant + azimuth rate limit, first-order thrust lag, quadratic
damping, free centripetal couplings, u v yaw moment, separate sway inertia, reverse-thrust gain.
v2 adds, each neutral at its default so the v1 trajectory is reproduced bit for bit:
  A1  speed-dependent reverse gain   T_eff = T max(k_rev + k_u_rev u, 0)   for T < 0
  A2  surge damping for u < 0        X_u_rev, X_uu_rev replace X_u, X_uu
  A3  cross damping                  -Y_vr v|r| in sway, -N_vr r|v| in yaw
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


def effective_thrust(p, T, u):
    """Reverse-thrust gain, linear in the current surge, on the lagged stern demand. Scalar or array."""
    return np.where(T < 0, T * np.maximum(p['k_rev'] + p['k_u_rev'] * u, 0.0), T)


def reverse_damping(p, u):
    """Extra surge damping that applies for u < 0 (the caller gates it: `if u < 0` scalar, np.where vector)."""
    return (p['X_u_rev'] - p['X_u']) * u + (p['X_uu_rev'] - p['X_uu']) * u * abs(u)


def accel(p, u, v, r, fx, fy, n, dX):
    """Body accelerations (du, dv, dr) from the wrench; dX = gated reverse_damping. Scalar or array."""
    du = (fx + p['c_vr'] * v * r - p['X_u'] * u - p['X_uu'] * u * abs(u) - dX) / p['mass']
    dv = (fy - p['c_ur'] * u * r - p['Y_v'] * v - p['Y_vv'] * v * abs(v) - p['Y_vr'] * v * abs(r)) / (p['mass'] + p['m_ay'])
    dr = (n - p['c_uv'] * u * v - p['N_r'] * r - p['N_rr'] * r * abs(r) - p['N_vr'] * r * abs(v)) / p['izz']
    return du, dv, dr


class Sim:
    def __init__(self, p):
        self.p = {k: float(p[k]) for k in PARAM_KEYS}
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
        T_cmd, d_cmd, B_cmd = float(command[0]), float(command[1]), float(command[2])

        d_cmd = min(max(d_cmd, -DELTA_MAX), DELTA_MAX)
        lim = self.rate_d * dt
        self.d_act += min(max(d_cmd - self.d_act, -lim), lim)
        a = dt / self.tau_T if self.tau_T > dt else 1.0
        self.T_act += a * (T_cmd - self.T_act)
        self.B_act += a * (B_cmd - self.B_act)
        g = max(self.k_rev + self.k_u_rev * self.u, 0.0)
        T_eff = self.T_act * g if self.T_act < 0 else self.T_act

        fy_s = K_STERN * T_eff * math.sin(self.d_act)
        fy_b = K_BOW * self.B_act
        fx = K_STERN * T_eff * math.cos(self.d_act)
        fy = fy_s + fy_b
        n = ARM * (fy_b - fy_s)

        u, v, r, psi = self.u, self.v, self.r, self.psi
        dX = reverse_damping(self.p, u) if u < 0 else 0.0
        du, dv, dr = accel(self.p, u, v, r, fx, fy, n, dX)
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
