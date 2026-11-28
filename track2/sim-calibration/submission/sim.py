"""Track 2-1 submission: the nominal plant plus the mechanisms identified in the released logs.

Added to `usvsim/plant.py`: azimuth rate limit, first-order thrust lag (stern and bow), quadratic
damping on each axis, free centripetal couplings (+c_vr v r in surge, -c_ur u r in sway), a u v yaw
moment, a separate sway inertia and a reverse-thrust gain. Thruster map, kinematics and forward
Euler at 0.05 s are the plant's. Coefficients are read from `params.json` beside this file.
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
              'c_vr', 'c_ur', 'c_uv', 'tau_T', 'rate_d', 'k_rev')


def effective_thrust(p, T):
    """Reverse-thrust gain on the lagged stern demand. Scalar or array."""
    return np.where(T < 0, p['k_rev'] * T, T)


def accel(p, u, v, r, fx, fy, n):
    """Body accelerations (du, dv, dr) from the wrench. Scalar or array."""
    du = (fx + p['c_vr'] * v * r - p['X_u'] * u - p['X_uu'] * u * abs(u)) / p['mass']
    dv = (fy - p['c_ur'] * u * r - p['Y_v'] * v - p['Y_vv'] * v * abs(v)) / (p['mass'] + p['m_ay'])
    dr = (n - p['c_uv'] * u * v - p['N_r'] * r - p['N_rr'] * r * abs(r)) / p['izz']
    return du, dv, dr


class Sim:
    def __init__(self, p):
        self.p = {k: float(p[k]) for k in PARAM_KEYS}
        self.tau_T = self.p['tau_T']
        self.rate_d = self.p['rate_d']
        self.k_rev = self.p['k_rev']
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
        T_eff = self.k_rev * self.T_act if self.T_act < 0 else self.T_act

        fy_s = K_STERN * T_eff * math.sin(self.d_act)
        fy_b = K_BOW * self.B_act
        fx = K_STERN * T_eff * math.cos(self.d_act)
        fy = fy_s + fy_b
        n = ARM * (fy_b - fy_s)

        u, v, r, psi = self.u, self.v, self.r, self.psi
        du, dv, dr = accel(self.p, u, v, r, fx, fy, n)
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
