"""The privileged expert (LOS steering + nominal feedback linearisation + constrained allocation) and the
Driver wrapper that run_episode drives: warm-up perturbation, then the expert, with per-decision bookkeeping."""
from dataclasses import dataclass

import numpy as np
from usvsim.guide.dataset import ACTION_HI, ACTION_LO
from usvsim.guide.ego import ARM, DELTA_MAX, K_BOW, K_STERN, thruster_map
from usvsim.guide.samples import DECISION_S, wrap

from .plant import NOMINAL


@dataclass
class Gains:
    lookahead: float = 8.0
    k_psi: float = 0.8
    r_max: float = 0.6
    k_r: float = 2.0
    k_u: float = 1.0
    k_s: float = 0.35
    k_i: float = 0.03
    i_max: float = 0.3
    u_min: float = -0.6
    u_max: float = 1.9
    lam: float = 0.5
    delta_step: float = 0.35


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class Expert:
    privileged = True

    def __init__(self, gains=None, params=None):
        self.g = gains if gains is not None else Gains()
        self.p = dict(params if params is not None else NOMINAL)

    def bind(self, env):
        self.env = env
        tr = env.track
        # tangent of track point j = the guide's heading at j (integrate() moves along psi_j), so a
        # stopped guide's duplicated points still carry a valid tangent; the back extension uses psi_0
        self.head = np.concatenate([np.full(tr.n_back, env.path.poses[0, 2]), env.path.poses[:, 2]])
        self.tan = np.stack([np.cos(self.head), np.sin(self.head)], 1)
        self.I = 0.0
        self.prev_delta = float(env.vessel.act[1])
        self.last_wrench_cmd = (0.0, 0.0, 0.0)
        self.last_residual = (0.0, 0.0)
        self.last_demand = (0.0, 0.0)

    def takeover(self, actuator):
        self.I = 0.0
        self.prev_delta = float(actuator[1])

    def act(self, tick, state, actuator):
        env, g, p = self.env, self.g, self.p
        tr, d = env.track, env.d
        x, y, psi, u, v, r = [float(c) for c in state]
        # 1. station stretch and reference point
        s_c, s_a = tr.station(tick, d)
        s_ref = s_c + g.lam * (s_a - s_c)
        # 2. projection onto the recent track (up to the guide's current point)
        hi = tr._k(tick)
        lo = min(int(np.searchsorted(tr.s, s_c - 30.0)), hi)
        seg = tr.pts[lo:hi + 1]
        j = lo + int(np.argmin(np.hypot(seg[:, 0] - x, seg[:, 1] - y)))
        s_p = float(tr.s[j])
        t = self.tan[j]
        n = t[0] * (y - tr.pts[j, 1]) - t[1] * (x - tr.pts[j, 0])
        # 3. LOS steering
        ja = min(int(np.searchsorted(tr.s, s_p + g.lookahead)), hi)
        chi_d = self.head[ja] - np.arctan(n / g.lookahead)
        e_chi = float(wrap(chi_d - psi))
        r_d = _clip(g.k_psi * e_chi, -g.r_max, g.r_max)
        # 4. yaw inner loop: nominal dr equation solved for n
        dr_d = g.k_r * (r_d - r)
        n_d = p['izz'] * dr_d + p['N_r'] * r + p['N_rr'] * r * abs(r) + p['c_uv'] * u * v
        # 5. surge: nominal du equation solved for fx
        e_s = s_ref - s_p
        self.I = _clip(self.I + g.k_i * e_s * DECISION_S, -g.i_max, g.i_max)
        v_g = float(env.path.v[min(tick, env.path.n - 1)])
        u_d = _clip(v_g + g.k_s * e_s + self.I, g.u_min, g.u_max)
        du_d = g.k_u * (u_d - u)
        fx_d = p['mass'] * du_d + p['X_u'] * u + p['X_uu'] * u * abs(u) - p['c_vr'] * v * r
        self.last_demand = (fx_d, n_d)
        self.last_errors = (e_s, n, e_chi)
        # 6. allocation
        T, delta, T_bow = self.allocate(fx_d, n_d)
        out = np.array([T, delta, T_bow], np.float32)
        # 7.
        self.prev_delta = float(out[1])
        return out

    def allocate(self, fx_d, n_d):
        g, k_rev = self.g, self.p['k_rev']
        prev = self.prev_delta
        fy_s_d = -n_d / (2.0 * ARM)
        if fx_d < 0.0:
            delta_d = 0.0
        elif fx_d == 0.0 and fy_s_d == 0.0:
            delta_d = prev
        else:
            delta_d = float(np.arctan2(fy_s_d, fx_d))
        delta = _clip(prev + _clip(delta_d - prev, -g.delta_step, g.delta_step), -DELTA_MAX, DELTA_MAX)
        c, s = float(np.cos(delta)), float(np.sin(delta))
        if fx_d < 0.0:
            T = _clip(fx_d / (K_STERN * k_rev), -1.0, 0.0)
        elif abs(c) >= 0.2:
            T = _clip(fx_d / (K_STERN * c), -1.0, 1.0)
        else:
            T = _clip(fy_s_d / (K_STERN * s), -1.0, 1.0)
        T_eff = k_rev * T if T < 0.0 else T
        fy_s = K_STERN * T_eff * s
        T_bow = _clip((n_d + ARM * fy_s) / (ARM * K_BOW), -1.0, 1.0)
        fx_c, fy_c, n_c = thruster_map(T_eff, delta, T_bow)
        self.last_wrench_cmd = (float(fx_c), float(fy_c), float(n_c))
        self.last_residual = (fx_d - float(fx_c), n_d - float(n_c))
        return T, delta, T_bow


class Driver:
    """The one policy wrapper every episode is driven with. For the first `warmup_steps` decisions the
    expert's command is perturbed by a bias redrawn every 4 decisions; at decision `warmup_steps` the
    expert takes over from the achieved actuator state. Returns float32 commands, so the recorded action
    is exactly what the plant received."""
    privileged = True

    def __init__(self, expert, warmup_steps, rng, sigma=(0.3, 0.5, 0.4)):
        self.expert = expert
        self.warmup = int(warmup_steps)
        self.rng = rng
        self.sigma = np.asarray(sigma, float)
        self.bias = np.zeros(3)

    def bind(self, env):
        self.env = env
        self.expert.bind(env)
        self.visible, self.wrench_cmd, self.residual, self.states = [], [], [], []

    def act(self, tick, state, actuator):
        k = self.env.k
        if self.warmup > 0 and k == self.warmup:
            self.expert.takeover(actuator)
        a = self.expert.act(tick, state, actuator).astype(np.float64)
        if k < self.warmup:
            if k % 4 == 0:
                self.bias = self.rng.normal(0.0, self.sigma)
            a = np.clip(a + self.bias, ACTION_LO, ACTION_HI)
        self.states.append(np.asarray(state, float).copy())
        self.visible.append(bool(self.env.guide_in_frame()))
        self.wrench_cmd.append(self.expert.last_wrench_cmd)
        self.residual.append(self.expert.last_residual)
        return np.asarray(a, np.float32)
