"""Grey-box cart double-pendulum state simulator (training/selection only, never exported).

    M(q) q'' + C(q, q') q' + dV/dq + D q' = B a,   q = (x [D], th1, th2) absolute angles, up = 0, clockwise (+x) positive.

Uniform rods (mass rho * l, centre at l / 2, inertia m l^2 / 12) on a cart of mass m0; X = s x, l_i = s L_i (L_i in D
from the labels).  Matrix entries follow the cart double-pendulum model of
https://apmonitor.com/do/index.php/Main/DoubleInvertedPendulum (h1..h8 with L_Ci = l_i / 2, I_i = m_i l_i^2 / 12).
V = g (h2 cos th1 + h3 cos th2) is maximal at upright.  Gauge: (rho, m0, b, d) and (s, g) are only identifiable as
ratios, so rho = s = 1 are fixed (FIXED) and g is g_eff in D/s^2.  Interface = model.StateDynamics:
forward(q, v, a, statics, e, push) -> (q', v'), v the backward-difference rate, q' = q + v' DT.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import model as M

DT = M.DT
SUBSTEPS = 4
X_STOP = 0.68            # D, conditional rail stop (design §2.1)
RESTITUTION = 0.3
INIT = dict(m0=2.0, g=20.0, d0=0.1, d1=0.002, d2=0.002, b=25.0)
FIXED = dict(rho=1.0, s=1.0)


def inv_softplus(y):
    return math.log(math.expm1(y))


class PhysSim(nn.Module):
    features = staticmethod(M.StateDynamics.features)

    def __init__(self, substeps=SUBSTEPS, x_stop=X_STOP, restitution=RESTITUTION, init=None):
        super().__init__()
        init = {**INIT, **(init or {})}
        self.raw = nn.ParameterDict({k: nn.Parameter(torch.tensor(inv_softplus(v))) for k, v in init.items()})
        for k, v in FIXED.items():
            self.register_buffer(k, torch.tensor(v))
        self.substeps, self.x_stop, self.restitution = substeps, x_stop, restitution

    def params(self):
        return {**{k: F.softplus(v) for k, v in self.raw.items()}, **{k: getattr(self, k) for k in FIXED}}

    @staticmethod
    def terms(q, statics, p):
        s = p["s"]
        l1, l2 = s * statics[:, 0], s * statics[:, 1]
        m1, m2 = p["rho"] * l1, p["rho"] * l2
        h = dict(h1=p["m0"] + m1 + m2, h2=(m1 / 2 + m2) * l1, h3=m2 * l2 / 2, h4=(m1 / 3 + m2) * l1 ** 2,
                 h5=m2 * l1 * l2 / 2, h6=m2 * l2 ** 2 / 3)
        c1, c2, c12 = torch.cos(q[:, 1]), torch.cos(q[:, 2]), torch.cos(q[:, 1] - q[:, 2])
        Mq = torch.stack([h["h1"], h["h2"] * c1, h["h3"] * c2,
                          h["h2"] * c1, h["h4"], h["h5"] * c12,
                          h["h3"] * c2, h["h5"] * c12, h["h6"]], 1).view(-1, 3, 3)
        return Mq, h

    def accel(self, q, w, a, statics, p=None):
        """q'' in (D, rad) units for instantaneous rates w (D/s, rad/s)."""
        p = self.params() if p is None else p
        Mq, h = self.terms(q, statics, p)
        s = p["s"]
        vx, w1, w2 = s * w[:, 0], w[:, 1], w[:, 2]
        s1, s2, s12 = torch.sin(q[:, 1]), torch.sin(q[:, 2]), torch.sin(q[:, 1] - q[:, 2])
        rhs = torch.stack([p["b"] * a + h["h2"] * s1 * w1 ** 2 + h["h3"] * s2 * w2 ** 2 - p["d0"] * vx,
                           -h["h5"] * s12 * w2 ** 2 + p["g"] * h["h2"] * s1 - p["d1"] * w1,
                           h["h5"] * s12 * w1 ** 2 + p["g"] * h["h3"] * s2 - p["d2"] * w2], 1)
        acc = torch.linalg.solve(Mq, rhs[..., None])[..., 0]
        return acc * torch.stack([1 / s, torch.ones_like(s), torch.ones_like(s)])

    def energy(self, q, w, statics, p=None):
        """Total energy T + V for instantaneous rates w."""
        p = self.params() if p is None else p
        Mq, h = self.terms(q, statics, p)
        qd = w * torch.stack([p["s"], torch.ones_like(p["s"]), torch.ones_like(p["s"])])
        T = 0.5 * torch.einsum("bi,bij,bj->b", qd, Mq, qd)
        return T + p["g"] * (h["h2"] * torch.cos(q[:, 1]) + h["h3"] * torch.cos(q[:, 2]))

    def stop(self, q, w):
        """|x| > x_stop while moving outward: x saturated, vx -> -restitution vx."""
        x, vx = q[:, 0], w[:, 0]
        hit = (x.abs() > self.x_stop) & (x * vx > 0)
        q = torch.cat([torch.where(hit, x.clamp(-self.x_stop, self.x_stop), x)[:, None], q[:, 1:]], 1)
        w = torch.cat([torch.where(hit, -self.restitution * vx, vx)[:, None], w[:, 1:]], 1)
        return q, w

    def integrate(self, q, w, a, statics, n, h, p=None):
        """n semi-implicit Euler substeps of size h on instantaneous rates (w <- w + h q''; q <- q + h w; stop)."""
        p = self.params() if p is None else p
        for _ in range(n):
            w = w + h * self.accel(q, w, a, statics, p)
            q, w = self.stop(q + h * w, w)
        return q, w

    def forward(self, q, v, a, statics, e=None, push=None):
        p = self.params()
        w = v + 0.5 * DT * self.accel(q, v, a, statics, p)      # backward-difference rate -> rate at t (assumption)
        q1, _ = self.integrate(q, w, a, statics, self.substeps, DT / self.substeps, p)
        v1 = (q1 - q) / DT
        if push is not None:
            v1 = v1 + push
            q1 = q + v1 * DT
        return q1, v1

    def linearize(self, q0, statics, eps=0.02):
        """Central finite-difference Jacobian (B, 6, 6) of z' = (w, q''(q, w, a = 0)) at z0 = (q0, 0)."""
        z0 = torch.cat([q0, torch.zeros_like(q0)], 1)
        a = torch.zeros(len(q0), dtype=q0.dtype, device=q0.device)
        f = lambda z: torch.cat([z[:, 3:], self.accel(z[:, :3], z[:, 3:], a, statics)], 1)
        cols = []
        for k in range(6):
            dz = torch.zeros_like(z0)
            dz[:, k] = eps
            cols.append((f(z0 + dz) - f(z0 - dz)) / (2 * eps))
        return torch.stack(cols, 2)

    def describe(self):
        return {k: float(v.detach()) for k, v in self.params().items()}


class Delayed(nn.Module):
    """delay = 1 wrapper for StateDynamics-style callers: step t uses a_{t-1} (the previous call's action; the
    first call after `reset` uses its own action)."""

    def __init__(self, sim):
        super().__init__()
        self.sim, self.prev = sim, None
        self.features = sim.features

    def reset(self):
        self.prev = None

    def forward(self, q, v, a, statics, e=None, push=None):
        use = a if self.prev is None or self.prev.shape != a.shape else self.prev
        self.prev = a
        return self.sim(q, v, use, statics, e, push)


def load(path, dev="cpu"):
    st = torch.load(path, map_location="cpu", weights_only=False)
    m = PhysSim(st["substeps"], st["x_stop"], st["restitution"])
    m.load_state_dict(st["phys"])
    m = m.to(dev).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, st


def eigs(J):
    return np.linalg.eigvals(J.detach().cpu().double().numpy())
