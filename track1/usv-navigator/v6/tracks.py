"""Moving-vessel tracker for 1-2 / 1-3 / 1-4 (design v15 D-1): nearest-neighbour gated
association in creation order (Bar-Shalom & Fortmann 1988), velocity from a centre history
baseline, moving = |v| >= trk_v_min, size from the current detection points. A track tuple is
(x, y, vx, vy, heading, L, W) in the world frame: a centred rectangle for 1-2/1-4, the observed
OBB plus the hidden-hull extension for 1-3. 1-3 tracks are output only with free-space violation
evidence on >= ev_need of the last ev_win_ticks ticks (design v16 E-4)."""

import math

import numpy as np

from usvnav.plant import DT


class Track:
    __slots__ = ("c", "t", "hist", "miss", "pts", "ev")

    def __init__(self, c, t, pts):
        self.c = c
        self.t = t
        self.hist = [(t, c)]
        self.miss = 0
        self.pts = pts
        self.ev = []


class Tracker:
    def __init__(self, cfg, mode):
        self.mode = mode
        self.gate = float(cfg["trk_gate_m"])
        self.miss_max = int(cfg["trk_miss_max"])
        self.window = int(cfg["trk_vel_window_13"] if mode == "1-3" else cfg["trk_vel_window"])
        self.v_min = float(cfg["trk_v_min"])
        self.n_max = int(cfg["trk_max"])
        self.hidden = float(cfg["trk_hidden_len_m"])
        self.L_min, self.W_min = 3.0, 1.2          # world.py:42 MOVING size floor
        self.ev_win = int(cfg["ev_win_ticks"])
        self.ev_need = int(cfg["ev_need"])
        self.gated = mode == "1-3"
        self.reset()

    def reset(self):
        self.tracks = []

    def update(self, dets, t, ego):
        """dets = [(cx, cy, pts, truncated, evidence)], t = tick. Returns the moving tracks nearest the
        ego (at most trk_max) as (track tuple, points of the last assigned detection); 1-3 tracks
        need >= ev_need evidence ticks within the last ev_win_ticks."""
        n = len(dets)
        free = np.ones(n, dtype=bool)
        dc = np.array([(d[0], d[1]) for d in dets], dtype=float).reshape(n, 2)
        for tr in self.tracks:
            tr.ev = [tau for tau in tr.ev if tau > t - self.ev_win]
            v = self._vel(tr)
            p = tr.c if v is None else (tr.c[0] + v[0] * (t - tr.t) * DT, tr.c[1] + v[1] * (t - tr.t) * DT)
            if n:
                dist = np.hypot(dc[:, 0] - p[0], dc[:, 1] - p[1])
                dist[~free] = np.inf
                k = int(np.argmin(dist))
            if n and dist[k] <= self.gate:
                free[k] = False
                cx, cy, pts, trunc, e = dets[k]
                if e:
                    tr.ev.append(t)
                tr.c = (cx, cy)
                tr.t = t
                tr.pts = pts
                tr.miss = 0
                if trunc:
                    tr.hist = []
                else:
                    tr.hist.append((t, tr.c))
                    if len(tr.hist) > self.window + 1:
                        del tr.hist[0]
            else:
                tr.miss += 1
        self.tracks = [tr for tr in self.tracks if tr.miss < self.miss_max]
        for k in np.nonzero(free)[0]:
            cx, cy, pts, trunc, e = dets[k]
            tr = Track((cx, cy), t, pts)
            if e:
                tr.ev.append(t)
            if trunc:
                tr.hist = []
            self.tracks.append(tr)
        out = []
        for tr in self.tracks:
            if tr.miss:
                continue
            if self.gated and len(tr.ev) < self.ev_need:
                continue
            v = self._vel(tr)
            if v is None or math.hypot(v[0], v[1]) < self.v_min:
                continue
            out.append((math.hypot(tr.c[0] - ego[0], tr.c[1] - ego[1]), self._shape(tr, v, ego), tr.pts))
        out.sort(key=lambda a: a[0])
        return [(s, pts) for _, s, pts in out[:self.n_max]]

    def _vel(self, tr):
        """(c_now - c_{-N}) / (N DT) once the history spans the window (design D-1 3); the actual
        tick span is used so a missed tick does not shorten the baseline."""
        if len(tr.hist) < self.window + 1:
            return None
        (t0, c0), (t1, c1) = tr.hist[0], tr.hist[-1]
        dt = (t1 - t0) * DT
        return ((c1[0] - c0[0]) / dt, (c1[1] - c0[1]) / dt)

    def _shape(self, tr, v, ego):
        sp = math.hypot(v[0], v[1])
        ux, uy = v[0] / sp, v[1] / sp
        nx, ny = -uy, ux
        dx, dy = tr.pts[:, 0] - tr.c[0], tr.pts[:, 1] - tr.c[1]
        a = dx * ux + dy * uy
        b = dx * nx + dy * ny
        a0, a1 = float(a.min()), float(a.max())
        b0, b1 = float(b.min()), float(b.max())
        if self.mode == "1-3":
            # D-1 4': the returns are the visible surface; the hull hides behind it, away from the ego
            if (ego[0] - tr.c[0]) * ux + (ego[1] - tr.c[1]) * uy < 0.0:
                a1 += self.hidden
            else:
                a0 -= self.hidden
        L, W = a1 - a0, b1 - b0
        am, bm = (a0 + a1) / 2.0, (b0 + b1) / 2.0
        L, W = max(L, self.L_min), max(W, self.W_min)
        x = tr.c[0] + am * ux + bm * nx
        y = tr.c[1] + am * uy + bm * ny
        return (x, y, v[0], v[1], math.atan2(v[1], v[0]), L, W)
