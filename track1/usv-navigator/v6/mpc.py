"""Sampling MPC: vectorised replica of usvnav.plant.Vessel.step over K candidate
(v, w) setpoints held for H ticks, costed against the local EDT (design.md §5), the exact
1-1 primitives (v15 D-2) and the moving-vessel tracks: a 2 s exact check plus a 6 s
hull-circle far check whose first-collision tick enters the cost as a soft penalty (v15 D-3)."""

import math

import numpy as np

from usvnav import plant as P
from usvnav.geometry import Circle

TWO_PI = 2.0 * math.pi
_MK = P.MASS * P.K_U
_IK = P.IZZ * P.K_R
_AB = P.ARM * P.K_BOW
_REV = P.REVERSE_MAX * P.K_STERN
_DT_M = P.SUB_DT / P.MASS
_DT_I = P.SUB_DT / P.IZZ


def rollout(state, pose, drift, v_cmd, w_cmd, H):
    """usvnav/plant.py:94-129 vectorised over candidates. `state` = (u_tw, v_tw, r, v_set, w_set).
    v_cmd / w_cmd are (K,) held setpoints or (K, H) per-tick commands (design v17 C-1).
    Returns X (K, H, 3): x, y, psi after each tick, and the end state (u, v, r) (K,) each."""
    K = len(v_cmd)
    u = np.full(K, state[0]); v = np.full(K, state[1]); r = np.full(K, state[2])
    v_set = np.full(K, state[3]); w_set = np.full(K, state[4])
    x = np.full(K, pose[0]); y = np.full(K, pose[1]); psi = np.full(K, pose[2])
    dx, dy = float(drift[0]), float(drift[1])
    X = np.empty((K, H, 3))
    for t in range(H):
        vc = v_cmd[:, t] if v_cmd.ndim == 2 else v_cmd
        wc = w_cmd[:, t] if w_cmd.ndim == 2 else w_cmd
        v_set = v_set + np.minimum(np.maximum(vc - v_set, -P.SLEW_V), P.SLEW_V)
        w_set = w_set + np.minimum(np.maximum(wc - w_set, -P.SLEW_W), P.SLEW_W)
        for _ in range(P.SUBSTEPS):
            # autopilot (plant.py:94-113); the two saturations collapse to one limit per candidate
            fx = P.X_U * v_set + _MK * (v_set - u)
            fx = np.where((v_set >= 0.0) & (fx < 0.0), 0.0, fx)
            n = P.N_R * w_set + _IK * (w_set - r)
            share = np.where(np.abs(u) < P.BOW_BELOW, 0.5, P.BOW_SHARE)
            T_bow = np.minimum(np.maximum(share * n / _AB, -1.0), 1.0)
            s = (_AB * T_bow - n) / P.ARM
            lim = np.where(fx < 0.0, _REV, P.K_STERN)
            mag = np.hypot(fx, s)
            scale = np.minimum(lim / np.maximum(mag, 1e-300), 1.0)
            c = fx * scale
            s = s * scale
            mag = np.minimum(mag, lim)
            sgn = np.where(c < 0.0, -1.0, 1.0)
            T_stern = sgn * mag / P.K_STERN
            delta = np.arctan2(s * sgn, np.abs(c))
            # thruster map (plant.py:67-70)
            ts = P.K_STERN * T_stern
            fy_stern = ts * np.sin(delta)
            fy_bow = P.K_BOW * T_bow
            fx_t = ts * np.cos(delta)
            # integrate (plant.py:123-129)
            cp, sp = np.cos(psi), np.sin(psi)
            x = x + (u * cp - v * sp + dx) * P.SUB_DT
            y = y + (u * sp + v * cp + dy) * P.SUB_DT
            psi = -np.mod(-(psi + r * P.SUB_DT) + math.pi, TWO_PI) + math.pi
            u = u + (fx_t - P.X_U * u) * _DT_M
            v = v + (fy_stern + fy_bow - P.Y_V * v) * _DT_M
            r = r + (P.ARM * (fy_bow - fy_stern) - P.N_R * r) * _DT_I
        X[:, t, 0] = x; X[:, t, 1] = y; X[:, t, 2] = psi
    return X, (u, v, r)


class HullSamples:
    """One subset of the hull sample grid with its work buffers for K candidates x H ticks."""

    def __init__(self, hx, hy, K, H):
        S = len(hx)
        self.hx, self.hy = hx, hy
        self.hull_mat = np.array([np.concatenate([hx, hy]), np.concatenate([-hy, hx])])
        self.brot = np.empty((K * H, 2 * S))
        self.btmp = np.empty((K, H, S))
        self.bii = np.empty((K, H, S), dtype=np.intp); self.bjj = np.empty((K, H, S), dtype=np.intp)


LOCAL_REACH = 8.3        # design appendix A §5: 2 s reach 4 + 1 + hull 1.8 + c_pref 1.5
HULL_R = math.hypot(1.5, 1.0)   # circumscribed hull circle (v15 D-3 far check)
BANK_REACH = LOCAL_REACH + 2.0  # design v18 B: shoreline edges farther than this from the hull centre add no cost


class MPC:
    def __init__(self, cfg, hull, mode, bank=None):
        self.bank = None if bank is None else np.asarray(bank, float)
        self.w_cands = np.linspace(-P.W_MAX, P.W_MAX, int(cfg["w_cands_n"]))
        Vf, Wf = np.meshgrid(np.asarray(cfg["v_fwd"], dtype=float), self.w_cands, indexing="ij")
        Vr, Wr = np.meshgrid(np.asarray(cfg["v_rev"], dtype=float), self.w_cands, indexing="ij")
        self.V = np.concatenate([Vf.ravel(), Vr.ravel()]); self.W = np.concatenate([Wf.ravel(), Wr.ravel()])
        self.n_fwd = Vf.size
        self.H = int(cfg["horizon_ticks"])
        self.safety = float(cfg["safety_m"]); self.hit_m = float(cfg["hit_m"])
        self.W_pen = float(cfg["W_pen"])
        self.c_pref = float(cfg["c_pref_mode"].get(mode, cfg["c_pref"]))
        self.reach = LOCAL_REACH - 1.5 + self.c_pref     # design v19 L3: selection radius follows c_pref
        self.w_clr = float(cfg["w_clr"]); self.w_path = float(cfg["w_path"])
        self.w_J = float(cfg["w_J"]); self.w_fuel = float(cfg["w_fuel"])
        self.W_coll = float(cfg["W_coll"]); self.L = float(cfg["j_lookahead_m"])
        self.w_head = float(cfg["w_head"]); self.path_look = float(cfg["path_lookahead_m"])
        self.trk_inflate = float(cfg["trk_inflate_m"]); self.n_near = int(cfg["trk_max_near"])
        self.n_far = int(cfg["trk_max_far"]); self.far_ticks = int(cfg["far_ticks"])
        self.far_growth = float(cfg["far_growth_mps"]); self.far_max = float(cfg["far_inflate_max"])
        self.W_long = float(cfg["W_long"])
        self.fb_near = float(cfg["fb_near_m"])
        self.smooth = cfg["smooth"].get(mode)
        self.guard = cfg["guard"].get(mode)
        self.guard_left = 0
        self.dynamic = cfg.get("dynamic_mode", {}).get(mode)
        if self.dynamic is not None:
            self.far_ticks = int(self.dynamic.get("far_ticks", self.far_ticks))
        self.nostop = bool(cfg["escape_nostop"])
        self.stop_row = (self.V == 0.0) & (self.W == 0.0)
        L, Wd = float(hull[0]), float(hull[1])
        hs = float(cfg["hull_sample_m"])
        xs = np.linspace(-L / 2.0, L / 2.0, int(round(L / hs)) + 1)
        ys = np.linspace(-Wd / 2.0, Wd / 2.0, int(round(Wd / hs)) + 1)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        hx, hy = gx.ravel(), gy.ravel()
        # design v16 E-2: the 13 x 9 grid split into its perimeter (40) and interior (77) points
        per = (np.abs(hx) == L / 2.0) | (np.abs(hy) == Wd / 2.0)
        K = len(self.V)
        self.per = HullSamples(hx[per], hy[per], K, self.H)
        self.inner = HullSamples(hx[~per], hy[~per], K, self.H)

    def samples(self, X, ss):
        """World coordinates (K, H, S) of the hull sample points of subset `ss` along the rollout."""
        K, H = X.shape[:2]
        S = len(ss.hx)
        A = np.stack([np.cos(X[:, :, 2]), np.sin(X[:, :, 2])], axis=-1).reshape(K * H, 2)
        rot = ss.brot[:K * H]
        np.matmul(A, ss.hull_mat, out=rot)
        rot = rot.reshape(K, H, 2 * S)
        px, py = rot[:, :, :S], rot[:, :, S:]
        np.add(px, X[:, :, 0][:, :, None], out=px)
        np.add(py, X[:, :, 1][:, :, None], out=py)
        return px, py

    def clearance(self, X, local, px, py, ss):
        """d (K, H): raw min over hull samples of the distance to the nearest occupied cell
        square (design v13 §5). For a sample p in cell C: exact point-to-square distance to the
        occupied cells of C's 3x3 neighbourhood (0 if C itself is occupied); when the 3x3 holds
        no occupied cell, the EDT estimate (distance to the square of C's nearest occupied cell,
        >= 0.29 m > hit_m). `local` = (x0, y0, cell, ni, nj, any_occ, shape, occ)."""
        wx0, wy0, cell, ni, nj, any_occ, shape, occ = local
        K, H = X.shape[:2]
        if not any_occ:
            return np.full((K, H), np.inf)
        nx, ny = shape
        cxs = (wx0 + cell * ni).ravel()
        cys = (wy0 + cell * nj).ravel()
        tmp, ii, jj = ss.btmp[:K], ss.bii[:K], ss.bjj[:K]
        inv, h = 1.0 / cell, cell / 2.0
        np.add(px, h - wx0, out=tmp); np.multiply(tmp, inv, out=tmp)
        np.clip(tmp, 0, nx - 1, out=tmp); np.copyto(ii, tmp, casting="unsafe")
        np.add(py, h - wy0, out=tmp); np.multiply(tmp, inv, out=tmp)
        np.clip(tmp, 0, ny - 1, out=tmp); np.copyto(jj, tmp, casting="unsafe")
        flat = ii * ny + jj
        nix, njx = ni.ravel().take(flat), nj.ravel().take(flat)
        # samples whose 3x3 holds an occupied cell: the Euclid-nearest occupied cell is within Chebyshev 1
        near = (np.abs(ii - nix) <= 1) & (np.abs(jj - njx) <= 1)
        # EDT estimate for every sample (exact when the nearest cell is the only candidate)
        dx = np.maximum(np.abs(px - cxs.take(flat)) - h, 0.0)
        dy = np.maximum(np.abs(py - cys.take(flat)) - h, 0.0)
        d = dx * dx + dy * dy
        if near.any():
            qx, qy = px[near], py[near]
            ci, cj = ii[near], jj[near]
            best = np.full(qx.shape, np.inf)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    a, b = ci + di, cj + dj
                    ok = (a >= 0) & (a < nx) & (b >= 0) & (b < ny)
                    a_c, b_c = np.clip(a, 0, nx - 1), np.clip(b, 0, ny - 1)
                    occ_n = occ[a_c, b_c] & ok
                    ex = np.maximum(np.abs(qx - (wx0 + cell * a_c)) - h, 0.0)
                    ey = np.maximum(np.abs(qy - (wy0 + cell * b_c)) - h, 0.0)
                    best = np.where(occ_n, np.minimum(best, ex * ex + ey * ey), best)
            d[near] = best
        return np.sqrt(d.min(axis=2))

    @staticmethod
    def _rect_dist(px, py, cx, cy, h, L, W):
        """Point-to-oriented-rectangle distance (geometry.py:97-122 projections on the body
        axes): hypot(max(|d.u| - L/2, 0), max(|d.v| - W/2, 0)), 0 inside."""
        c, s = np.cos(h), np.sin(h)
        dx, dy = px - cx, py - cy
        du = np.abs(dx * c + dy * s) - L / 2.0
        dv = np.abs(-dx * s + dy * c) - W / 2.0
        return np.hypot(np.maximum(du, 0.0), np.maximum(dv, 0.0))

    def clearance_shapes(self, pose, shapes, px, py):
        """d (K, H): 1-1 exact distance from the hull samples to the Rect / Circle primitives
        within LOCAL_REACH + radius of the hull centre (design v15 D-2)."""
        K, H = px.shape[:2]
        d = np.full((K, H), np.inf)
        for sh in shapes:
            if isinstance(sh, Circle):
                if math.hypot(sh.x - pose[0], sh.y - pose[1]) > self.reach + sh.r:
                    continue
                ds = np.maximum(np.hypot(px - sh.x, py - sh.y) - sh.r, 0.0)
            else:
                if math.hypot(sh.x - pose[0], sh.y - pose[1]) > self.reach + math.hypot(sh.length, sh.width) / 2.0:
                    continue
                ds = self._rect_dist(px, py, sh.x, sh.y, sh.heading, sh.length, sh.width)
            np.minimum(d, ds.min(axis=2), out=d)
        return d

    def clearance_bank(self, pose, px, py):
        """d (K, H): exact distance from the hull samples to the shoreline edges a_k -> a_k+1 (closed)
        within BANK_REACH of the hull centre (design v18 B; usvnav/geometry.py _seg_point_dist)."""
        a = self.bank
        ab = np.roll(a, -1, axis=0) - a
        den = np.maximum((ab * ab).sum(axis=1), 1e-12)
        p = np.array(pose[:2])
        t = np.clip(((p - a) * ab).sum(axis=1) / den, 0.0, 1.0)
        near = np.hypot(*(a + t[:, None] * ab - p).T) <= self.reach + 2.0
        d = np.full(px.shape[:2], np.inf)
        for (ax, ay), (bx, by), dd in zip(a[near], ab[near], den[near]):
            tt = np.clip(((px - ax) * bx + (py - ay) * by) / dd, 0.0, 1.0)
            ex = px - ax - tt * bx
            ey = py - ay - tt * by
            np.minimum(d, (ex * ex + ey * ey).min(axis=2), out=d)
        return np.sqrt(d)

    @staticmethod
    def _seg_dist(p, a, b):
        ab = (b[0] - a[0], b[1] - a[1])
        den = ab[0] * ab[0] + ab[1] * ab[1]
        t = 0.0 if den == 0.0 else min(1.0, max(0.0, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / den))
        return math.hypot(p[0] - a[0] - t * ab[0], p[1] - a[1] - t * ab[1])

    def _select(self, pose, tracks, horizon_s, reach_add, n_max):
        """Tracks whose constant-velocity segment over horizon_s comes within
        reach_add + L/2 of the hull centre, nearest first, at most n_max (v15 D-3)."""
        got = []
        for tr in tracks:
            x, y, vx, vy, h, L, W = tr
            dist = self._seg_dist(pose, (x, y), (x + vx * horizon_s, y + vy * horizon_s))
            if dist <= reach_add + L / 2.0:
                got.append((dist, tr))
        got.sort(key=lambda a: a[0])
        return [tr for _, tr in got[:n_max]]

    def clearance_tracks(self, pose, tracks, px, py):
        """d (K, H): hull-sample distance to each selected track's rectangle moved to
        c + v (k+1) DT at rollout tick k (sim.py:176-187: the hit at tick k+1 is judged against
        the vessel at that time), heading and size fixed, inflated by trk_inflate_m per side."""
        K, H = px.shape[:2]
        d = np.full((K, H), np.inf)
        sel = self._select(pose, tracks, H * P.DT, self.reach + 1.0, self.n_near)
        if not sel:
            return d
        tau = (np.arange(H) + 1.0) * P.DT
        for x, y, vx, vy, h, L, W in sel:
            cx = (x + vx * tau)[None, :, None]
            cy = (y + vy * tau)[None, :, None]
            ds = self._rect_dist(px, py, cx, cy, h, L + 2.0 * self.trk_inflate, W + 2.0 * self.trk_inflate)
            np.minimum(d, ds.min(axis=2), out=d)
        return d

    def far_check(self, X, end, drift, pose, tracks):
        """t_c (K,): the first tick in (H, H + far_ticks] at which the hull circle (HULL_R about
        the centre) meets a selected track's rectangle inflated by m(tau) = min(trk_inflate_m +
        far_growth_mps (tau - H DT), far_inflate_max); inf when none. The ego past H keeps its
        end state (u, v, r) and the drift: psi_k = psi_H + r k DT, x_k = x_H + sum (u cos psi -
        v sin psi + drift) DT (v15 D-3)."""
        K, H = X.shape[:2]
        tc = np.full(K, np.inf)
        F = self.far_ticks
        sel = self._select(pose, tracks, (H + F) * P.DT, P.V_MAX * F * P.DT + HULL_R + self.far_max, self.n_far)
        if not sel:
            return tc
        u, v, r = end
        k = np.arange(1, F + 1)
        psi = X[:, -1, 2][:, None] + r[:, None] * k[None, :] * P.DT
        ex = X[:, -1, 0][:, None] + np.cumsum((u[:, None] * np.cos(psi) - v[:, None] * np.sin(psi) + drift[0]) * P.DT, axis=1)
        ey = X[:, -1, 1][:, None] + np.cumsum((u[:, None] * np.sin(psi) + v[:, None] * np.cos(psi) + drift[1]) * P.DT, axis=1)
        tau = (H + k) * P.DT
        m = np.minimum(self.trk_inflate + self.far_growth * (tau - H * P.DT), self.far_max)
        hit = np.zeros((K, F), dtype=bool)
        for x, y, vx, vy, h, L, W in sel:
            cx = (x + vx * tau)[None, :]
            cy = (y + vy * tau)[None, :]
            hit |= self._rect_dist(ex, ey, cx, cy, h, L + 2.0 * m, W + 2.0 * m) <= HULL_R
        any_hit = hit.any(axis=1)
        tc[any_hit] = H + 1 + hit[any_hit].argmax(axis=1)
        return tc

    def terminal(self, X, Jwin, cell, grid):
        """J at the point L ahead of the hull centre at the horizon end (design.md §5);
        a non-traversable / unreached cell there falls back to the hull-centre cell."""
        J, (i0, j0, unreach) = Jwin
        H, W = J.shape
        def look(x, y):
            a = np.clip(np.floor((x - (grid.x0 + cell * i0)) / cell + 0.5).astype(np.intp), 0, H - 1)
            b = np.clip(np.floor((y - (grid.y0 + cell * j0)) / cell + 0.5).astype(np.intp), 0, W - 1)
            return J[a, b]
        xh, yh, ph = X[:, -1, 0], X[:, -1, 1], X[:, -1, 2]
        jf = look(xh + self.L * np.cos(ph), yh + self.L * np.sin(ph))
        jc = look(xh, yh)
        return np.where(jf >= unreach, jc, jf)

    def cost(self, X, d, t_c, prev, Jwin, cell, grid, pose, path, k0, sl, wp, fuel=None):
        """design.md v13 §5 + v15 D-3. Returns (cost, hit_any, deep_any) per candidate. Near the
        path end (remaining length < path_lookahead_m + j_lookahead_m) the terminal term is
        w_J * |P_f - wp| and the heading term is 0 (v12). c_long = W_long (1 - (t_c - H)/far_ticks)^2
        when the far check found a collision tick t_c, else 0. `fuel` (K,) replaces the first-command
        fuel term for the ramp candidates (design v17 C-1)."""
        H = self.H
        hit = d <= self.hit_m
        hit_any = hit.any(axis=1)
        t_first = hit.argmax(axis=1) + 1
        c = np.where(hit_any, self.W_coll * (1.0 + (H - t_first) / H), 0.0)
        fin = np.isfinite(t_c)
        c = c + np.where(fin, self.W_long * (1.0 - (np.where(fin, t_c, H) - H) / self.far_ticks) ** 2, 0.0)
        c = c + self.W_pen * (np.maximum(0.0, self.safety - d) ** 2).sum(axis=1)
        c = c + self.w_clr * np.maximum(0.0, self.c_pref - (d - self.hit_m).min(axis=1)) ** 2
        xh, yh, ph = X[:, -1, 0], X[:, -1, 1], X[:, -1, 2]
        if path is None:
            c = c + self.w_J * np.hypot(xh - pose[0], yh - pose[1])
        else:
            Rp = path[k0:k0 + 50]
            dpath = (X[:, :, None, 0] - Rp[None, None, :, 0]) ** 2 + (X[:, :, None, 1] - Rp[None, None, :, 1]) ** 2
            c = c + self.w_path * dpath.min(axis=2).mean(axis=1)
            if cell * (len(path) - 1 - k0) < self.path_look + self.L:
                c = c + self.w_J * np.hypot(xh + self.L * np.cos(ph) - wp[0], yh + self.L * np.sin(ph) - wp[1])
            else:
                c = c + self.w_J * self.terminal(X, Jwin, cell, grid)
                ref = path[min(k0 + int(round(self.path_look / cell)), len(path) - 1)]
                theta = np.arctan2(ref[1] - yh, ref[0] - xh)
                c = c + self.w_head * (1.0 - np.cos(ph - theta))
        if fuel is None:
            fuel = ((self.V[sl] - prev[0]) / P.V_MAX) ** 2 + ((self.W[sl] - prev[1]) / P.W_MAX) ** 2
        c = c + self.w_fuel * fuel
        return c, hit_any, (d <= 0.0).any(axis=1)

    def _dist(self, X, local, shapes, tracks, pose, ss):
        """d (K, H) = min(grid, bank, shapes, tracks) over the hull samples of subset `ss`."""
        px, py = self.samples(X, ss)
        d = self.clearance(X, local, px, py, ss)
        if self.bank is not None:
            d = np.minimum(d, self.clearance_bank(pose, px, py))
        if shapes:
            d = np.minimum(d, self.clearance_shapes(pose, shapes, px, py))
        if tracks:
            d = np.minimum(d, self.clearance_tracks(pose, tracks, px, py))
        return d

    def evaluate(self, state, pose, drift, prev, local, shapes, tracks, Jwin, path, k0, grid, wp, sl, seq=None):
        """Rollout of the candidates in `sl` (or of the command sequences `seq` = (Vs, Ws, fuel));
        d = min(grid, shapes, tracks) over the hull samples, then the cost with the far-check penalty.
        design v16 E-2: d from the 40 perimeter samples; candidates with d <= fb_near_m at any tick
        add the 77 interior samples."""
        if seq is None:
            X, end = rollout(state, pose, drift, self.V[sl], self.W[sl], self.H)
            fuel = None
        else:
            X, end = rollout(state, pose, drift, seq[0], seq[1], self.H)
            fuel = seq[2]
        d = self._dist(X, local, shapes, tracks, pose, self.per)
        rows = np.nonzero((d <= self.fb_near).any(axis=1))[0]
        if len(rows):
            d[rows] = np.minimum(d[rows], self._dist(X[rows], local, shapes, tracks, pose, self.inner))
        if tracks:
            t_c = self.far_check(X, end, drift, pose, tracks)
        else:
            t_c = np.full(len(X), np.inf)
        self._last_far = t_c
        return self.cost(X, d, t_c, prev, Jwin, local[2], grid, pose, path, k0, sl, wp, fuel)

    def smooth_seq(self, prev):
        """design v17 C-1: command sequences ramping from prev toward each of the 45 forward targets
        at dv / dw per tick, plus a hold of prev (row n_fwd). Returns (Vs (46, H), Ws (46, H), fuel (46,)),
        fuel = sum over the horizon of the squared normalised per-tick command changes (sim.py:233)."""
        k = np.arange(1, self.H + 1)
        dv, dw = self.smooth["dv"] * k, self.smooth["dw"] * k
        tv = np.append(self.V[:self.n_fwd], prev[0]); tw = np.append(self.W[:self.n_fwd], prev[1])
        Vs = prev[0] + np.clip(tv[:, None] - prev[0], -dv, dv)
        Ws = prev[1] + np.clip(tw[:, None] - prev[1], -dw, dw)
        fuel = ((np.diff(Vs, axis=1, prepend=prev[0]) / P.V_MAX) ** 2
                + (np.diff(Ws, axis=1, prepend=prev[1]) / P.W_MAX) ** 2).sum(axis=1)
        return Vs, Ws, fuel

    def choose_dynamic(self, state, pose, drift, prev, local, Jwin, path, k0, grid, wp, shapes, tracks):
        """Loop2: compare ramp/reactive commands and prefer a four-second conflict-free set.
        CV continuation is a heuristic; static/near hull checks remain the original rollout.
        """
        nf = self.n_fwd
        args = (state, pose, drift, prev, local, shapes, tracks, Jwin, path, k0, grid, wp)
        saved = None
        cutoff = float(self.dynamic["safe_s"]) / P.DT
        if self.smooth is not None and self.dynamic.get("preserve_safe", False):
            seq = self.smooth_seq(prev)
            cs, hs, ds = self.evaluate(*args, slice(0, nf), seq)
            far = self._last_far
            saved = (seq, cs, hs, ds, far)
            if not hs.all():
                k = int(np.argmin(np.where(hs, np.inf, cs)))
                v, w = float(seq[0][k, 0]), float(seq[1][k, 0])
                hold = v == prev[0] and w == prev[1] and abs(state[0]) < self.smooth["stop_v"]
                if far[k] > cutoff and not hold:
                    return v, w
        c, hit, deep = self.evaluate(*args, slice(0, nf))
        costs, hits, deeps, fars = [c], [hit], [deep], [self._last_far]
        vs, ws = [self.V[:nf]], [self.W[:nf]]
        if self.smooth is not None:
            if saved is None:
                seq = self.smooth_seq(prev)
                cs, hs, ds = self.evaluate(*args, slice(0, nf), seq)
                far = self._last_far
            else:
                seq, cs, hs, ds, far = saved
            # Preserve the low-speed hold escape rule from ordinary smooth selection.
            hold = (seq[0][:, 0] == prev[0]) & (seq[1][:, 0] == prev[1]) & (abs(state[0]) < self.smooth["stop_v"])
            cs = np.where(hold, np.inf, cs)
            costs.append(cs); hits.append(hs); deeps.append(ds); fars.append(far)
            vs.append(seq[0][:, 0]); ws.append(seq[1][:, 0])
        C, H, D, F = map(np.concatenate, (costs, hits, deeps, fars))
        cutoff = float(self.dynamic["safe_s"]) / P.DT
        good = (~H) & (F > cutoff) & np.isfinite(C)
        if not good.any():
            cr, hr, dr = self.evaluate(*args, slice(nf, None))
            C = np.r_[C, cr]; H = np.r_[H, hr]; D = np.r_[D, dr]; F = np.r_[F, self._last_far]
            vs.append(self.V[nf:]); ws.append(self.W[nf:])
            good = (~H) & (F > cutoff) & np.isfinite(C)
        if good.any():
            k = int(np.argmin(np.where(good, C, np.inf)))
        elif (~H & np.isfinite(C)).any():
            k = int(np.argmin(np.where(H, np.inf, C)))
        else:
            k = int(np.argmin(C))
        return float(np.concatenate(vs)[k]), float(np.concatenate(ws)[k])

    def choose(self, state, pose, drift, prev, local, Jwin, path, k0, grid, wp, shapes, tracks, escape=False):
        """design.md v11 §5 two-stage selection: (a) a forward candidate without `hit`
        exists -> cheapest of those; (b) all `hit` but not all `deep` -> cheapest of the
        45 forward candidates; (c) all `deep` -> add the 9 reverse candidates, cheapest of 54.
        design v17 C-1/C-2 (+ v17.1 G1): with a `smooth` entry for the mode, first the 46 ramp
        sequences; a non-`hit` one exists -> first command of the cheapest, unless that command equals
        prev (a hold; judged by value, since a target equal to prev gives the hold row) while
        |u| < stop_v; otherwise the selection above.
        design v19: `escape` -> the 45 forward + 9 reverse candidates without the ramp and G1; a `guard`
        entry skips the ramp while a track's CV segment is near (hold `hold` ticks)."""
        nf = self.n_fwd
        risk = False
        if self.smooth is not None and self.guard is not None:
            g = self.guard
            if self._select(pose, tracks, g["s"], g["m"], 1):
                self.guard_left = int(g["hold"])
            elif self.guard_left > 0:
                self.guard_left -= 1
            risk = self.guard_left > 0
        if escape:
            c, hit, deep = self.evaluate(state, pose, drift, prev, local, shapes, tracks, Jwin, path, k0, grid, wp, slice(0, nf))
            cr, hr, _ = self.evaluate(state, pose, drift, prev, local, shapes, tracks, Jwin, path, k0, grid, wp, slice(nf, None))
            C = np.concatenate([c, cr]); bad = np.concatenate([hit, hr])
            if self.nostop:
                bad = bad | self.stop_row
            if not bad.all():
                k = int(np.argmin(np.where(bad, np.inf, C)))
                return float(self.V[k]), float(self.W[k])
            if not hit.all():
                k = int(np.argmin(np.where(hit, np.inf, c)))
                return float(self.V[k]), float(self.W[k])
            if not deep.all():
                k = int(np.argmin(c))
                return float(self.V[k]), float(self.W[k])
            k = int(np.argmin(C))
            return float(self.V[k]), float(self.W[k])
        if self.dynamic is not None and self._select(pose, tracks, self.dynamic["look_s"], self.dynamic["reach_m"], 1):
            return self.choose_dynamic(state, pose, drift, prev, local, Jwin, path, k0, grid, wp, shapes, tracks)
        if self.smooth is not None and not risk:
            seq = self.smooth_seq(prev)
            cs, hs, _ = self.evaluate(state, pose, drift, prev, local, shapes, tracks, Jwin, path, k0, grid, wp, slice(0, nf), seq)
            if not hs.all():
                k = int(np.argmin(np.where(hs, np.inf, cs)))
                v, w = float(seq[0][k, 0]), float(seq[1][k, 0])
                if not (v == prev[0] and w == prev[1] and abs(state[0]) < self.smooth["stop_v"]):
                    return v, w
        c, hit, deep = self.evaluate(state, pose, drift, prev, local, shapes, tracks, Jwin, path, k0, grid, wp, slice(0, nf))
        if not hit.all():
            k = int(np.argmin(np.where(hit, np.inf, c)))
            return float(self.V[k]), float(self.W[k])
        if not deep.all():
            k = int(np.argmin(c))
            return float(self.V[k]), float(self.W[k])
        cr, _, _ = self.evaluate(state, pose, drift, prev, local, shapes, tracks, Jwin, path, k0, grid, wp, slice(nf, None))
        k = int(np.argmin(np.concatenate([c, cr])))
        return float(self.V[k]), float(self.W[k])
