"""Sampling MPC: vectorised replica of usvnav.plant.Vessel.step over K candidate
(v, w) setpoints held for H ticks, costed against the local EDT (design.md §5)."""

import math

import numpy as np

from usvnav import plant as P

TWO_PI = 2.0 * math.pi
_MK = P.MASS * P.K_U
_IK = P.IZZ * P.K_R
_AB = P.ARM * P.K_BOW
_REV = P.REVERSE_MAX * P.K_STERN
_DT_M = P.SUB_DT / P.MASS
_DT_I = P.SUB_DT / P.IZZ


def rollout(state, pose, drift, v_cmd, w_cmd, H):
    """usvnav/plant.py:94-129 vectorised over candidates. `state` = (u_tw, v_tw, r, v_set, w_set).
    Returns X (K, H, 3): x, y, psi after each tick."""
    K = len(v_cmd)
    u = np.full(K, state[0]); v = np.full(K, state[1]); r = np.full(K, state[2])
    v_set = np.full(K, state[3]); w_set = np.full(K, state[4])
    x = np.full(K, pose[0]); y = np.full(K, pose[1]); psi = np.full(K, pose[2])
    dx, dy = float(drift[0]), float(drift[1])
    X = np.empty((K, H, 3))
    for t in range(H):
        v_set = v_set + np.minimum(np.maximum(v_cmd - v_set, -P.SLEW_V), P.SLEW_V)
        w_set = w_set + np.minimum(np.maximum(w_cmd - w_set, -P.SLEW_W), P.SLEW_W)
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
    return X


class MPC:
    def __init__(self, cfg, hull):
        self.w_cands = np.linspace(-P.W_MAX, P.W_MAX, int(cfg["w_cands_n"]))
        Vf, Wf = np.meshgrid(np.asarray(cfg["v_fwd"], dtype=float), self.w_cands, indexing="ij")
        Vr, Wr = np.meshgrid(np.asarray(cfg["v_rev"], dtype=float), self.w_cands, indexing="ij")
        self.V = np.concatenate([Vf.ravel(), Vr.ravel()]); self.W = np.concatenate([Wf.ravel(), Wr.ravel()])
        self.n_fwd = Vf.size
        self.H = int(cfg["horizon_ticks"])
        self.safety = float(cfg["safety_m"]); self.hit_m = float(cfg["hit_m"])
        self.W_pen = float(cfg["W_pen"])
        self.c_pref = float(cfg["c_pref"])
        self.w_clr = float(cfg["w_clr"]); self.w_path = float(cfg["w_path"])
        self.w_J = float(cfg["w_J"]); self.w_fuel = float(cfg["w_fuel"])
        self.W_coll = float(cfg["W_coll"]); self.L = float(cfg["j_lookahead_m"])
        self.w_head = float(cfg["w_head"]); self.path_look = float(cfg["path_lookahead_m"])
        L, Wd = float(hull[0]), float(hull[1])
        hs = float(cfg["hull_sample_m"])
        xs = np.linspace(-L / 2.0, L / 2.0, int(round(L / hs)) + 1)
        ys = np.linspace(-Wd / 2.0, Wd / 2.0, int(round(Wd / hs)) + 1)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        self.hx = gx.ravel(); self.hy = gy.ravel()
        K, S = len(self.V), len(self.hx)
        self.hull_mat = np.array([np.concatenate([self.hx, self.hy]), np.concatenate([-self.hy, self.hx])])
        self.brot = np.empty((K * self.H, 2 * S))
        self.btmp = np.empty((K, self.H, S))
        self.bii = np.empty((K, self.H, S), dtype=np.intp); self.bjj = np.empty((K, self.H, S), dtype=np.intp)

    def clearance(self, X, local):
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
        S = len(self.hx)
        cxs = (wx0 + cell * ni).ravel()
        cys = (wy0 + cell * nj).ravel()
        A = np.stack([np.cos(X[:, :, 2]), np.sin(X[:, :, 2])], axis=-1).reshape(K * H, 2)
        rot = self.brot[:K * H]
        np.matmul(A, self.hull_mat, out=rot)
        rot = rot.reshape(K, H, 2 * S)
        px, py = rot[:, :, :S], rot[:, :, S:]
        np.add(px, X[:, :, 0][:, :, None], out=px)
        np.add(py, X[:, :, 1][:, :, None], out=py)
        tmp, ii, jj = self.btmp[:K], self.bii[:K], self.bjj[:K]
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

    def cost(self, X, d, prev, Jwin, cell, grid, pose, path, k0, sl, wp):
        """design.md v13 §5. Returns (cost, hit_any, deep_any) per candidate. Near the path end
        (remaining length < path_lookahead_m + j_lookahead_m) the terminal term is w_J * |P_f - wp|
        and the heading term is 0 (v12)."""
        H = self.H
        hit = d <= self.hit_m
        hit_any = hit.any(axis=1)
        t_first = hit.argmax(axis=1) + 1
        c = np.where(hit_any, self.W_coll * (1.0 + (H - t_first) / H), 0.0)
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
        c = c + self.w_fuel * (((self.V[sl] - prev[0]) / P.V_MAX) ** 2 + ((self.W[sl] - prev[1]) / P.W_MAX) ** 2)
        return c, hit_any, (d <= 0.0).any(axis=1)

    def choose(self, state, pose, drift, prev, local, Jwin, path, k0, grid, wp):
        """design.md v11 §5 two-stage selection: (a) a forward candidate without `hit`
        exists -> cheapest of those; (b) all `hit` but not all `deep` -> cheapest of the
        45 forward candidates; (c) all `deep` -> add the 9 reverse candidates, cheapest of 54."""
        nf = self.n_fwd
        X = rollout(state, pose, drift, self.V[:nf], self.W[:nf], self.H)
        d = self.clearance(X, local)
        c, hit, deep = self.cost(X, d, prev, Jwin, local[2], grid, pose, path, k0, slice(0, nf), wp)
        if not hit.all():
            k = int(np.argmin(np.where(hit, np.inf, c)))
            return float(self.V[k]), float(self.W[k])
        if not deep.all():
            k = int(np.argmin(c))
            return float(self.V[k]), float(self.W[k])
        Xr = rollout(state, pose, drift, self.V[nf:], self.W[nf:], self.H)
        dr = self.clearance(Xr, local)
        cr, _, _ = self.cost(Xr, dr, prev, Jwin, local[2], grid, pose, path, k0, slice(nf, None), wp)
        k = int(np.argmin(np.concatenate([c, cr])))
        return float(self.V[k]), float(self.W[k])
