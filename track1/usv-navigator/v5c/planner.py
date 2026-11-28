"""Traversability (one definition: hull half-width, gap width, occupancy shadow),
0.5 m-grid Dijkstra cost-to-go J with predecessor back-tracking for the path, and the
path-blocked check (design.md v11 §3).
`d_c` = distance from a cell centre to the nearest occupied cell centre,
`d_sq` = distance from a cell centre to that nearest cell's square,
`nb_dsq` = max of `d_sq` over the 3x3 neighbourhood."""

import heapq
import math

import numpy as np

from gridmap import edt

N8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))


class Planner:
    def __init__(self, cfg, cell):
        self.cell = cell
        self.half = cell / 2.0
        self.half_diag = cell * math.sqrt(2.0) / 2.0
        self.hard = float(cfg["plan_hard_m"])
        self.gap_thr = float(cfg["gap_min_m"]) / 2.0 - 0.25
        self.shadow = float(cfg["shadow_m"])
        self.margin_m = float(cfg["plan_margin_m"])
        self.margin_min_m = float(cfg["plan_margin_min_m"])
        self.max_cells = int(cfg["plan_max_cells"])
        self.wide_max_cells = int(cfg["plan_wide_max_cells"])
        self.wide_left = int(cfg["plan_wide_max_per_episode"])
        self.c_pref = float(cfg["plan_c_pref"])
        self.lam_c = float(cfg["plan_lambda_c"])
        self.lam_u = float(cfg["plan_lambda_u"])
        self.unreach_add = float(cfg["j_unreach_add"])
        self.snap = float(cfg["start_snap_m"])
        self.box = int(math.ceil((self.shadow + self.half_diag) / cell))     # 7 cells: EDT margin and the blocked-check box
        self.lookahead = int(round(float(cfg["block_lookahead_m"]) / cell))

    # --- the single traversability definition (design §3, conditions 1-3) ---
    def traversable(self, d_c, nb_dsq, unknown, shadow, hard):
        return np.logical_and(np.logical_and(d_c >= hard, nb_dsq >= self.gap_thr),
                              np.logical_not(np.logical_and(unknown, d_c < shadow)))

    def d_sq_from(self, di, dj):
        """distance from a cell centre to the square of the cell offset (di, dj) cells away."""
        return np.hypot(np.maximum(np.abs(di) * self.cell - self.half, 0.0),
                        np.maximum(np.abs(dj) * self.cell - self.half, 0.0))

    # --- the three terms on a local window: the same EDT / 3x3 rule as plan() (blocked check) ---
    def terms_map(self, occ, unknown, grid, i0, i1, j0, j1, shadow, hard=None):
        """(d_c, nb_dsq, unknown, trav) for cells [i0:i1, j0:j1], computed on the window widened by
        `box` cells so every cell sees occupancy up to shadow_m + half_diag away."""
        wi0, wi1 = max(0, i0 - self.box), min(grid.nx, i1 + self.box)
        wj0, wj1 = max(0, j0 - self.box), min(grid.ny, j1 + self.box)
        dist, ni, nj = edt(occ[wi0:wi1, wj0:wj1])
        ai = np.arange(dist.shape[0])[:, None]
        bj = np.arange(dist.shape[1])[None, :]
        dsq = self.d_sq_from(ai - ni, bj - nj)
        dsq[~np.isfinite(dist)] = np.inf
        pad = np.pad(dsq, 1, mode="edge")
        nb = dsq.copy()
        for da in (0, 1, 2):
            for db in (0, 1, 2):
                np.maximum(nb, pad[da:da + dsq.shape[0], db:db + dsq.shape[1]], out=nb)
        crop = (slice(i0 - wi0, i1 - wi0), slice(j0 - wj0, j1 - wj0))
        d_c = dist[crop] * self.cell
        nb_dsq = nb[crop]
        unk = unknown[i0:i1, j0:j1]
        return d_c, nb_dsq, unk, self.traversable(d_c, nb_dsq, unk, shadow, self.hard if hard is None else hard)

    # --- Dijkstra cost-to-go ---
    def plan(self, occ, unknown, grid, ego, wp, R, hard=None):
        """design v18 A: the bbox window first; when it gives no path (and retries are left this
        episode) the window with the full y extent, then the same window with shadow_m 0.
        design v19 L1-a: with `hard`, one bbox attempt at that hard margin first."""
        if hard is not None:
            r = self._plan(occ, unknown, grid, ego, wp, R, False, self.shadow, hard)
            if r[0] is not None:
                return r
        r = self._plan(occ, unknown, grid, ego, wp, R, False, self.shadow)
        if r[0] is not None or self.wide_left <= 0:
            return r
        self.wide_left -= 1
        r = self._plan(occ, unknown, grid, ego, wp, R, True, self.shadow)
        if r[0] is None:
            r = self._plan(occ, unknown, grid, ego, wp, R, True, 0.0)
        return r

    def plan_escape(self, occ, unknown, grid, ego, wp, R, hard):
        """design v19 L1-a: (J, win, path, status), status "hard" (bbox at `hard`), "fallback"
        (plan() at the default margin) or "fail"."""
        r = self._plan(occ, unknown, grid, ego, wp, R, False, self.shadow, hard)
        if r[0] is not None:
            return r + ("hard",)
        r = self.plan(occ, unknown, grid, ego, wp, R)
        return r + ("fallback" if r[0] is not None else "fail",)

    def _plan(self, occ, unknown, grid, ego, wp, R, wide, shadow, hard=None):
        """Returns (J, win, path) or (None, None, None). J is the cost-to-go on the planning
        window `win = (i0, j0)` (fine-grid origin), unreached cells = J_max_finite + j_unreach_add.
        `wide`: y spans the whole grid, cap plan_wide_max_cells, no cut along ego -> wp."""
        cell = self.cell
        cap = self.wide_max_cells if wide else self.max_cells
        # design v15 D-4: the margin shrinks by 1 m from plan_margin_m (floor plan_margin_min_m)
        # until the window holds at most plan_max_cells cells
        def box(m, q):
            margin = int(math.ceil(m / cell))
            i0 = max(0, int(math.ceil((min(ego[0], q[0]) - margin * cell - grid.x0) / cell)))
            i1 = min(grid.nx - 1, int(math.floor((max(ego[0], q[0]) + margin * cell - grid.x0) / cell)))
            if wide:
                j0, j1 = 0, grid.ny - 1
            else:
                j0 = max(0, int(math.ceil((min(ego[1], q[1]) - margin * cell - grid.y0) / cell)))
                j1 = min(grid.ny - 1, int(math.floor((max(ego[1], q[1]) + margin * cell - grid.y0) / cell)))
            return i0, i1, j0, j1, (i1 - i0 + 1) * (j1 - j0 + 1)

        m = self.margin_m
        while True:
            i0, i1, j0, j1, n = box(m, wp)
            if n <= cap or m <= self.margin_min_m:
                break
            m = max(self.margin_min_m, m - 1.0)
        if wide and n > cap:      # design v18.2: plan_wide_max_cells is a hard cap, no wide attempt
            return None, None, None
        # still over the cap at the margin floor: the window is cut along ego -> wp, 1 m at a time,
        # and the cells of the window sides the wp lies beyond become extra sources seeded with
        # their straight-line distance to wp
        leg = math.hypot(wp[0] - ego[0], wp[1] - ego[1])
        reach = leg
        while not wide and n > self.max_cells:
            reach = max(0.0, reach - 1.0)
            f = reach / leg
            i0, i1, j0, j1, n = box(m, (ego[0] + f * (wp[0] - ego[0]), ego[1] + f * (wp[1] - ego[1])))
        cropped = reach < leg
        d_c, nb_dsq, unk, trav = self.terms_map(occ, unknown, grid, i0, i1 + 1, j0, j1 + 1, shadow, hard)
        H, W = d_c.shape
        mult = 1.0 + self.lam_c * np.maximum(0.0, 1.0 - (d_c - self.half_diag) / self.c_pref)
        cx = grid.x0 + cell * np.arange(i0, i1 + 1)
        cy = grid.y0 + cell * np.arange(j0, j1 + 1)
        gx, gy = np.meshgrid(cx, cy, indexing="ij")
        dw = np.hypot(gx - wp[0], gy - wp[1])
        src = (dw <= R - 0.5) & trav
        if not src.any():
            src = (dw <= R) & trav
        seed = np.zeros((H, W))
        if cropped:
            edge = np.zeros((H, W), dtype=bool)
            edge[0, :] |= wp[0] < cx[0]
            edge[-1, :] |= wp[0] > cx[-1]
            edge[:, 0] |= wp[1] < cy[0]
            edge[:, -1] |= wp[1] > cy[-1]
            edge &= trav & ~src
            seed[edge] = dw[edge]
            src |= edge
        if not src.any():
            return None, None, None
        # node costs: entering cell n costs step * mult[n] (+ lam_u * step if unknown)
        node = (mult + self.lam_u * unk).ravel().tolist()
        travf = trav.ravel().tolist()
        step = [cell, cell, cell, cell] + [cell * math.sqrt(2.0)] * 4
        J = [math.inf] * (H * W)
        pred = [-1] * (H * W)
        heap = []
        counter = 0
        seedf = seed.ravel()
        for f in np.nonzero(src.ravel())[0].tolist():
            J[f] = float(seedf[f])
            heap.append((J[f], counter, f))
            counter += 1
        heapq.heapify(heap)
        done = [False] * (H * W)
        while heap:
            j, _, f = heapq.heappop(heap)
            if done[f]:
                continue
            done[f] = True
            a, b = divmod(f, W)
            for k, (di, dj) in enumerate(N8):
                na, nb = a + di, b + dj
                if na < 0 or nb < 0 or na >= H or nb >= W:
                    continue
                g = na * W + nb
                if done[g] or not travf[g]:
                    continue
                if k >= 4 and not (travf[a * W + nb] and travf[na * W + b]):
                    continue
                nj = j + step[k] * node[g]
                if nj < J[g]:
                    J[g] = nj
                    pred[g] = f
                    heapq.heappush(heap, (nj, counter, g))
                    counter += 1
        Ja = np.array(J)
        finite = np.isfinite(Ja)
        unreach = float(Ja[finite].max()) + self.unreach_add
        Ja[~finite] = unreach
        Ja = Ja.reshape(H, W)
        # start cell, snapped within start_snap_m if the ego cell is not traversable
        a0 = int(round((ego[0] - cx[0]) / cell)); b0 = int(round((ego[1] - cy[0]) / cell))
        a0 = min(max(a0, 0), H - 1); b0 = min(max(b0, 0), W - 1)
        if not trav[a0, b0]:
            r = int(math.ceil(self.snap / cell))
            best, bd = None, math.inf
            for a in range(max(0, a0 - r), min(H, a0 + r + 1)):
                for b in range(max(0, b0 - r), min(W, b0 + r + 1)):
                    d = math.hypot(cx[a] - ego[0], cy[b] - ego[1])
                    if trav[a, b] and d <= self.snap and d < bd:
                        best, bd = (a, b), d
            if best is None:
                return None, None, None
            a0, b0 = best
        f = a0 * W + b0
        if not finite[f]:
            return None, None, None
        pts = []
        while f >= 0:
            a, b = divmod(f, W)
            pts.append((cx[a], cy[b]))
            f = pred[f]
        return Ja, (i0, j0, unreach), np.array(pts, dtype=float)

    # --- blocked check on the same traversability definition ---
    def blocked(self, path, k0, occ, unknown, grid):
        if path is None:
            return False
        seg = path[k0:k0 + self.lookahead + 1]
        ii = np.rint((seg[:, 0] - grid.x0) / self.cell).astype(np.intp)
        jj = np.rint((seg[:, 1] - grid.y0) / self.cell).astype(np.intp)
        i0, i1 = max(0, int(ii.min()) - 1), min(grid.nx, int(ii.max()) + 2)
        j0, j1 = max(0, int(jj.min()) - 1), min(grid.ny, int(jj.max()) + 2)
        _, _, _, trav = self.terms_map(occ, unknown, grid, i0, i1, j0, j1, self.shadow)
        a, b = ii - i0, jj - j0
        for k in range(len(seg) - 1):
            if not (trav[a[k], b[k]] and trav[a[k + 1], b[k + 1]]):
                return True
            if a[k] != a[k + 1] and b[k] != b[k + 1] and not (trav[a[k], b[k + 1]] and trav[a[k + 1], b[k]]):
                return True
        return False
