"""Track 1 submission v2: world occupancy grid + global Dijkstra cost-to-go + plant-replica sampling MPC,
with moving-vessel tracks (design v15 D-1/D-3), exact 1-1 primitives (D-2) and fixed computation caps (D-4)."""

import json
import math

import numpy as np

from usvnav.geometry import Rect
from usvnav.plant import V_MAX, V_MIN, W_MAX, Vessel

from gridmap import MASK, OCC, UNSEEN, OccupancyGrid, edt
from mpc import MPC
from perception import Perception
from planner import Planner
from tracks import Tracker


def same_path(new, old):
    """design v19: the first min(40, len) points of `new` all lie within one cell (0.5 m) of one of
    the first 60 points of `old`."""
    a, b = new[:40], old[:60]
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    return bool((d.min(axis=1) <= 0.5).all())


class Agent:
    def __init__(self, config_path):
        with open(config_path) as f:
            self.cfg = json.load(f)
        self.perception = Perception(self.cfg)
        self.replica = None
        self.grid = None

    def reset(self, meta):
        cfg = self.cfg
        self.mode = meta["observation_mode"]
        self.moving_static = self.mode in cfg.get("moving_static_modes", [])
        self.waypoints = np.asarray(meta["waypoints"], dtype=float)
        self.radii = np.asarray(meta["arrival_radii"], dtype=float)
        self.grid = OccupancyGrid(meta["boundary"], cfg)
        self.planner = Planner(cfg, self.grid.cell)
        self.mpc = MPC(cfg, meta["hull"], self.mode, bank=meta["boundary"])
        self.occ_empty = np.zeros((self.grid.nx, self.grid.ny), dtype=bool)
        self.tracker = Tracker(cfg, self.mode)
        self.local_half = int(cfg["local_half_cells"])
        self.replan_min = int(cfg["replan_min_interval_ticks"])
        self.replan_wait = int(cfg["replan_wait_ticks"])
        self.dev_replan = float(cfg["dev_replan_m"])
        self.replan_extra_max = int(cfg["replan_extra_max"])
        self.mask_inflate = float(cfg["trk_mask_inflate_m"])
        n = int(self.mask_inflate / self.grid.cell)
        self.mask_offs = np.array([(a, b) for a in range(-n, n + 1) for b in range(-n, n + 1)
                                   if (a * a + b * b) * self.grid.cell ** 2 <= self.mask_inflate ** 2], dtype=np.intp)
        self.fsv_lag = int(cfg["fsv_lag_ticks"])
        self.scans = []
        self.extra_replans = 0
        self.replica = None
        self.J = None
        self.path = None
        self.path_k = 0
        self.last_plan_tick = -10 ** 9
        self.last_wp = -1
        self.seen_bodies = set()
        # design v19 L1: stall detection and escape (episode state)
        self.esc_on = self.mode in cfg["escape_modes"]
        self.stall_ticks = int(cfg["stall_ticks"]); self.stall_u = float(cfg["stall_u"])
        self.stall_r = float(cfg["stall_r"]); self.stall_trk = float(cfg["stall_trk_m"])
        self.stall_move = float(cfg["stall_move_m"]); self.stall_prog = int(cfg["stall_prog_cells"])
        self.esc_recover = float(cfg["esc_recover_m"]); self.esc_hard = float(cfg["escape_hard_m"])
        self.esc_ticks = int(cfg["escape_ticks"]); self.esc_max = int(cfg["escape_max"])
        self.hard_max = int(cfg["hard_max"])
        self.stall_n = 0; self.stall_pos = None; self.stall_path = None; self.stall_k = 0
        self.esc_used = 0; self.esc_streak = 0; self.esc_until = -1; self.esc_anchor = None; self.esc_noplan = False
        self.hard_wp = None; self.hard_used = 0

    def act(self, obs):
        try:
            a = self._act(obs)
        except Exception:
            a = (0.0, 0.0)
            if self.replica is not None:
                self.replica.step(a)
        return [a[0], a[1]]

    def _act(self, obs):
        pose = tuple(float(v) for v in obs["pose"])
        t = int(obs["t"])
        if self.replica is None:
            self.replica = Vessel(*pose)
        rep = self.replica
        state = (rep.u_tw, rep.v_tw, rep.r, rep.v_set, rep.w_set)
        vel = obs["vel"]
        dbx, dby = float(vel[0]) - rep.u_tw, float(vel[1]) - rep.v_tw
        c, s = math.cos(pose[2]), math.sin(pose[2])
        drift = (c * dbx - s * dby, s * dbx + c * dby)
        ego = (pose[0], pose[1])

        grid = self.grid
        if self.mode == "1-1":
            shapes, tracks, win, seen = self.perception.objects(grid, pose, obs["perception"], self.seen_bodies)
            grid.update(win, np.full(seen.shape, UNSEEN, dtype=np.uint8), seen)
            occ_plan = grid.occupied
            occ_mpc = self.occ_empty      # design v18 B: the shoreline enters the MPC as exact edges
        else:
            shapes = []
            if self.mode == "1-3":
                win, S, seen = self.perception.lidar(grid, pose, obs["perception"])
                r = np.asarray(obs["perception"], dtype=float)
                dets = self.perception.lidar_clusters(grid, pose, r)
                if len(self.scans) == self.fsv_lag:
                    ev = self.perception.scan_evidence(dets, pose, r, *self.scans[0])
                else:
                    ev = [False] * len(dets)
                self.scans.append((pose, r))
                self.scans = self.scans[-self.fsv_lag:]
                dets = [d + (e,) for d, e in zip(dets, ev)]
            else:
                win, S, seen, cls = self.perception.raster(grid, pose, obs["perception"])
                dets = [d + (False,) for d in self.perception.vessel_blobs(cls, pose)]
            out = self.tracker.update(dets, t, ego)
            tracks = [tr for tr, _ in out]
            s_occ = S == OCC
            s_plan = s_occ.copy()
            if tracks:
                ii, jj = [], []
                if self.mode == "1-3":
                    # design v16 E-3: release / mask only the cells within trk_mask_inflate_m of the observed points
                    for _, pts in out:
                        a, b = grid.cell_of(pts[:, 0], pts[:, 1])
                        ii.append((a[:, None] + self.mask_offs[:, 0]).ravel())
                        jj.append((b[:, None] + self.mask_offs[:, 1]).ravel())
                    ii, jj = np.concatenate(ii), np.concatenate(jj)
                    ok = (ii >= 0) & (ii < grid.nx) & (jj >= 0) & (jj < grid.ny)
                    ii, jj = ii[ok], jj[ok]
                else:
                    for x, y, vx, vy, h, L, W in tracks:
                        a, b = grid.rasterize(Rect(x, y, L + 2.0 * self.mask_inflate, W + 2.0 * self.mask_inflate, h))
                        ii.append(a); jj.append(b)
                    ii, jj = np.concatenate(ii), np.concatenate(jj)
                i0, i1, j0, j1 = win
                m = (ii >= i0) & (ii < i1) & (jj >= j0) & (jj < j1)
                S[ii[m] - i0, jj[m] - j0] = MASK
                s_plan[ii[m] - i0, jj[m] - j0] = False
                grid.clear_cells(ii, jj)
            if self.moving_static and tracks:
                selected = self.mpc._select(pose, tracks, self.mpc.H * 0.1,
                                            self.mpc.reach + 1.0, self.mpc.n_near)
                i0, i1, j0, j1 = win
                for tr, pts in out:
                    if tr not in selected:
                        continue
                    ii, jj = grid.cell_of(pts[:, 0], pts[:, 1])
                    ok = (ii >= i0) & (ii < i1) & (jj >= j0) & (jj < j1)
                    s_occ[ii[ok] - i0, jj[ok] - j0] = False
            grid.update(win, S, seen)
            occ_mpc = grid.occupied
            occ_mpc[win[0]:win[1], win[2]:win[3]] |= s_occ
            occ_mpc &= ~grid.blocked_boundary
            occ_plan = grid.occupied
            occ_plan[win[0]:win[1], win[2]:win[3]] |= s_plan

        wp_index = int(obs["wp_index"])
        wp = self.waypoints[wp_index]
        R = float(self.radii[wp_index])
        replan = False
        if wp_index != self.last_wp:
            replan = True
            self.stall_n = 0; self.esc_streak = 0; self.esc_anchor = None; self.esc_noplan = False
            self.hard_wp = None; self.esc_until = -1
        elif self.path is None:
            replan = t - self.last_plan_tick >= self.replan_wait
        else:
            n = len(self.path)
            k_hi = min(self.path_k + 40, n - 1)
            seg = self.path[self.path_k:k_hi + 1]
            dk = np.hypot(seg[:, 0] - ego[0], seg[:, 1] - ego[1])
            self.path_k += int(np.argmin(dk))
            if t - self.last_plan_tick >= self.replan_min and self.extra_replans < self.replan_extra_max:
                replan = (dk.min() > self.dev_replan
                          or self.planner.blocked(self.path, self.path_k, occ_plan, grid.unknown, grid))
                if replan:
                    self.extra_replans += 1
        if replan:
            hard = None
            if self.hard_wp is not None and self.hard_used < self.hard_max:
                hard = self.hard_wp
                self.hard_used += 1
            J, win, path = self.planner.plan(occ_plan, grid.unknown, grid, ego, wp, R, hard)
            self.J = None if J is None else (J, win)
            self.path = path
            self.path_k = 0
            self.last_plan_tick = t
            self.last_wp = wp_index

        # design v19 L1-b: stall -> replan at escape_hard_m, else / again -> escape window
        near = self.esc_on and any(math.hypot(tr[0] - ego[0], tr[1] - ego[1]) < self.stall_trk for tr in tracks)
        if near and t < self.esc_until:
            self.esc_until = t
        if self.esc_on and t >= self.esc_until:
            if self.esc_anchor is not None and math.hypot(ego[0] - self.esc_anchor[0], ego[1] - self.esc_anchor[1]) >= self.esc_recover:
                self.esc_streak = 0; self.esc_anchor = None; self.esc_noplan = False
            still = abs(rep.u_tw) < self.stall_u and abs(rep.r) < self.stall_r and not near
            if still and self.stall_n > 0:
                if self.path is not self.stall_path:
                    self.stall_path = self.path; self.stall_k = self.path_k
                if (math.hypot(ego[0] - self.stall_pos[0], ego[1] - self.stall_pos[1]) >= self.stall_move
                        or self.path_k - self.stall_k >= self.stall_prog):
                    still = False
            if still:
                if self.stall_n == 0:
                    self.stall_pos = ego; self.stall_path = self.path; self.stall_k = self.path_k
                self.stall_n += 1
            else:
                self.stall_n = 0
            if self.stall_n >= self.stall_ticks and self.esc_used < self.esc_max:
                self.stall_n = 0; self.esc_used += 1; self.esc_streak += 1; self.esc_anchor = ego
                window = self.esc_streak >= 2 or self.esc_noplan
                if not self.esc_noplan and self.hard_used < self.hard_max:
                    self.hard_used += 1
                    J, win, path, st = self.planner.plan_escape(occ_plan, grid.unknown, grid, ego, wp, R, self.esc_hard)
                    same = path is not None and self.path is not None and same_path(path, self.path[self.path_k:])
                    if path is not None:
                        self.J = (J, win)
                        self.path = path
                        self.path_k = 0
                        self.last_plan_tick = t
                        self.last_wp = wp_index
                    if st == "hard" and not same:
                        self.hard_wp = self.esc_hard
                    else:
                        self.esc_noplan = True; window = True
                if window:
                    self.esc_until = t + self.esc_ticks
        escape = t < self.esc_until

        i0, i1, j0, j1 = grid.window(ego[0], ego[1], self.local_half)
        occ_local = occ_mpc[i0:i1, j0:j1]
        _, ni, nj = edt(occ_local)
        local = (grid.x0 + grid.cell * i0, grid.y0 + grid.cell * j0, grid.cell, ni, nj,
                 bool(occ_local.any()), occ_local.shape, occ_local)
        prev = (float(obs["prev_action"][0]), float(obs["prev_action"][1]))
        v, w = self.mpc.choose(state, pose, drift, prev, local, self.J, self.path, self.path_k, grid,
                               (float(wp[0]), float(wp[1])), shapes, tracks, escape)
        a = (min(V_MAX, max(V_MIN, v)), min(W_MAX, max(-W_MAX, w)))
        rep.step(a)
        return a
