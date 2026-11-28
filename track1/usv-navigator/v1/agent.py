"""Track 1 submission v1: world occupancy grid + global Dijkstra cost-to-go + plant-replica sampling MPC."""

import json
import math

import numpy as np

from usvnav.plant import V_MAX, V_MIN, W_MAX, Vessel

from gridmap import OCC, UNSEEN, OccupancyGrid, edt
from mpc import MPC
from perception import Perception
from planner import Planner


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
        self.waypoints = np.asarray(meta["waypoints"], dtype=float)
        self.radii = np.asarray(meta["arrival_radii"], dtype=float)
        self.grid = OccupancyGrid(meta["boundary"], cfg)
        self.planner = Planner(cfg, self.grid.cell)
        self.mpc = MPC(cfg, meta["hull"])
        self.local_half = int(cfg["local_half_cells"])
        self.replan_min = int(cfg["replan_min_interval_ticks"])
        self.replan_wait = int(cfg["replan_wait_ticks"])
        self.dev_replan = float(cfg["dev_replan_m"])
        self.replica = None
        self.J = None
        self.path = None
        self.path_k = 0
        self.last_plan_tick = -10 ** 9
        self.last_wp = -1
        self.seen_bodies = set()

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

        grid = self.grid
        if self.mode == "1-1":
            ii, jj, win, seen = self.perception.objects(grid, pose, obs["perception"], self.seen_bodies)
            grid.update(win, np.full(seen.shape, UNSEEN, dtype=np.uint8), seen)
            occ_now = grid.occupied
            occ_now[ii, jj] = True
        else:
            if self.mode == "1-3":
                win, S, seen = self.perception.lidar(grid, pose, obs["perception"])
            else:
                win, S, seen = self.perception.raster(grid, pose, obs["perception"])
            grid.update(win, S, seen)
            occ_now = grid.occupied
            occ_now[win[0]:win[1], win[2]:win[3]] |= S == OCC

        wp_index = int(obs["wp_index"])
        wp = self.waypoints[wp_index]
        R = float(self.radii[wp_index])
        ego = (pose[0], pose[1])
        replan = False
        if wp_index != self.last_wp:
            replan = True
        elif self.path is None:
            replan = t - self.last_plan_tick >= self.replan_wait
        else:
            n = len(self.path)
            k_hi = min(self.path_k + 40, n - 1)
            seg = self.path[self.path_k:k_hi + 1]
            dk = np.hypot(seg[:, 0] - ego[0], seg[:, 1] - ego[1])
            self.path_k += int(np.argmin(dk))
            if t - self.last_plan_tick >= self.replan_min:
                replan = (dk.min() > self.dev_replan
                          or self.planner.blocked(self.path, self.path_k, occ_now, grid.unknown, grid))
        if replan:
            J, win, path = self.planner.plan(occ_now, grid.unknown, grid, ego, wp, R)
            self.J = None if J is None else (J, win)
            self.path = path
            self.path_k = 0
            self.last_plan_tick = t
            self.last_wp = wp_index

        i0, i1, j0, j1 = grid.window(ego[0], ego[1], self.local_half)
        occ_local = occ_now[i0:i1, j0:j1]
        _, ni, nj = edt(occ_local)
        local = (grid.x0 + grid.cell * i0, grid.y0 + grid.cell * j0, grid.cell, ni, nj,
                 bool(occ_local.any()), occ_local.shape, occ_local)
        prev = (float(obs["prev_action"][0]), float(obs["prev_action"][1]))
        v, w = self.mpc.choose(state, pose, drift, prev, local, self.J, self.path, self.path_k, grid, (float(wp[0]), float(wp[1])))
        a = (min(V_MAX, max(V_MIN, v)), min(W_MAX, max(-W_MAX, w)))
        rep.step(a)
        return a
