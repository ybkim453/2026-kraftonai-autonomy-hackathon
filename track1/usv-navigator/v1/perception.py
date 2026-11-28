"""Perception adapters: each turns one tick's observation into a cell-state array
S in {UNSEEN, FREE, OCC, MASK} over a window of the occupancy grid plus the `seen`
flag of that window (design.md §2)."""

import itertools
import math

import numpy as np

from usvnav.geometry import Circle, Rect

from gridmap import FREE, MASK, OCC, UNSEEN

SENSING_M = 50.0
RASTER_PX = 200
PX_M = 0.5
N_BEAMS = 180
MAX_RANGE = 50.0
MOVING_CLS = 3

# usvnav/look.py:40-63, 82-87, 195-197, 210, 220 (base colours and the derived tones)
TONES_WATER = ((22, 48, 59), (29, 59, 66), (13, 29, 36), (17, 36, 40))
TONES_BODY = ((83, 96, 107), (107, 120, 131), (30, 37, 43),
              (126, 123, 115), (150, 147, 139), (46, 44, 40),
              (107, 79, 53), (131, 103, 77), (42, 31, 20),
              (240, 200, 32), (58, 48, 8),
              (119, 114, 92), (79, 75, 61))
TONES_EGO = ((242, 110, 122), (64, 24, 28))
PX_FREE, PX_OCC, PX_EGO = 0, 1, 2


def mixture_tones(min_sep):
    """design.md §2-b: a 0.5 m pixel is the rounded mean of 4 sub-pixel tones
    (usvnav/look.py:268-274). Free set F = every 2x2 mixture of the 4 water tones (35);
    occupied candidates = body tone x water tone x k in {1,2,3} body sub-pixels (156),
    kept only when >= min_sep from every tone of F. Returns (free, occ) tone lists."""
    W = np.array(TONES_WATER, dtype=float)
    free = set()
    for combo in itertools.combinations_with_replacement(range(len(W)), 4):
        free.add(tuple(int(v) for v in np.round(W[list(combo)].mean(axis=0))))
    free = sorted(free)
    Fa = np.array(free, dtype=float)
    occ = set(TONES_BODY)
    for b in TONES_BODY:
        for w in TONES_WATER:
            for k in (1, 2, 3):
                m = tuple(int(v) for v in np.round((k * np.array(b, dtype=float) + (4 - k) * np.array(w, dtype=float)) / 4.0))
                if np.sqrt(((Fa - m) ** 2).sum(axis=1)).min() >= min_sep:
                    occ.add(m)
    return free, sorted(occ)


def build_lut(min_sep):
    """6-bit quantised RGB -> nearest tone class (0 free, 1 occupied, 2 ego)."""
    free, occ = mixture_tones(min_sep)
    tones = np.array(free + occ + list(TONES_EGO), dtype=np.float32)
    labels = np.array([PX_FREE] * len(free) + [PX_OCC] * len(occ) + [PX_EGO] * len(TONES_EGO), dtype=np.uint8)
    q = np.arange(64, dtype=np.float32) * 4.0 + 1.5
    r, g, b = np.meshgrid(q, q, q, indexing="ij")
    rgb = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    out = np.empty(len(rgb), dtype=np.uint8)
    for a in range(0, len(rgb), 16384):
        d = ((rgb[a:a + 16384, None, :] - tones[None, :, :]) ** 2).sum(axis=-1)
        out[a:a + 16384] = labels[np.argmin(d, axis=1)]
    return out.reshape(64, 64, 64), free, occ


def pixel_body_coords():
    # usvnav/look.py:101-102 inverse mapping of the bow_up raster: pixel centres in body metres
    o = RASTER_PX / 2.0
    rows = np.arange(RASTER_PX, dtype=float) + 0.5
    cols = np.arange(RASTER_PX, dtype=float) + 0.5
    xb = (o - rows)[:, None] * PX_M
    yb = (o - cols)[None, :] * PX_M
    return np.broadcast_to(xb, (RASTER_PX, RASTER_PX)).copy(), np.broadcast_to(yb, (RASTER_PX, RASTER_PX)).copy()


class Perception:
    def __init__(self, cfg):
        self.lut, self.tones_free, self.tones_occ = build_lut(float(cfg["tone_min_sep"]))
        self.ego_mask_m = float(cfg["ego_mask_m"])
        self.px_xb, self.px_yb = pixel_body_coords()
        self.px_far = np.hypot(self.px_xb, self.px_yb) > self.ego_mask_m
        self.beam_ang = np.arange(N_BEAMS) * (2.0 * math.pi / N_BEAMS)     # usvnav/lidar.py:20
        self.beam_s = np.arange(0.5, MAX_RANGE, 0.5)                        # 0.5 ... 49.5

    # --- shared: window slice around the ego and the body coordinates of its cell centres ---
    def _window(self, grid, ox, oy, psi, reach_m):
        half = int(math.ceil(reach_m / grid.cell))
        win = grid.window(ox, oy, half)
        i0, i1, j0, j1 = win
        cx = grid.x0 + grid.cell * np.arange(i0, i1)
        cy = grid.y0 + grid.cell * np.arange(j0, j1)
        dx = cx[:, None] - ox
        dy = cy[None, :] - oy
        c, s = math.cos(psi), math.sin(psi)
        xb = dx * c + dy * s
        yb = -dx * s + dy * c
        return win, xb, yb

    def _scatter(self, grid, win, S, x, y, value):
        i0, i1, j0, j1 = win
        ii, jj = grid.cell_of(x, y)
        m = (ii >= i0) & (ii < i1) & (jj >= j0) & (jj < j1)
        S[ii[m] - i0, jj[m] - j0] = value

    # --- (a) 1-1 object list ---
    def objects(self, grid, pose, obj, memo):
        """Returns (ii, jj) of this tick's moving-vessel cells and (win, seen): the whole
        +-50 m body-frame square is observed (objects.py:99, no occlusion; design §2-a)."""
        ox, oy, psi = pose
        c, s = math.cos(psi), math.sin(psi)
        win, xb, yb = self._window(grid, ox, oy, psi, SENSING_M * math.sqrt(2.0))
        seen = (np.abs(xb) <= SENSING_M) & (np.abs(yb) <= SENSING_M)
        valid = obj["valid"]
        over_i, over_j = [], []
        for k in np.nonzero(valid)[0]:
            cls = int(obj["cls"][k])
            xb, yb = float(obj["pos"][k, 0]), float(obj["pos"][k, 1])
            x = ox + xb * c - yb * s
            y = oy + xb * s + yb * c
            L, W = float(obj["extent"][k, 0]), float(obj["extent"][k, 1])
            if int(obj["primitive"][k]) == 0:
                shape = Circle(x, y, L / 2.0)
                h = 0.0
            else:
                h = psi + float(obj["heading"][k])
                shape = Rect(x, y, L, W, h)
            if cls == MOVING_CLS:
                ii, jj = grid.rasterize(shape)
                over_i.append(ii)
                over_j.append(jj)
                continue
            key = (cls, round(x, 1), round(y, 1), round(L, 1), round(W, 1), round(h, 2))
            if key in memo:
                continue
            memo.add(key)
            ii, jj = grid.rasterize(shape)
            grid.set_static(ii, jj)
        if over_i:
            return np.concatenate(over_i), np.concatenate(over_j), win, seen
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), win, seen

    # --- (b) 1-2 / 1-4 raster ---
    def raster(self, grid, pose, img):
        ox, oy, psi = pose
        c, s = math.cos(psi), math.sin(psi)
        win, xb, yb = self._window(grid, ox, oy, psi, SENSING_M * math.sqrt(2.0))
        cls = self.lut[img[:, :, 0] >> 2, img[:, :, 1] >> 2, img[:, :, 2] >> 2]
        # (ii) cell centre -> pixel (forward mapping, OBSERVATION.md §1)
        inwin = (np.abs(xb) <= SENSING_M) & (np.abs(yb) <= SENSING_M)
        row = np.clip(np.floor(RASTER_PX / 2.0 - xb / PX_M), 0, RASTER_PX - 1).astype(np.intp)
        col = np.clip(np.floor(RASTER_PX / 2.0 - yb / PX_M), 0, RASTER_PX - 1).astype(np.intp)
        pc = cls[row, col]
        S = np.full(xb.shape, UNSEEN, dtype=np.uint8)
        S[inwin & (pc == PX_FREE)] = FREE
        S[inwin & (pc == PX_OCC)] = OCC
        # (i) occupied pixels -> world -> cells (scatter), occupancy wins
        m = (cls == PX_OCC) & self.px_far
        pxb, pyb = self.px_xb[m], self.px_yb[m]
        self._scatter(grid, win, S, ox + pxb * c - pyb * s, oy + pxb * s + pyb * c, OCC)
        # ego mask: observed, occupancy state preserved (design §2-b, v11)
        S[np.hypot(xb, yb) <= self.ego_mask_m] = MASK
        return win, S, inwin | (S == OCC)

    # --- (c) 1-3 lidar ---
    def lidar(self, grid, pose, ranges):
        ox, oy, psi = pose
        win, xb, yb = self._window(grid, ox, oy, psi, SENSING_M)
        r = np.asarray(ranges, dtype=float)
        ang = self.beam_ang + psi
        ca, sa = np.cos(ang), np.sin(ang)
        S = np.full(xb.shape, UNSEEN, dtype=np.uint8)
        # (ii) free samples along each beam up to r_i - 0.5 (a no-return beam: to 49.5 m)
        sm = self.beam_s[None, :] <= (r - 0.5)[:, None]
        sx = ox + (ca[:, None] * self.beam_s[None, :])[sm]
        sy = oy + (sa[:, None] * self.beam_s[None, :])[sm]
        self._scatter(grid, win, S, sx, sy, FREE)
        # (i) endpoints of reflected beams, occupancy wins
        hit = r < MAX_RANGE
        self._scatter(grid, win, S, ox + r[hit] * ca[hit], oy + r[hit] * sa[hit], OCC)
        return win, S, S != UNSEEN
