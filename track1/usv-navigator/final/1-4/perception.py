"""Perception adapters: each turns one tick's observation into a cell-state array
S in {UNSEEN, FREE, OCC, MASK} over a window of the occupancy grid plus the `seen`
flag of that window (design.md §2), and the moving-vessel detections / tracks of
design v15 D-1 (1-1 rows -> tracks, 1-2/1-4 vessel blobs, 1-3 scan clusters)."""

import itertools
import math

import numpy as np

from usvnav.geometry import Circle, Rect, wrap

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
# usvnav/look.py:46, 56; render.py:78: moored and moving vessels share the `vessel` base, deck and edge tones
TONES_VESSEL = ((83, 96, 107), (107, 120, 131), (30, 37, 43))
PX_FREE, PX_OCC, PX_EGO, PX_VESSEL = 0, 1, 2, 3
D_THETA = 2.0 * math.pi / N_BEAMS


def mixture_tones(min_sep):
    """design.md §2-b: a 0.5 m pixel is the rounded mean of 4 sub-pixel tones
    (usvnav/look.py:268-274). Free set F = every 2x2 mixture of the 4 water tones (35);
    occupied candidates = body tone x water tone x k in {1,2,3} body sub-pixels (156),
    kept only when >= min_sep from every tone of F. Returns (free, occ, vessel) tone lists;
    `vessel` = the occupied tones whose body tone is of the vessel family (design v15 D-1)."""
    W = np.array(TONES_WATER, dtype=float)
    free = set()
    for combo in itertools.combinations_with_replacement(range(len(W)), 4):
        free.add(tuple(int(v) for v in np.round(W[list(combo)].mean(axis=0))))
    free = sorted(free)
    Fa = np.array(free, dtype=float)
    occ = set(TONES_BODY)
    vessel = set(TONES_VESSEL)
    for b in TONES_BODY:
        for w in TONES_WATER:
            for k in (1, 2, 3):
                m = tuple(int(v) for v in np.round((k * np.array(b, dtype=float) + (4 - k) * np.array(w, dtype=float)) / 4.0))
                if np.sqrt(((Fa - m) ** 2).sum(axis=1)).min() >= min_sep:
                    occ.add(m)
                    if b in TONES_VESSEL:
                        vessel.add(m)
    return free, sorted(occ), sorted(vessel)


def build_lut(min_sep):
    """6-bit quantised RGB -> nearest tone class (0 free, 1 occupied, 2 ego, 3 vessel-family occupied)."""
    free, occ, vessel = mixture_tones(min_sep)
    tones = np.array(free + occ + list(TONES_EGO), dtype=np.float32)
    labels = np.array([PX_FREE] * len(free) + [PX_VESSEL if t in vessel else PX_OCC for t in occ]
                      + [PX_EGO] * len(TONES_EGO), dtype=np.uint8)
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
        self.min_pts = int(cfg["trk_min_pts"])
        self.min_pts_13 = int(cfg["trk_min_pts_13"])
        self.fsv_margin = float(cfg["fsv_margin_m"])
        self.fsv_min_pts = int(cfg["fsv_min_pts"])
        self.fsv_vacate = float(cfg["fsv_vacate_m"])
        self.break_m = float(cfg["lidar_break_m"])
        self.break_k = float(cfg["lidar_break_k"])
        self.span_max = float(cfg["lidar_span_max_m"])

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
        """Returns (shapes, tracks, win, seen): this tick's static primitives (cls != 3, world
        frame; new ones also rasterised into memory), the moving vessels as track tuples
        (x, y, vx, vy, heading, L, W) built straight from the rows (objects.py:104-117, 135-142:
        body-frame pos / heading / over-ground vel in body axes; design v15 D-1), and the observed
        window: the whole +-50 m body-frame square (objects.py:99, no occlusion)."""
        ox, oy, psi = pose
        c, s = math.cos(psi), math.sin(psi)
        win, xb, yb = self._window(grid, ox, oy, psi, SENSING_M * math.sqrt(2.0))
        seen = (np.abs(xb) <= SENSING_M) & (np.abs(yb) <= SENSING_M)
        valid = obj["valid"]
        shapes, tracks = [], []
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
                vxb, vyb = float(obj["vel"][k, 0]), float(obj["vel"][k, 1])
                tracks.append((x, y, vxb * c - vyb * s, vxb * s + vyb * c, wrap(h), L, W))
                continue
            shapes.append(shape)
            key = (cls, round(x, 1), round(y, 1), round(L, 1), round(W, 1), round(h, 2))
            if key in memo:
                continue
            memo.add(key)
            ii, jj = grid.rasterize(shape)
            grid.set_static(ii, jj)
        return shapes, tracks, win, seen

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
        S[inwin & ((pc == PX_OCC) | (pc == PX_VESSEL))] = OCC
        # (i) occupied pixels -> world -> cells (scatter), occupancy wins
        m = ((cls == PX_OCC) | (cls == PX_VESSEL)) & self.px_far
        pxb, pyb = self.px_xb[m], self.px_yb[m]
        self._scatter(grid, win, S, ox + pxb * c - pyb * s, oy + pxb * s + pyb * c, OCC)
        # ego mask: observed, occupancy state preserved (design §2-b, v11)
        S[np.hypot(xb, yb) <= self.ego_mask_m] = MASK
        return win, S, inwin | (S == OCC), cls

    # --- (b') 1-2 / 1-4 vessel blobs: run-based 8-connected labelling (He, Chao & Suzuki 2008) ---
    def vessel_blobs(self, cls, pose):
        """Detections [(cx, cy, pts (N, 2) world, truncated)] of the vessel-family pixels.
        Runs per row from np.diff of the padded mask; runs of adjacent rows whose column spans
        overlap or touch (8-connectivity) are joined by union-find. `truncated` = the blob
        touches an image edge. Pixels inside `ego_mask_m` are left out: the ego ring's
        water mixtures land on vessel-family tones (code_written v1 concern 4)."""
        ox, oy, psi = pose
        c, s = math.cos(psi), math.sin(psi)
        mask = (cls == PX_VESSEL) & self.px_far
        pad = np.zeros((RASTER_PX, RASTER_PX + 2), dtype=np.int8)
        pad[:, 1:-1] = mask
        d = np.diff(pad, axis=1)
        r0, c0 = np.nonzero(d == 1)
        r1, c1 = np.nonzero(d == -1)         # same row order as the starts: one end per start
        n = len(r0)
        if n == 0:
            return []
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        row_start = np.searchsorted(r0, np.arange(RASTER_PX + 1))
        for r in range(1, RASTER_PX):
            a0, a1 = row_start[r], row_start[r + 1]
            b0, b1 = row_start[r - 1], row_start[r]
            if a0 == a1 or b0 == b1:
                continue
            i, j = a0, b0
            while i < a1 and j < b1:
                if c0[i] <= c1[j] and c0[j] <= c1[i]:   # spans [c0, c1) overlap or touch diagonally
                    ra, rb = find(i), find(j)
                    if ra != rb:
                        parent[rb] = ra
                if c1[i] < c1[j]:
                    i += 1
                else:
                    j += 1
        roots = np.array([find(i) for i in range(n)])
        counts = c1 - c0
        out = []
        for root in np.unique(roots):
            runs = np.nonzero(roots == root)[0]
            if counts[runs].sum() < self.min_pts:
                continue
            rows = np.concatenate([np.full(counts[k], r0[k]) for k in runs])
            cols = np.concatenate([np.arange(c0[k], c1[k]) for k in runs])
            pxb, pyb = self.px_xb[rows, cols], self.px_yb[rows, cols]
            pts = np.stack([ox + pxb * c - pyb * s, oy + pxb * s + pyb * c], axis=1)
            trunc = bool(rows.min() == 0 or rows.max() == RASTER_PX - 1 or cols.min() == 0 or cols.max() == RASTER_PX - 1)
            out.append((float(pts[:, 0].mean()), float(pts[:, 1].mean()), pts, trunc))
        return out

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

    # --- (c') 1-3 clusters: adaptive break-point segmentation of the scan (design v15 D-1) ---
    def lidar_clusters(self, grid, pose, ranges):
        """Detections [(cx, cy, pts (N, 2) world, False)]. Reflected end points in beam order are
        split where consecutive end points are farther apart than max(lidar_break_m,
        lidar_break_k * r_i * dtheta) (lidar.py:18-20: 180 beams, 2 deg); beams 179 and 0 join by
        the same rule. Dropped: < trk_min_pts_13 points, a diameter > lidar_span_max_m, or any point
        whose cell or 3x3 neighbourhood is blocked_boundary (a bank return)."""
        ox, oy, psi = pose
        r = np.asarray(ranges, dtype=float)
        ang = self.beam_ang + psi
        hit = r < MAX_RANGE
        idx = np.nonzero(hit)[0]
        if len(idx) < self.min_pts_13:
            return []
        rh = r[idx]
        px = ox + rh * np.cos(ang[idx])
        py = oy + rh * np.sin(ang[idx])
        gap = np.hypot(np.diff(px), np.diff(py))
        thr = np.maximum(self.break_m, self.break_k * rh[:-1] * D_THETA)
        cut = np.nonzero(gap > thr)[0] + 1
        groups = np.split(np.arange(len(idx)), cut)
        if len(groups) > 1:
            g0, g1 = groups[0], groups[-1]
            wrap_gap = math.hypot(px[g1[-1]] - px[g0[0]], py[g1[-1]] - py[g0[0]])
            if wrap_gap <= max(self.break_m, self.break_k * rh[g1[-1]] * D_THETA):
                groups = [np.concatenate([g1, g0])] + groups[1:-1]
        bb = grid.blocked_boundary
        out = []
        for g in groups:
            if len(g) < self.min_pts_13:
                continue
            qx, qy = px[g], py[g]
            if (qx.max() - qx.min()) > self.span_max or (qy.max() - qy.min()) > self.span_max:
                continue
            if np.hypot(qx[:, None] - qx[None, :], qy[:, None] - qy[None, :]).max() > self.span_max:
                continue
            ii, jj = grid.cell_of(qx, qy)
            bank = False
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    a = np.clip(ii + di, 0, grid.nx - 1)
                    b = np.clip(jj + dj, 0, grid.ny - 1)
                    if bb[a, b].any():
                        bank = True
                        break
                if bank:
                    break
            if bank:
                continue
            out.append((float(qx.mean()), float(qy.mean()), np.stack([qx, qy], axis=1), False))
        return out

    # --- (c'') 1-3 free-space violation evidence against an older scan (design v16 E-4) ---
    def _violates(self, px, py, pose, r):
        """True where a point lies fsv_margin_m short of the ranges of both beams around its bearing in
        the scan (pose, r): those beams passed the point then; lidar.py:18-20 beam i at psi + i dtheta."""
        dx, dy = px - pose[0], py - pose[1]
        rho = np.hypot(dx, dy)
        i0 = np.floor(np.mod(np.arctan2(dy, dx) - pose[2], 2.0 * math.pi) / D_THETA).astype(np.intp) % N_BEAMS
        r_min = np.minimum(r[i0], r[(i0 + 1) % N_BEAMS])
        return (rho + self.fsv_margin < r_min) & (rho + self.fsv_margin < MAX_RANGE - 0.5)

    def scan_evidence(self, dets, pose, r, old_pose, old_r):
        """[bool] per cluster: >= fsv_min_pts of its points violate the old scan's free space, or >= fsv_min_pts
        of its points are within fsv_vacate_m of an old return that the current scan now sees through."""
        hit = old_r < MAX_RANGE
        ang = self.beam_ang[hit] + old_pose[2]
        ox = old_pose[0] + old_r[hit] * np.cos(ang)
        oy = old_pose[1] + old_r[hit] * np.sin(ang)
        vac = self._violates(ox, oy, pose, r)
        vx, vy = ox[vac], oy[vac]
        out = []
        for d in dets:
            p = d[2]
            e = int(self._violates(p[:, 0], p[:, 1], old_pose, old_r).sum()) >= self.fsv_min_pts
            if not e and len(vx):
                near = np.hypot(p[:, 0][:, None] - vx[None, :], p[:, 1][:, None] - vy[None, :]).min(axis=1) <= self.fsv_vacate
                e = int(near.sum()) >= self.fsv_min_pts
            out.append(bool(e))
        return out
