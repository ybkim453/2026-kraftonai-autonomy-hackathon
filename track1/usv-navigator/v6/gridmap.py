"""World-frame occupancy grid (0.5 m cells) with an observed flag separate from occupancy,
exact EDT with nearest-cell indices, and cell-rectangle rasterisation of Rect / Circle
bodies (design.md §1)."""

import math

import numpy as np

from usvnav.geometry import Circle, Rect

UNSEEN, FREE, OCC, MASK = 0, 1, 2, 3


def inside_polygon(gx, gy, poly):
    # usvnav/freespace.py:263-275 (even-odd test, vectorised)
    inside = np.zeros(gx.shape, dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if y1 == y2:
            continue
        straddles = (y1 > gy) != (y2 > gy)
        xint = x1 + (gy - y1) * (x2 - x1) / (y2 - y1)
        inside ^= straddles & (gx < xint)
    return inside


class OccupancyGrid:
    def __init__(self, boundary, cfg):
        b = np.asarray(boundary, dtype=float)
        cell = float(cfg["cell_m"])
        self.cell = cell
        self.half = cell / 2.0
        # usvnav/freespace.py:36-39
        self.x0 = float(b[:, 0].min()) - 2.0
        self.y0 = float(b[:, 1].min()) - 2.0
        self.nx = int((float(b[:, 0].max()) + 2.0 - self.x0) / cell) + 1
        self.ny = int((float(b[:, 1].max()) + 2.0 - self.y0) / cell) + 1
        gx, gy = np.meshgrid(self.x0 + cell * np.arange(self.nx),
                             self.y0 + cell * np.arange(self.ny), indexing="ij")
        self.blocked_boundary = ~inside_polygon(gx, gy, b)
        self.occ_static = np.zeros((self.nx, self.ny), dtype=bool)
        self.occ_run = np.zeros((self.nx, self.ny), dtype=np.uint8)
        self.observed = np.zeros((self.nx, self.ny), dtype=bool)
        self.promote_ticks = int(cfg["promote_ticks"])
        self.prev_win = None

    # --- indexing ---
    def cell_of(self, x, y):
        return (np.rint((x - self.x0) / self.cell).astype(np.intp),
                np.rint((y - self.y0) / self.cell).astype(np.intp))

    def centre(self, i, j):
        return self.x0 + self.cell * i, self.y0 + self.cell * j

    def window(self, x, y, half_cells):
        ic = int(round((x - self.x0) / self.cell))
        jc = int(round((y - self.y0) / self.cell))
        return (max(0, ic - half_cells), min(self.nx, ic + half_cells + 1),
                max(0, jc - half_cells), min(self.ny, jc + half_cells + 1))

    # --- update ---
    def update(self, win, S, seen):
        """design.md §1 (v11): `seen` sets `observed`; occupancy follows `S` only --
        OCC: run += 1, FREE: run = 0 and demote, UNSEEN: run = 0, MASK: untouched,
        outside the window: run = 0 (memory kept)."""
        i0, i1, j0, j1 = win
        sl = (slice(i0, i1), slice(j0, j1))
        occ = S == OCC
        free = S == FREE
        mask = S == MASK
        old = self.occ_run[sl]
        new_run = np.zeros(S.shape, dtype=np.uint8)
        new_run[occ] = np.minimum(old[occ].astype(np.int32) + 1, 255).astype(np.uint8)
        new_run[mask] = old[mask]
        if self.prev_win is not None:
            p0, p1, q0, q1 = self.prev_win
            self.occ_run[p0:p1, q0:q1] = 0
        self.occ_run[sl] = new_run
        self.prev_win = win
        st = self.occ_static[sl]
        st[free] = False
        st |= new_run >= self.promote_ticks
        self.observed[sl] |= seen

    def set_static(self, ii, jj):
        self.occ_static[ii, jj] = True

    def clear_cells(self, ii, jj):
        """design v15 D-1: cells under a moving track are released from memory (a vessel that
        was promoted before its track existed) and restart their run."""
        self.occ_run[ii, jj] = 0
        self.occ_static[ii, jj] = False

    @property
    def occupied(self):
        return self.blocked_boundary | self.occ_static

    @property
    def unknown(self):
        return ~self.observed & ~self.blocked_boundary

    # --- rasterisation: exact overlap of the cell square with a body ---
    def rasterize(self, shape):
        h = self.half
        if isinstance(shape, Circle):
            r = shape.r
            lo_i = max(0, int(math.floor((shape.x - r - h - self.x0) / self.cell)))
            hi_i = min(self.nx - 1, int(math.ceil((shape.x + r + h - self.x0) / self.cell)))
            lo_j = max(0, int(math.floor((shape.y - r - h - self.y0) / self.cell)))
            hi_j = min(self.ny - 1, int(math.ceil((shape.y + r + h - self.y0) / self.cell)))
            ii, jj = np.meshgrid(np.arange(lo_i, hi_i + 1), np.arange(lo_j, hi_j + 1), indexing="ij")
            cx, cy = self.centre(ii, jj)
            d = np.hypot(np.maximum(np.abs(cx - shape.x) - h, 0.0),
                         np.maximum(np.abs(cy - shape.y) - h, 0.0))
            m = d <= r + 1e-12
            return ii[m], jj[m]
        corners = shape.corners()
        lo_i = max(0, int(math.floor((corners[:, 0].min() - h - self.x0) / self.cell)))
        hi_i = min(self.nx - 1, int(math.ceil((corners[:, 0].max() + h - self.x0) / self.cell)))
        lo_j = max(0, int(math.floor((corners[:, 1].min() - h - self.y0) / self.cell)))
        hi_j = min(self.ny - 1, int(math.ceil((corners[:, 1].max() + h - self.y0) / self.cell)))
        ii, jj = np.meshgrid(np.arange(lo_i, hi_i + 1), np.arange(lo_j, hi_j + 1), indexing="ij")
        cx, cy = self.centre(ii, jj)
        dx, dy = cx - shape.x, cy - shape.y
        u, v = shape.axes()
        hl, hw = shape.length / 2.0, shape.width / 2.0
        m = np.ones(ii.shape, dtype=bool)
        # usvnav/geometry.py:125-137 (_sat_overlap): axes of both polygons, 1e-12 tolerance
        for ax, ay in ((1.0, 0.0), (0.0, 1.0), (u[0], u[1]), (v[0], v[1])):
            r_cell = h * (abs(ax) + abs(ay))
            r_rect = hl * abs(u[0] * ax + u[1] * ay) + hw * abs(v[0] * ax + v[1] * ay)
            m &= np.abs(dx * ax + dy * ay) <= r_cell + r_rect + 1e-12
        return ii[m], jj[m]


# --- exact Euclidean distance transform with argmin (Felzenszwalb & Huttenlocher 2012 §3-4;
#     column pass from the nearest occupied row above / below, row pass brute-force) ----------

def edt(occ, chunk=64):
    """(dist_cells, ni, nj): distance from every cell centre to the nearest occupied cell
    centre, and that cell's indices. inf / 0 when nothing is occupied. Rows are processed
    in chunks of `chunk` to bound the (h, W, W) temporaries of the row pass; results are
    identical for any chunk size."""
    H, W = occ.shape
    cols = np.arange(W, dtype=np.float32)
    d2 = (cols[:, None] - cols[None, :]) ** 2                   # (W, W')
    D2 = np.empty((H, W), dtype=np.float32)
    nj = np.empty((H, W), dtype=np.intp)
    # design v16 E-1: the column minimum of |i - i'| + f is met at the last occupied row <= i or the
    # first >= i; a tie keeps the smaller row (argmin's first occurrence), an empty column gives row 0
    rows = np.arange(H)[:, None]
    up = np.maximum.accumulate(np.where(occ, rows, -1), axis=0)
    down = np.minimum.accumulate(np.where(occ, rows, H)[::-1], axis=0)[::-1]
    du = np.where(up >= 0, rows - up, np.inf)
    dd = np.where(down < H, down - rows, np.inf)
    gi = np.where(du <= dd, up, down)
    G = np.minimum(du, dd).astype(np.float32)
    gi[~np.isfinite(G)] = 0
    for a in range(0, H, chunk):
        b = min(H, a + chunk)
        tot = d2[None, :, :] + (G[a:b] * G[a:b])[:, None, :]    # (h, W, W')
        j = np.argmin(tot, axis=2)
        nj[a:b] = j
        D2[a:b] = np.take_along_axis(tot, j[:, :, None], axis=2)[:, :, 0]
    ni = np.take_along_axis(gi, nj, axis=1)
    return np.sqrt(D2.astype(np.float64)), ni, nj
