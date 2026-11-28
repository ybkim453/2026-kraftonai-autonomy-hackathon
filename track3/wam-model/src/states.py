"""Colour-geometry state labeller (design v2 §2.2): per-frame cart x, link angles, flag; per-episode L1, L2, rail legs.

Angles: vertical up = 0, clockwise positive, image coords -> theta = atan2(dx, -dy).  theta2 is the absolute angle
of link 2 (joint -> tip).  Reference implementation: work/probe_ref/probe2.py (`frame_pass1`, `episode`) and
probe.py (`classify`, `ang`, `radial_profile`); pivot and cart_x are unified to the orange bbox centre.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time

import numpy as np
from scipy.ndimage import binary_dilation, label, median_filter
from scipy.signal import savgol_filter

FPS = 25.0
DT = 1.0 / FPS
L1_TOL = 2.0            # |candidate distance - L1| for the joint dot
FOLD_TOL = 0.25         # rad: pixels within this angle of the joint->pivot direction are link 1
L2_DEV = 3.0            # px: |L2_obs - L2| beyond this -> flag
SPIKE = 0.5             # rad: |dtheta| above this followed by an immediate return -> flag
LEG_ROWS = (6, 40)      # rows below the rail top searched for the legs
LEG_MARGIN = 10.0       # gray above the 15-column running median (the legs are 1-3 px wide, the wall is smooth)
LEG_FILTER = 15
LEG_FRAC = 0.5
LEG_ASYM = 12.0         # |c_rail - 64| beyond this -> leg_flag
UPRIGHT = 0.45
HANG_TOL = 0.3
SG_WINDOW, SG_ORDER = 7, 2  # Savitzky-Golay label smoothing
KINDS = ("upright", "mid", "hanging")


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def ang(p0, p1):
    return float(np.arctan2(p1[0] - p0[0], -(p1[1] - p0[1])))


def classify(f):
    p = f.astype(np.float32)
    R, G, B = p[..., 0], p[..., 1], p[..., 2]
    orange = (R > 1.6 * B) & (R > 1.3 * G)
    blue = (B > 1.6 * R) & (B > G)
    dark = p.max(-1) < 60
    return orange, blue, dark


def seg_dist(P, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    v = b - a
    L2 = float(v @ v)
    if L2 < 1e-9:
        return np.linalg.norm(P - a, axis=1)
    t = np.clip(((P - a) @ v) / L2, 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * v), axis=1)


def radial_profile(P, p0, tip):
    """Medial polyline (mean pendulum pixel per 2-px radial bin from the pivot) and its best 1-D breakpoint."""
    r = np.linalg.norm(P - p0, axis=1)
    pts = []
    for lo in np.arange(0, r.max() + 2, 2.0):
        sel = (r >= lo) & (r < lo + 2)
        if sel.sum() >= 1:
            pts.append(P[sel].mean(0))
    pts = np.array(pts)
    if len(pts) < 4:
        return None
    best = (np.inf, None)
    for k in range(1, len(pts) - 1):
        j = pts[k]
        res = np.concatenate([seg_dist(pts[:k + 1], p0, j), seg_dist(pts[k:], j, tip)])
        s = float((res ** 2).sum())
        if s < best[0]:
            best = (s, j)
    return best[1]


def frame_pass1(f):
    """-> dict(pivot (x, y) = orange bbox centre, cart_w, P blue pixels (n, 2), cands [(xy, size, dist)]) or None."""
    orange, blue, dark = classify(f)
    lab, n = label(orange)
    if n == 0:
        return None
    sizes = np.bincount(lab.ravel())[1:]
    oy, ox = np.nonzero(lab == sizes.argmax() + 1)
    pivot = np.array([(ox.min() + ox.max()) / 2, (oy.min() + oy.max()) / 2])
    box = np.zeros_like(orange)
    box[max(0, oy.min() - 1):oy.max() + 2, max(0, ox.min() - 1):ox.max() + 2] = True
    lab, n = label(binary_dilation(blue, iterations=1))
    if n > 1:
        sizes = np.bincount(lab.ravel())[1:]
        blue = blue & (lab == sizes.argmax() + 1)
    by, bx = np.nonzero(blue)
    P = np.stack([bx, by], 1).astype(float)
    dk = dark & binary_dilation(blue, iterations=1) & ~binary_dilation(box, iterations=1)
    lab, n = label(dk, structure=np.ones((3, 3)))
    cands = []
    for k in range(1, n + 1):
        jy, jx = np.nonzero(lab == k)
        j = np.array([jx.mean(), jy.mean()])
        cands.append((j, int(len(jx)), float(np.linalg.norm(j - pivot))))
    return dict(pivot=pivot, cart_w=int(ox.max() - ox.min() + 1), P=P, cands=cands)


def rail_legs(bg, rail_row):
    """Leg columns from the background: rows rail+6..rail+40, per-column fraction of pixels brighter than the
    15-column running median by LEG_MARGIN; columns with fraction >= 0.5 -> components; outermost two = legs.
    -> (c_rail, D_px, leg_flag, legs)."""
    g = np.asarray(bg, np.float32).mean(-1)
    band = g[rail_row + LEG_ROWS[0]:rail_row + LEG_ROWS[1]]
    hp = band - median_filter(band, size=(1, LEG_FILTER), mode="nearest")
    frac = (hp > LEG_MARGIN).mean(0)
    lab, n = label(frac >= LEG_FRAC)
    if n < 2:
        return np.nan, np.nan, 1, (np.nan, np.nan)
    left = float(np.flatnonzero(lab == 1).mean())
    right = float(np.flatnonzero(lab == n).mean())
    c = (left + right) / 2
    flag = int(abs(c - g.shape[1] / 2) > LEG_ASYM)
    return c, (right - left) / 2, flag, (left, right)


def label_episode(frames, bg, rail_row):
    """frames (T, R, R, 3) uint8, background, rail top row -> dict(states (T, 4) [cart_x_px, th1, th2, flag],
    L1, L2, cart_w, rail_row, c_rail, D_px, leg_flag, legs, counts, ms)."""
    T = len(frames)
    t0 = time.perf_counter()
    c_rail, D_px, leg_flag, legs = rail_legs(bg, rail_row)
    P1 = [frame_pass1(f) for f in frames]
    dist = np.array([c[2] for o in P1 if o for c in o["cands"]])
    st = np.full((T, 4), np.nan, np.float32)
    st[:, 3] = 1.0
    out = dict(states=st, L1=np.nan, L2=np.nan, cart_w=np.nan, rail_row=rail_row, c_rail=c_rail, D_px=D_px,
               leg_flag=leg_flag, legs=legs, n_ok=0, n_dot=0, n_fold=0, n_l2dev=0, n_spike=0, ms=np.nan)
    if len(dist) == 0:
        return out
    hist, edges = np.histogram(dist, bins=np.arange(0, 64, 1.0))
    L1 = float(edges[hist.argmax()] + 0.5)
    L1 = float(np.median(dist[np.abs(dist - L1) <= 1.5]))
    ok = np.zeros(T, bool)
    fold = np.zeros(T, bool)
    dot = np.zeros(T, bool)
    L2_obs = np.full(T, np.nan)
    prev = None
    for t, o in enumerate(P1):
        if o is None:
            continue
        st[t, 0] = o["pivot"][0]
        piv, P = o["pivot"], o["P"]
        if len(P) < 6:
            continue
        good = [c for c in o["cands"] if abs(c[2] - L1) <= L1_TOL]
        if good:
            j = max(good, key=lambda c: c[1])[0]
            dot[t] = True
        else:
            rr = np.linalg.norm(P - piv, axis=1)
            j3 = radial_profile(P, piv, P[rr.argmax()])
            if j3 is None:
                continue
            v = j3 - piv
            j = piv + v / (np.linalg.norm(v) + 1e-9) * L1
        th1 = ang(piv, j)
        dj = np.linalg.norm(P - j, axis=1)
        back = ang(j, piv)
        angs = np.arctan2(P[:, 0] - j[0], -(P[:, 1] - j[1]))
        keep = (np.abs(wrap(angs - back)) > FOLD_TOL) & (dj > 2.0)
        if keep.any() and dj[keep].max() >= 0.6 * L1:
            a, dk = angs[keep], dj[keep]
            a = a[dk >= dk.max() - 2.0]
            ref = a[np.argmin(np.abs(wrap(a - prev)))] if prev is not None else \
                float(np.arctan2(np.sin(a).mean(), np.cos(a).mean()))      # circular (probe2's median breaks at +-pi)
            sel = np.abs(wrap(a - ref)) < 0.3
            th2 = float(np.arctan2(np.sin(a[sel]).mean(), np.cos(a[sel]).mean()))
            L2_obs[t] = dk.max()
        else:
            th2 = back
            fold[t] = True
        st[t, 1], st[t, 2] = th1, th2
        ok[t] = True
        prev = th2
    L2 = float(np.nanmedian(L2_obs)) if np.isfinite(L2_obs).any() else np.nan
    flag = ~ok | fold | (np.abs(L2_obs - L2) > L2_DEV)
    for k in (1, 2):
        dth = wrap(np.diff(st[:, k]))
        with np.errstate(invalid="ignore"):
            spike = (np.abs(dth[:-1]) > SPIKE) & (np.abs(dth[:-1] + dth[1:]) < 0.3)
        idx = np.flatnonzero(spike) + 1
        out["n_spike"] += len(idx)
        flag[idx] = True
    st[:, 3] = flag
    cw = [o["cart_w"] for o in P1 if o]
    out.update(L1=L1, L2=L2, cart_w=float(np.median(cw)), n_ok=int(ok.sum()), n_dot=int(dot.sum()),
               n_fold=int(fold.sum()), n_l2dev=int((np.abs(L2_obs - L2) > L2_DEV).sum()),
               ms=(time.perf_counter() - t0) / T * 1e3)
    return out


def velocities(q, flag):
    """q (T, 3) [x, th1, th2], flag (T,) -> v (T, 3) backward differences x FPS (angles wrapped), valid (T,) =
    t >= 1 and flag_t = flag_{t-1} = 0."""
    q = np.asarray(q, np.float64)
    dq = np.diff(q, axis=0)
    dq[:, 1:] = wrap(dq[:, 1:])
    v = np.zeros_like(q)
    v[1:] = dq * FPS
    f = np.asarray(flag) != 0
    valid = np.zeros(len(q), bool)
    valid[1:] = ~f[1:] & ~f[:-1]
    return v.astype(np.float32), valid


def smooth(q, flag):
    """q (T, 3) [x, th1, th2] -> q~: Savitzky-Golay (window 7, order 2) over each run of unflagged finite frames,
    angles unwrapped within the run and wrapped back.  Flagged frames keep their raw values and no run is smoothed
    across them; runs shorter than the window stay raw."""
    q = np.array(q, np.float64)
    ok = (np.asarray(flag) == 0) & np.isfinite(q).all(1)
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(np.int8), 0]))
    for lo, hi in zip(edges[::2], edges[1::2]):
        if hi - lo < SG_WINDOW:
            continue
        seg = q[lo:hi].copy()
        seg[:, 1:] = np.unwrap(seg[:, 1:], axis=0)
        seg = savgol_filter(seg, SG_WINDOW, SG_ORDER, axis=0)
        seg[:, 1:] = wrap(seg[:, 1:])
        q[lo:hi] = seg
    return q


def start_kind(th1, th2):
    """upright: t = 0..31 all |th| < 0.45; hanging: t = 0 both |wrap(th - pi)| < 0.3; else mid."""
    a1, a2 = np.abs(th1[:32]), np.abs(th2[:32])
    if len(a1) >= 32 and bool(np.all(a1 < UPRIGHT) and np.all(a2 < UPRIGHT)):
        return "upright"
    if abs(wrap(th1[0] - np.pi)) < HANG_TOL and abs(wrap(th2[0] - np.pi)) < HANG_TOL:
        return "hanging"
    return "mid"


# -- all episodes --------------------------------------------------------------------------------------------

_D = None
_RAIL = None


def _init(work):
    global _D, _RAIL
    import data as D
    _D = D.Data(work)
    _RAIL = {int(k): v for k, v in json.load(open(os.path.join(work, "analysis.json")))["rail_row_by_id"].items()}


def _run(e):
    return e, label_episode(_D.ep_frames(e), _D.backgrounds[e], _RAIL[int(_D.ids[e])])


def label_all(d, workers: int = 12, log=print):
    """-> states (N_frames, 4) f32, episodes dict of per-episode arrays (design §2.2 step 6 + counts)."""
    states = np.full((len(d.frames), 4), np.nan, np.float32)
    keys = ("L1_px", "L2_px", "cart_w_px", "rail_row", "c_rail", "D_px", "leg_flag", "n_ok", "n_dot", "n_fold",
            "n_l2dev", "n_spike", "ms", "leg_left", "leg_right")
    ep = {k: np.full(d.n_episodes, np.nan) for k in keys}
    kind = np.empty(d.n_episodes, dtype="<U7")
    t0 = time.time()
    with mp.Pool(workers, initializer=_init, initargs=(d.work,)) as pool:
        for i, (e, r) in enumerate(pool.imap_unordered(_run, range(d.n_episodes), chunksize=4)):
            states[d.offsets[e]:d.offsets[e + 1]] = r["states"]
            for k_out, k_in in (("L1_px", "L1"), ("L2_px", "L2"), ("cart_w_px", "cart_w"), ("rail_row", "rail_row"),
                                ("c_rail", "c_rail"), ("D_px", "D_px"), ("leg_flag", "leg_flag"), ("n_ok", "n_ok"),
                                ("n_dot", "n_dot"), ("n_fold", "n_fold"), ("n_l2dev", "n_l2dev"),
                                ("n_spike", "n_spike"), ("ms", "ms")):
                ep[k_out][e] = r[k_in]
            ep["leg_left"][e], ep["leg_right"][e] = r["legs"]
            kind[e] = start_kind(r["states"][:, 1], r["states"][:, 2])
            if (i + 1) % 100 == 0:
                log(f"  states: {i + 1}/{d.n_episodes} ({time.time() - t0:.0f} s)")
    ep["kind"] = kind
    return states, ep
