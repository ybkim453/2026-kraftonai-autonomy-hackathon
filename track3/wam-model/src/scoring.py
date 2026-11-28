"""Local approximation of the 3-1 score (e_t, T, s_pred), the copy-last floor and the reconstruction baseline.

Official definitions (design v5 §5.1): d = I - B, obj(p) = ||d(p) - mean_c(d(p))||_2 > 30;
R = |F ∩ dil2(M)| / |M|, P = |M ∩ dil2(F)| / |F| (each capped at 1, P = 1 when F is empty);
dil2 = 4-neighbour binary dilation twice (Manhattan <= 2); e_t = 1 - 2PR/(P+R); tau = 0.25 strict;
T = first frame of the first run of 3 consecutive e_t > tau.
Assumptions: static background B = per-episode temporal median; R = 1 when M is empty; both empty -> e = 0.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, generate_binary_structure

import data as D
from wam import contract as CT

TAU = 0.25
RUN = 3
L = 32
MASK_THRESH = 30.0
DILATE_ITERS = 2
CROSS = generate_binary_structure(2, 1)
METRIC = "official-v5"


def object_mask(frame_u8, bg_u8) -> np.ndarray:
    """||(I - B) - mean_c(I - B)||_2 > 30 per pixel."""
    d = np.asarray(frame_u8, dtype=np.float32) - np.asarray(bg_u8, dtype=np.float32)
    d = d - d.mean(axis=-1, keepdims=True)
    return np.sqrt((d * d).sum(axis=-1)) > MASK_THRESH


def object_mask_torch(frames, bg):
    """frames, bg (B, 3, R, R) float in [0, 1] -> (B, R, R) float weight, same rule as `object_mask`."""
    d = (frames - bg) * 255.0
    d = d - d.mean(dim=1, keepdim=True)
    return (d.pow(2).sum(dim=1).sqrt() > MASK_THRESH).float()


def dilate(m: np.ndarray) -> np.ndarray:
    return binary_dilation(m, structure=CROSS, iterations=DILATE_ITERS)


def frame_error(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """e_t = 1 - F1.  F = pred (generated), M = gt."""
    n_f, n_m = int(pred_mask.sum()), int(gt_mask.sum())
    if n_f == 0 and n_m == 0:
        return 0.0
    P = 1.0 if n_f == 0 else min((gt_mask & dilate(pred_mask)).sum() / n_f, 1.0)
    R = 1.0 if n_m == 0 else min((pred_mask & dilate(gt_mask)).sum() / n_m, 1.0)
    if P + R == 0:
        return 1.0
    return float(1.0 - 2.0 * P * R / (P + R))


def failure_index(errors, tau: float = TAU, run: int = RUN) -> int:
    e = np.asarray(errors)
    bad = e > tau
    for t in range(len(e) - run + 1):
        if bad[t:t + run].all():
            return t
    return len(e)


def episode_score(errors) -> tuple:
    e = np.asarray(errors, dtype=np.float64)
    T = failure_index(e)
    return float(CT.SCORE_POINTS * (1.0 - e[:T]).sum() / len(e)), T


def score_frames(pred_u8, gt_u8, bg_u8) -> dict:
    """pred, gt uint8 (L, R, R, 3); bg uint8 (R, R, 3)."""
    errs = [frame_error(object_mask(p, bg_u8), object_mask(g, bg_u8)) for p, g in zip(pred_u8, gt_u8)]
    s, T = episode_score(errs)
    return dict(s_pred=s, T=T, errors=errs)


# -- floors -------------------------------------------------------------------------------------


def stem_roundtrip(stem_sub, frames_u8) -> np.ndarray:
    """decode(encode(frames)) through a runner Submission's stem graphs; uint8 (n, R, R, 3) -> uint8."""
    grid = stem_sub.visual_encode(frames_u8)
    fr = stem_sub.run("visual_decode", z_final=grid[:, None])["frames"][:, 0]
    return CT.quantize(fr.transpose(0, 2, 3, 1))


def copy_last(stem_sub, frame31_u8, n: int = L) -> np.ndarray:
    """The scorer's floor: the last context frame through the kit's reference stem, repeated."""
    one = stem_roundtrip(stem_sub, frame31_u8[None])[0]
    return np.repeat(one[None], n, axis=0)


def oracle(stem_sub, gt_u8) -> np.ndarray:
    """Reconstruction baseline: decode(encode(GT future frames))."""
    return stem_roundtrip(stem_sub, gt_u8)


# -- rail-top proxy (stage 0 ③, D2 r_t) ---------------------------------------------------------

RAIL_BRIGHT = 20.0          # rail bar is brighter than the wall: gray > median(gray) + 20
RAIL_BAND = 0.5             # rail rows: bright-pixel fraction >= 0.5 x its maximum (the bar spans 27-60 % of the width,
                            # the legs 2-3 px, so the bar rows dominate)


def rail_row(bg_u8) -> int:
    """Top row of the rail bar in the background (the cart sits on it; a standing pendulum is above it)."""
    g = np.asarray(bg_u8, dtype=np.float32).mean(axis=-1)
    frac = (g > np.median(g) + RAIL_BRIGHT).mean(axis=1)
    r = int(frac.argmax())
    while r > 0 and frac[r - 1] >= RAIL_BAND * frac.max():     # walk up the contiguous bar rows only (a standing-
        r -= 1                                                  # pendulum ghost in the median sits above, separated)
    return r


def rail_ratio(mask: np.ndarray, rail: int) -> float:
    """r_t: fraction of object pixels above the rail top (0 when the mask is empty)."""
    n = mask.sum()
    return float(mask[:rail].sum() / n) if n else 0.0


def upright_proxy(r, thresh: float, run: int = 5) -> np.ndarray:
    """u_t ≈ every step inside a run of at least `run` consecutive steps with r_s > thresh (the rules' condition)."""
    above = np.asarray(r) > thresh
    u = np.zeros(len(above), bool)
    start = 0
    for t in range(len(above) + 1):
        if t == len(above) or not above[t]:
            if t - start >= run:
                u[start:t] = True
            start = t + 1
    return u
