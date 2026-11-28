"""Design v2 §5 A ⑥: synthetic-frame geometry, leg detection, velocity unwrap / flags, start kind."""
import itertools

import numpy as np
import pytest

import states as S

R = 128
RAIL = 64
BG = (120, 120, 120)
RAIL_RGB = (175, 175, 175)
ORANGE = (235, 130, 40)
BLUE = (40, 70, 230)
DARK = (20, 20, 20)
CART_W, CART_H = 10, 7


def _disc(img, cx, cy, r, rgb):
    yy, xx = np.mgrid[:R, :R]
    img[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = rgb


def _segment(img, p0, p1, half, rgb):
    yy, xx = np.mgrid[:R, :R]
    P = np.stack([xx.ravel(), yy.ravel()], 1).astype(float)
    d = S.seg_dist(P, p0, p1).reshape(R, R)
    img[d <= half] = rgb


def background(D=30, legs=True):
    img = np.empty((R, R, 3), np.uint8)
    img[:] = BG
    l, r = 64 - D, 64 + D
    img[RAIL:RAIL + 3, l:r + 2] = RAIL_RGB
    if legs:
        img[RAIL + 3:RAIL + 46, l:l + 2] = RAIL_RGB
        img[RAIL + 3:RAIL + 46, r:r + 2] = RAIL_RGB
    return img


def render(bg, x, th1, th2, L1, L2):
    """Cart centred on (64 + x, RAIL) straddling the rail; pivot = cart centre; links from the pivot."""
    img = bg.copy()
    cx, cy = 64 + x, RAIL
    img[cy - CART_H // 2:cy + CART_H // 2 + 1, cx - CART_W // 2:cx + CART_W // 2 + 1] = ORANGE
    piv = np.array([cx, cy], float)
    j = piv + L1 * np.array([np.sin(th1), -np.cos(th1)])
    tip = j + L2 * np.array([np.sin(th2), -np.cos(th2)])
    _segment(img, piv, j, 1.0, BLUE)
    _segment(img, j, tip, 1.0, BLUE)
    _disc(img, cx, cy, 0.6, DARK)
    _disc(img, j[0], j[1], 0.75, DARK)                 # 1-4 px, like the real renders (1-3 dark px)
    return img


TH1 = [-2.5, -1.2, 0.0, 0.8, 2.0]
TH2 = [-2.8, -1.5, 0.2, 1.0, 2.6]
XS = [-20, -10, 0, 8, 18]
L1S = [15, 17, 19, 21]
L2S = [13, 15, 17, 19, 21]


def _label_grid(L1, L2):
    bg = background()
    grid = list(itertools.product(TH1, TH2, XS))
    frames = np.stack([render(bg, x, a, b, L1, L2) for a, b, x in grid])
    r = S.label_episode(frames, bg, RAIL)
    th1 = np.array([g[0] for g in grid])
    th2 = np.array([g[1] for g in grid])
    xs = np.array([g[2] for g in grid], float)
    return r, th1, th2, xs


@pytest.mark.parametrize("L1,L2", list(itertools.product(L1S, L2S))[::4] + [(21, 21), (15, 13)])
def test_synthetic_geometry(L1, L2):
    r, th1, th2, xs = _label_grid(L1, L2)
    st = r["states"]
    assert r["n_ok"] == len(th1)
    assert abs(r["L1"] - L1) < 1.5 and abs(r["L2"] - L2) < 1.5
    assert abs(r["cart_w"] - (CART_W + 1)) <= 1
    assert np.abs(S.wrap(st[:, 1] - th1)).max() < 0.05
    assert np.abs(S.wrap(st[:, 2] - th2)).max() < 0.05
    assert np.abs(st[:, 0] - (64 + xs)).max() <= 0.5
    assert r["leg_flag"] == 0 and abs(r["c_rail"] - 64.5) <= 1 and abs(r["D_px"] - 30) <= 1


def test_synthetic_geometry_small_l1_resolution():
    """L1 = 13 px (the real episodes have 11-15 px): the joint dot is a 1-3 px binary blob, so th1 is quantised to
    about 0.5-0.7 px / L1 = 0.04-0.055 rad per frame.  Pinned here as the labeller's angular resolution."""
    r, th1, th2, xs = _label_grid(13, 15)
    err = np.abs(S.wrap(r["states"][:, 1] - th1))
    assert err.max() < 0.06 and np.sqrt((err ** 2).mean()) < 0.03
    assert np.abs(S.wrap(r["states"][:, 2] - th2)).max() < 0.05


def test_rail_legs_columns_and_flag():
    for D in (22, 30, 41):
        c, Dpx, flag, legs = S.rail_legs(background(D), RAIL)
        assert flag == 0
        assert abs(legs[0] - (64 - D + 0.5)) <= 1 and abs(legs[1] - (64 + D + 0.5)) <= 1
        assert abs(Dpx - D) <= 1 and abs(c - 64.5) <= 1
    c, Dpx, flag, legs = S.rail_legs(background(legs=False), RAIL)
    assert flag == 1 and np.isnan(Dpx)
    bg = background(30)                                   # asymmetric: shift the legs 20 px -> |c_rail - 64| > 12
    shifted = np.roll(bg, 20, axis=1)
    c, Dpx, flag, legs = S.rail_legs(shifted, RAIL)
    assert flag == 1 and abs(c - 84.5) <= 1


def test_velocities_constant_rate_and_wrap():
    T = 40
    t = np.arange(T)
    q = np.stack([0.02 * t, 3.0 + 0.3 * t, -3.0 - 0.2 * t], 1)
    q[:, 1:] = S.wrap(q[:, 1:])                           # stored angles cross +-pi several times
    v, valid = S.velocities(q, np.zeros(T))
    assert np.allclose(v[1:, 0], 0.02 * S.FPS, atol=1e-5)
    assert np.allclose(v[1:, 1], 0.3 * S.FPS, atol=1e-4)
    assert np.allclose(v[1:, 2], -0.2 * S.FPS, atol=1e-4)
    assert not valid[0] and valid[1:].all()
    flag = np.zeros(T)
    flag[10] = 1
    _, valid = S.velocities(q, flag)
    assert not valid[10] and not valid[11] and valid[9] and valid[12]


def test_smooth_keeps_constant_rate_and_invariant():
    T = 40
    t = np.arange(T)
    q = np.stack([0.02 * t, 3.0 + 0.3 * t, -3.0 - 0.2 * t], 1)
    q[:, 1:] = S.wrap(q[:, 1:])
    qs = S.smooth(q, np.zeros(T))
    assert np.allclose(qs[:, 0], q[:, 0], atol=1e-9) and np.allclose(S.wrap(qs[:, 1:] - q[:, 1:]), 0, atol=1e-9)
    v, _ = S.velocities(qs, np.zeros(T))
    assert np.allclose(v[1:, 1], 0.3 * S.FPS, atol=1e-4) and np.allclose(v[1:, 2], -0.2 * S.FPS, atol=1e-4)
    rng = np.random.default_rng(0)
    qn = qs + rng.normal(0, 0.03, qs.shape)
    qn[:, 1:] = S.wrap(qn[:, 1:])
    qs = S.smooth(qn, np.zeros(T))
    v, _ = S.velocities(qs, np.zeros(T))
    dq = np.diff(qs, axis=0)
    dq[:, 1:] = S.wrap(dq[:, 1:])
    assert np.allclose(dq, v[1:] * S.DT, atol=1e-6)        # q_{t+1} - q_t = dt * v_{t+1} on the smoothed labels


def test_smooth_does_not_cross_flags():
    T = 40
    rng = np.random.default_rng(1)
    q = rng.normal(0, 0.1, (T, 3))
    flag = np.zeros(T)
    flag[20] = 1
    flag[30:33] = 1                                       # run 33..39 has exactly 7 frames; run 21..29 has 9
    q[20] = np.nan
    a = S.smooth(q, flag)
    q2 = q.copy()
    q2[21:] += 5.0                                        # changing the other side must not move frames 0..19
    b = S.smooth(q2, flag)
    assert np.allclose(a[:20], b[:20])
    assert np.isnan(a[20]).all() and np.allclose(a[30:33], q[30:33])
    assert not np.allclose(a[:20], q[:20]) and not np.allclose(a[33:], q[33:])
    from scipy.signal import savgol_filter
    assert np.allclose(a[:20, 0], savgol_filter(q[:20, 0], 7, 2))
    flag2 = np.zeros(T)
    flag2[5] = 1                                          # run 0..4 is shorter than the window -> raw
    assert np.allclose(S.smooth(q, flag2)[:5], q[:5])


def test_start_kind():
    T = 40
    z = np.zeros(T)
    assert S.start_kind(z + 0.1, z - 0.2) == "upright"
    up = z + 0.1
    up[20] = 0.5
    assert S.start_kind(up, z) == "mid"
    assert S.start_kind(z + np.pi - 0.1, z - np.pi + 0.1) == "hanging"
    assert S.start_kind(z + 1.0, z + 1.0) == "mid"
    nan = np.full(T, np.nan)
    assert S.start_kind(nan, nan) == "mid"


def test_state_dynamics_invariant():
    """q_{t+1} - q_t = DT * v_{t+1} for any dv, with and without a push added to the velocity first (design §3.2 D2)."""
    import torch
    import model as M
    torch.manual_seed(0)
    dyn = M.StateDynamics()
    B = 5
    q, v = torch.randn(B, 3) * 3, torch.randn(B, 3) * 5
    a, st, e = torch.rand(B) * 2 - 1, torch.rand(B, 3), torch.randn(B, 64)
    q1, v1 = dyn(q, v, a, st, e)
    assert torch.allclose(q1 - q, M.DT * v1, atol=1e-6)
    push = torch.zeros(B, 3)
    push[:, 1] = 2.0
    q2, v2 = dyn(q, v, a, st, e, push)
    assert torch.allclose(q2 - q, M.DT * v2, atol=1e-6)
    assert torch.allclose(v2 - v1, push, atol=1e-6)


def test_state_head_norm_buffers_in_state_dict():
    import torch
    import model as M
    h = M.StateHead()
    mu, sig = torch.arange(10.0), torch.arange(1.0, 11.0)
    h.set_norm(mu, sig)
    sd = h.state_dict()
    assert "mu" in sd and "sigma" in sd
    assert (sd["mu"][list(M.SINCOS)] == 0).all() and (sd["sigma"][list(M.SINCOS)] == 1).all()
    assert sd["mu"][0] == 0 and sd["mu"][9] == 9 and sd["sigma"][9] == 10
    h2 = M.StateHead()
    h2.load_state_dict(sd)
    assert torch.equal(h2.mu, h.mu) and torch.equal(h2.sigma, h.sigma)
