"""analysis_v9: freeA dynamics + optional extra terms (all neutral at 0), shooting fit, vectorised rollout, scores.

Extra terms (name: form, added to freeA accel numerators unless stated):
  surge  X_rr: +X_rr r^2      X_vv: -X_vv v^2      X_uuu: -X_uuu u^3
  thrust t_u: T>0 -> T (1 - t_u u)                 b_u: B -> B max(1 - b_u |u|, 0)
         L_d: azimuth lift, lateral L_d u|u| sin(d) at the stern (fy += L, n -= ARM L)
         s_Tu: stern side force from inflow, lateral s_Tu T u sin(d) (fy += , n -= ARM .)
  sway   Y_uv: -Y_uv |u| v    Y_r: -Y_r r          Y_rr: -Y_rr r|r|
  yaw    N_ur: -N_ur |u| r    N_v: -N_v v          N_vv: -N_vv v|v|    N_rrr: -N_rrr r^3   N_uur: -N_uur u^2 r
         N_uvv: -N_uvv u v|v|  (Munk moment growth)  c_uv3: -c_uv3 u v^3 ... see accel
  inertia M_vr: off-diagonal sway-yaw mass (solve 2x2)
  actuator dtau_B: bow lag tau_T + dtau_B
"""
import os
import sys

import numpy as np
from scipy.optimize import least_squares

ROOT = '.'
sys.path.insert(0, ROOT)
import fit as F                                        # noqa: E402
from usvsim import metric                              # noqa: E402

ARM, KS, KB, DM, DT = 1.2, 400.0, 150.0, np.pi / 2, 0.05
CMD, ST, LSET = F.CMD, F.ST, F.LSET
NAMES = list(LSET.names)
BASE_FREE = list(F.VARIANTS['free_krev_a123'])
EXTRA = ['X_rr', 'X_vv', 'X_uuu', 't_u', 'b_u', 'L_d', 's_Tu', 'Y_uv', 'Y_r', 'Y_rr', 'N_ur', 'N_v', 'N_vv',
         'N_rrr', 'N_uur', 'N_uvv', 'M_vr', 'dtau_B', 'c_uv_abs', 'N_dT', 'X_dd', 'b_q', 'Y_uvx', 'N_uvx', 'dz_B', 'dz_d', 'dz_T', 'k_B', 'dzr_B', 'db_d', 'db_T', 'db_B', 'dza_d', 'dza_T', 'dza_B', 'bl_d', 'q_d', 'q_T', 'q_B', 'bl_T', 'bl_B', 'sv_d']
SCALE = dict(X_rr=100., X_vv=100., X_uuu=20., t_u=0.1, b_u=0.2, L_d=50., s_Tu=50., Y_uv=100., Y_r=50., Y_rr=100.,
             N_ur=200., N_v=50., N_vv=200., N_rrr=200., N_uur=100., N_uvv=200., M_vr=20., dtau_B=0.1,
             c_uv_abs=200., N_dT=50., X_dd=50., b_q=0.3, Y_uvx=100., N_uvx=200., dz_B=0.03, dz_d=0.02, dz_T=0.03, k_B=0.1, dzr_B=0.03)
START = dict(dz_B=0.01, dz_d=0.01, dz_T=0.01, dzr_B=0.01, db_d=0.01, db_T=0.01, db_B=0.01, dza_d=0.01, dza_T=0.01,
             dza_B=0.01, bl_d=0.01, bl_T=0.01, bl_B=0.01, sv_d=0.01)
LBX = dict(dtau_B=-0.25, dz_B=0.0, dz_d=0.0, dz_T=0.0, dzr_B=0.0, db_d=0., db_T=0., db_B=0., dza_d=0., dza_T=0., dza_B=0.,
           bl_d=0., bl_T=0., bl_B=0., sv_d=0.)


def full(p):
    q = dict(p)
    for k in EXTRA:
        q.setdefault(k, 0.0)
    return q


def dz(x, w):
    return np.sign(x) * np.maximum(np.abs(x) - w, 0.0)


def actuators(p, cmd):
    """dz_*: dead-zone on the command (before lag / rate limit); dzr_B: dead-zone rescaled so |B|=1 -> 1;
    k_B: bow gain (1 + k_B)."""
    cT, cd, cB = cmd[:, :, 0], np.clip(cmd[:, :, 1], -DM, DM), cmd[:, :, 2]
    if p.get('dz_T'):
        cT = dz(cT, p['dz_T'])
    if p.get('dz_d'):
        cd = dz(cd, p['dz_d'])
    if p.get('dz_B'):
        cB = dz(cB, p['dz_B'])
    if p.get('dzr_B'):
        cB = dz(cB, p['dzr_B']) / (1 - p['dzr_B'])
    if p.get('k_B'):
        cB = cB * (1 + p['k_B'])
    for k, c in (('db_T', 0), ('db_d', 1), ('db_B', 2)):
        if p.get(k):
            x = (cT, cd, cB)[c]
            x = np.where(np.abs(x) > p[k], x, 0.0)
            cT, cd, cB = [x if q == c else y for q, y in enumerate((cT, cd, cB))]
    for k, c in (('q_T', 0), ('q_d', 1), ('q_B', 2)):
        if p.get(k):
            x = (cT, cd, cB)[c]
            x = p[k] * np.round(x / p[k])
            cT, cd, cB = [x if q == c else y for q, y in enumerate((cT, cd, cB))]
    if p.get('bl_T'):
        cT = backlash(cT, 1e9, p['bl_T'])
    if p.get('bl_B'):
        cB = backlash(cB, 1e9, p['bl_B'])
    T = F.first_order(cT, p['tau_T'])
    B = F.first_order(cB, p['tau_T'] + p.get('dtau_B', 0.0))
    if p.get('sv_d'):
        d = servo(cd, p['rate_d'], p['sv_d'])
    else:
        d = backlash(cd, p['rate_d'], p['bl_d']) if p.get('bl_d') else F.rate_limit(cd, p['rate_d'])
    if p.get('dza_T'):
        T = dz(T, p['dza_T'])
    if p.get('dza_d'):
        d = dz(d, p['dza_d'])
    if p.get('dza_B'):
        B = dz(B, p['dza_B'])
    return T, d, B


def servo(x, rmax, w):
    """rate-limited azimuth servo with dead-band w: starts moving when |cmd - d| > w, then moves to the command."""
    lim = rmax * DT
    y = np.empty_like(x)
    prev = np.zeros(x.shape[0])
    moving = np.zeros(x.shape[0], bool)
    for k in range(x.shape[1]):
        e = x[:, k] - prev
        moving = moving | (np.abs(e) > w)
        step = np.where(moving, np.clip(e, -lim, lim), 0.0)
        prev = prev + step
        moving = moving & (np.abs(x[:, k] - prev) > 1e-12)
        y[:, k] = prev
    return y


def backlash(x, rmax, w):
    """rate-limited azimuth with play w: moves only when |cmd - d| > w, toward cmd -/+ w."""
    lim = rmax * DT
    y = np.empty_like(x)
    prev = np.zeros(x.shape[0])
    for k in range(x.shape[1]):
        e = x[:, k] - prev
        tgt = np.where(e > w, x[:, k] - w, np.where(e < -w, x[:, k] + w, prev))
        prev = prev + np.clip(tgt - prev, -lim, lim)
        y[:, k] = prev
    return y


def deriv(p, u, v, r, T, d, B):
    """body accelerations from state and actuator state (lagged T, rate-limited d, lagged B)."""
    g = np.maximum(p['k_rev'] + p['k_u_rev'] * u, 0.0)
    Te = np.where(T < 0, T * g, T)
    if p['t_u']:
        Te = np.where(Te > 0, Te * (1 - p['t_u'] * u), Te)
    Be = B * np.maximum(1 - p['b_u'] * np.abs(u), 0.0) if p['b_u'] else B
    if p['b_q']:
        Be = Be + p['b_q'] * (Be * np.abs(Be) - Be)
    sd, cd = np.sin(d), np.cos(d)
    fys = KS * Te * sd
    fyb = KB * Be
    fx = KS * Te * cd
    lat = 0.0
    if p['L_d']:
        lat = lat + p['L_d'] * u * np.abs(u) * sd
    if p['s_Tu']:
        lat = lat + p['s_Tu'] * Te * u * sd
    fy = fys + fyb + lat
    n = ARM * (fyb - fys - lat)
    if p['N_dT']:
        n = n - p['N_dT'] * Te * sd * np.abs(u)
    dX = np.where(u < 0, (p['X_u_rev'] - p['X_u']) * u + (p['X_uu_rev'] - p['X_uu']) * u * np.abs(u), 0.0)
    X = fx + p['c_vr'] * v * r - p['X_u'] * u - p['X_uu'] * u * np.abs(u) - dX
    if p['X_rr']:
        X = X + p['X_rr'] * r * r
    if p['X_vv']:
        X = X - p['X_vv'] * v * v
    if p['X_uuu']:
        X = X - p['X_uuu'] * u ** 3
    if p['X_dd']:
        X = X - p['X_dd'] * u * np.abs(u) * sd * sd
    Y = fy - p['c_ur'] * u * r - p['Y_v'] * v - p['Y_vv'] * v * np.abs(v) - p['Y_vr'] * v * np.abs(r)
    if p['Y_uv']:
        Y = Y - p['Y_uv'] * np.abs(u) * v
    if p['Y_uvx']:
        Y = Y - p['Y_uvx'] * u * v
    if p['Y_r']:
        Y = Y - p['Y_r'] * r
    if p['Y_rr']:
        Y = Y - p['Y_rr'] * r * np.abs(r)
    N = n - p['c_uv'] * u * v - p['N_r'] * r - p['N_rr'] * r * np.abs(r) - p['N_vr'] * r * np.abs(v)
    if p['N_ur']:
        N = N - p['N_ur'] * np.abs(u) * r
    if p['N_uvx']:
        N = N - p['N_uvx'] * u * r
    if p['N_v']:
        N = N - p['N_v'] * v
    if p['N_vv']:
        N = N - p['N_vv'] * v * np.abs(v)
    if p['N_rrr']:
        N = N - p['N_rrr'] * r ** 3
    if p['N_uur']:
        N = N - p['N_uur'] * u * u * r
    if p['N_uvv']:
        N = N - p['N_uvv'] * u * v * np.abs(v)
    if p['c_uv_abs']:
        N = N - p['c_uv_abs'] * np.abs(u) * u * v
    du = X / p['mass']
    m22, m33 = p['mass'] + p['m_ay'], p['izz']
    if p['M_vr']:
        det = m22 * m33 - p['M_vr'] ** 2
        dv = (m33 * Y - p['M_vr'] * N) / det
        dr = (m22 * N - p['M_vr'] * Y) / det
    else:
        dv, dr = Y / m22, N / m33
    return du, dv, dr


def windows(p, W, act, H, st=ST):
    """(K,H/2,3) predicted u,v,r at samples j+1..j+H/2 from the measured state at j (as fit.windows 'vel')."""
    T, d, B = act
    i, j = W[:, 0], W[:, 1]
    u, v, r = st[i, j, 3], st[i, j, 4], st[i, j, 5]
    pred = np.empty((len(W), H // 2, 3))
    for k in range(H):
        tk = 2 * j + 2 + k
        du, dv, dr = deriv(p, u, v, r, T[i, tk], d[i, tk], B[i, tk])
        u, v, r = u + DT * du, v + DT * dv, r + DT * dr
        if k % 2 == 1:
            pred[:, k // 2] = np.stack([u, v, r], 1)
    return pred


def make_W(rows, H=40, stride=10, j_end=None):
    j_end = ST.shape[1] - H // 2 - 1 if j_end is None else j_end
    return np.array([(i, j) for i in rows for j in range(0, j_end, stride)])


def meas_of(W, H):
    return np.stack([ST[W[:, 0], W[:, 1] + 1 + k, 3:6] for k in range(H // 2)], 1)


def cost(p, W, H=40):
    p = full(p)
    r = (windows(p, W, actuators(p, CMD), H) - meas_of(W, H)) / F.SIG_VEL
    return float((r ** 2).sum())


def cost_rows(p, W, H=40):
    """per-window cost (K,)"""
    p = full(p)
    r = (windows(p, W, actuators(p, CMD), H) - meas_of(W, H)) / F.SIG_VEL
    return (r ** 2).sum((1, 2))


def x0_for(free, start=None):
    base = dict(F.X0)
    base.update(START)
    start = start or {}
    return np.array([start.get(k, base.get(k, 0.0)) for k in free])


def fit(rows, free, start=None, H=40, stride=10, W=None, prior=None, max_nfev=400, fixed=None):
    """free: list of keys. start: dict of starting values (defaults F.X0, extras 0). prior=(lam, ref dict, scale dict)
    adds sqrt(lam)(x-ref)/scale residuals. fixed: dict of non-free values (default F.X0-derived neutral)."""
    if W is None:
        W = make_W(rows, H, stride)
    meas = meas_of(W, H)
    base = full(fixed if fixed is not None else F.expand(np.array([]), []))
    x0 = x0_for(free, start)
    lb = [F.LB.get(k, LBX.get(k, -np.inf)) for k in free]
    x0 = np.maximum(x0, lb)

    def tie(p):
        for k, ref in (('X_u_rev', 'X_u'), ('X_uu_rev', 'X_uu')):
            if k not in free:
                p[k] = p[ref]
        return p

    def res(x):
        p = dict(base)
        p.update(zip(free, x))
        p = tie(p)
        rr = ((windows(p, W, actuators(p, CMD), H) - meas) / F.SIG_VEL).ravel()
        if prior is not None:
            lam, ref, sc = prior
            rr = np.concatenate([rr, np.sqrt(lam) * (x - np.array([ref[k] for k in free])) / np.array([sc[k] for k in free])])
        return rr
    out = least_squares(res, x0, bounds=(lb, np.inf), method='trf', x_scale='jac', max_nfev=max_nfev)
    p = dict(base)
    p.update(zip(free, out.x))
    return tie(p), 2 * out.cost, out.nfev, out.status


def rollout(p, cmds=CMD):
    """open loop from rest for all replays, logged like data.replay_one (sample after tick 2j+1). (N,600,6)"""
    p = full(p)
    T, d, B = actuators(p, cmds)
    N, TT, _ = cmds.shape
    x = y = psi = u = v = r = np.zeros(N)
    out = np.empty((N, TT // 2, 6))
    for k in range(TT):
        du, dv, dr = deriv(p, u, v, r, T[:, k], d[:, k], B[:, k])
        cp, sp = np.cos(psi), np.sin(psi)
        x, y, psi = x + DT * (u * cp - v * sp), y + DT * (u * sp + v * cp), psi + DT * r
        u, v, r = u + DT * du, v + DT * dv, r + DT * dr
        if k % 2 == 1:
            out[:, k // 2] = np.stack([x, y, psi, u, v, r], 1)
    return out
