"""Multiple-shooting fit of submission_v2/sim.py on the released logs, then full open-loop replay score.

    python fit.py --variant tied_krev [--H 40] [--objective vel|pose --w_pose metric|noise]
                  [--x0_perturb P] [--dense] [--restart S] [--reg LAMBDA] [--loss soft_l1 --f_scale C]
                  [--group_w] [--out submission_v2/params.json]

Windows of H ticks start at every logged sample with a 1 s stride, initialised from the measured
state; the actuator state is propagated from the whole command history. Residual =
(predicted - measured u, v, r) / noise sigma; with `--objective pose` the window also propagates
x, y, heading, adds their residuals (weights `--w_pose`) and estimates one constant current per
replay as a nuisance. Port of shared/scripts/09_shoot.py with the dynamics taken from
submission_v2/sim.py so that the fitted model is the submitted model.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'submission_v2'))
import sim as simmod                                   # noqa: E402
from usvsim import data, metric                        # noqa: E402
from usvsim.plant import thruster_map                  # noqa: E402
from usvsim.submission import load                     # noqa: E402

DT = metric.DT
SIG_VEL = np.array([0.02, 0.02, np.radians(0.5)])
W_POSE = {'metric': (1.0, 0.2), 'noise': (0.02, np.radians(0.3))}
LSET = data.load('released')
CMD, ST = LSET.commands, LSET.states                   # (12,1200,3), (12,600,6)
GROUPS = LSET.scoring_groups()
E_BASE = data.anchors()['E_base_released']

X0 = dict(mass=269.4, m_ay=88.48, izz=385.1, X_u=59.57, X_uu=68.29, Y_v=373.3, Y_vv=641.1,
          N_r=1000., N_rr=524., c_vr=293.1, c_ur=298.6, c_uv=995.5, tau_T=0.3108,
          rate_d=0.5889, k_rev=0.6641,
          k_u_rev=0., X_u_rev=59.57, X_uu_rev=68.29, Y_vr=0., N_vr=0.)
LB = dict(mass=1., izz=1., X_u=0., X_uu=0., Y_v=0., Y_vv=0., N_r=0., N_rr=0., m_ay=-200.,
          tau_T=0., rate_d=0.05, k_rev=0., X_u_rev=0., X_uu_rev=0., dtau_rev=-0.25)
REG_KEYS = ('k_u_rev', 'X_u_rev', 'X_uu_rev', 'Y_vr', 'N_vr')
REG_REF = dict(X_u_rev='X_u', X_uu_rev='X_uu')                  # others shrink to 0
REG_SCALE = dict(k_u_rev=0.0703, X_u_rev=18.86, X_uu_rev=9.58, Y_vr=79.74, N_vr=549.5,
                 N_rru=100., dtau_rev=0.1, k_uu_rev=0.03)
X0_NEW = dict(N_rru=0., dtau_rev=0., k_uu_rev=0.)                 # v7 terms (sim7.py), only when free
X0_NEW.update(bl_d=0.01, dz_B=0.01, dz_T=0.01, X_dd=0.0, Y_uv=0.0)  # v10 S3 terms (sim10.py)
LB.update(bl_d=0.0, dz_B=0.0, dz_T=0.0)
_eb = np.array([E_BASE[g] for g in LSET.groups])
W_GROUP = (1 / _eb) / np.mean([1 / E_BASE[g] for g in GROUPS])  # per replay, group mean 1
ROLL_H, ROLL_FROM, ROLL_CAP, ROLL_EPS = 1200, 300, 3.0, 1e-12      # v5 O1: rollout from tick 0, samples 300..599
COMMON = ['mass', 'm_ay', 'izz', 'X_u', 'X_uu', 'Y_v', 'Y_vv', 'N_r', 'N_rr', 'c_uv', 'tau_T', 'rate_d']
COUPLING = {'tied': ['c'], 'free': ['c_vr', 'c_ur']}
TERMS = {'a1': ['k_u_rev'], 'a2': ['X_u_rev', 'X_uu_rev'], 'a3': ['Y_vr', 'N_vr'],
         'y1': ['N_rru'], 'r1': ['dtau_rev'], 'r2': ['k_uu_rev'],
         's1': ['bl_d', 'dz_B', 'dz_T'], 'xd': ['X_dd'], 'yv': ['Y_uv']}
VARIANTS = {}
for _b in ('free', 'tied'):
    for _k in ('_krev', ''):
        for _t in ('', 'a1', 'a2', 'a3', 'a12', 'a13', 'a23', 'a123'):
            VARIANTS[_b + _k + ('_' + _t if _t else '')] = (
                COMMON + COUPLING[_b] + (['k_rev'] if _k else [])
                + sum((TERMS['a' + d] for d in _t[1:]), []))
for _t in ('y1', 'r1', 'r2'):
    VARIANTS['free_krev_a123_' + _t] = VARIANTS['free_krev_a123'] + TERMS[_t]
VARIANTS['free_krev_s1'] = VARIANTS['free_krev'] + TERMS['s1']
VARIANTS['free_krev_s2'] = VARIANTS['free_krev_s1'] + TERMS['xd']
VARIANTS['free_krev_s3'] = VARIANTS['free_krev_s2'] + TERMS['yv']
VARIANT_LB = {'free_krev_s3': {'m_ay': 0.0}}
S3_KEYS = ('bl_d', 'dz_T', 'dz_B', 'X_dd', 'Y_uv')
VARIANT_SIM = {v: os.path.join(ROOT, '_workspace', 'v10', 'sim10.py')
               for v in ('free_krev_s1', 'free_krev_s2', 'free_krev_s3')}


V11_TERMS = {'mc': ['rho_m'], 'bq': ['b_u2'], 'mcbq': ['rho_m', 'b_u2']}
V11_UB = {'rho_m': 0.8}
X0_NEW.update(rho_m=0.0, b_u2=0.0)
for _name, _keys in V11_TERMS.items():
    _variant = 'free_krev_v11_' + _name
    VARIANTS[_variant] = VARIANTS['free_krev_s3'] + _keys
    VARIANT_LB[_variant] = {'m_ay': 0.0, 'rho_m': -0.8, 'b_u2': 0.0}
    VARIANT_SIM[_variant] = os.path.join(ROOT, '_workspace', 'v11', 'sim11.py')


V13_TERMS = {'rt': ['logtau_rev'], 'sc': ['sat_T'], 'rtsc': ['logtau_rev', 'sat_T']}
V13_UB = {'logtau_rev': 1.5, 'sat_T': 1.0}
X0_NEW.update(logtau_rev=0.0, sat_T=0.0)
for _name, _keys in V13_TERMS.items():
    _variant = 'free_krev_v13_' + _name
    VARIANTS[_variant] = VARIANTS['free_krev_s3'] + _keys
    VARIANT_LB[_variant] = {'m_ay': 0.0, 'logtau_rev': -1.5, 'sat_T': 0.0}
    VARIANT_SIM[_variant] = os.path.join(ROOT, '_workspace', 'v13', 'sim13.py')


def reverse_command_lag(p, x):
    """Additional time constant only for negative deadzoned/saturated target."""
    y = np.empty_like(x)
    prev = np.zeros(x.shape[0])
    tau0 = p['tau_T']
    tau1 = tau0 * __import__('math').exp(p['logtau_rev'])
    a0 = DT / tau0 if tau0 > DT else 1.0
    a1 = DT / tau1 if tau1 > DT else 1.0
    for k in range(x.shape[1]):
        alpha = np.where(x[:, k] < 0, a1, a0)
        prev = prev + alpha * (x[:, k] - prev)
        y[:, k] = prev
    return y


def use_sim(path):
    """Replace the dynamics module (default submission_v2/sim.py) by the .py at `path`."""
    global simmod
    simmod = load(path, name='sim_fit')


def sim_ok(variant):
    """A v10 variant needs a dynamics module that applies the S3 terms."""
    if variant.startswith('free_krev_v13_') and not {'logtau_rev', 'sat_T'} <= set(getattr(simmod, 'NEW_KEYS', ())):
        return False
    if variant.startswith('free_krev_v11_') and not {'rho_m', 'b_u2'} <= set(getattr(simmod, 'NEW_KEYS', ())):
        return False
    return variant not in VARIANT_SIM or (getattr(simmod, 'ACCEL_SD', False)
                                          and set(S3_KEYS) <= set(getattr(simmod, 'NEW_KEYS', ())))


def lb_of(variant):
    return [{**LB, **VARIANT_LB.get(variant, {})}.get(k, -np.inf) for k in VARIANTS[variant]]


def n_free(variant):
    return len(VARIANTS[variant])


def run_id(variant, H, objective, w_pose, x0_perturb=0.0, dense=False, restart=0.0, reg=0.0, loss='linear',
           f_scale=1.0, group_w=False, w_roll=0.0, ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=400):
    """`<variant>_H<H>_<objective>_<w_pose>` (+ `_r1` for a perturbed start, `_dense` for the dense solver,
    `_rs<S>`, `_reg<lambda>`, `_<loss><f_scale>`, `_gw` for the v4 options, `_roll<w>` for v5 O1,
    `_ftol<T>_xtol<T>_gtol<T>_nfev<N>` for non-default v6 tolerances)."""
    return '%s_H%d_%s_%s%s%s%s%s%s%s%s%s%s%s%s' % (variant, H, objective, w_pose if objective == 'pose' else '-',
                                                 '_r1' if x0_perturb else '', '_dense' if dense else '',
                                                 '_rs%g' % restart if restart else '', '_reg%g' % reg if reg else '',
                                                 '_%s%g' % (loss, f_scale) if loss != 'linear' else '',
                                                 '_gw' if group_w else '', '_roll%g' % w_roll if w_roll else '',
                                                 '_ftol%g' % ftol if ftol != 1e-8 else '',
                                                 '_xtol%g' % xtol if xtol != 1e-8 else '',
                                                 '_gtol%g' % gtol if gtol != 1e-8 else '',
                                                 '_nfev%d' % max_nfev if max_nfev != 400 else '')


def expand(x, free):
    """Free-variable vector -> full parameter dict for sim.py; absent terms take their neutral value."""
    p = dict(X0)
    p.update(zip(free, x[:len(free)]))
    if 'c' in p:
        p['c_vr'] = p['c_ur'] = p.pop('c')
    if 'k_rev' not in free:
        p['k_rev'] = 1.0
    if 'k_u_rev' not in free:
        p['k_u_rev'] = 0.0
    if 'X_u_rev' not in free:
        p['X_u_rev'] = p['X_u']
    if 'X_uu_rev' not in free:
        p['X_uu_rev'] = p['X_uu']
    if 'Y_vr' not in free:
        p['Y_vr'] = 0.0
    if 'N_vr' not in free:
        p['N_vr'] = 0.0
    return p


def x0_of(variant, x0_perturb=0.0, restart=0.0):
    """Structural initial values; `x0_perturb` = deterministic relative shift (+ at odd, - at even index);
    `restart` S = the same relative shift plus S * REG_SCALE on the terms whose initial value is 0."""
    free = VARIANTS[variant]
    x0_all = {**X0, **X0_NEW}
    x0 = np.array([x0_all['c_vr'] if k == 'c' else x0_all[k] for k in free])
    if x0_perturb:
        sign = np.where(np.arange(len(free)) % 2 == 1, 1.0, -1.0)
        x0 = x0 * (1.0 + x0_perturb * sign)
        x0 = np.maximum(x0, lb_of(variant))
    if restart:
        sign = np.where(np.arange(len(free)) % 2 == 1, 1.0, -1.0)
        step = np.array([REG_SCALE[k] if x0_all.get(k) == 0 else 0.0 for k in free])
        x0 = x0 * (1.0 + restart * sign) + restart * sign * step
        x0 = np.maximum(x0, lb_of(variant))
    return x0


def first_order(x, tau):
    """y_k = y_{k-1} + (dt/tau)(x_k - y_{k-1}) along axis 1, y_{-1} = 0; tau <= dt -> passthrough."""
    if tau <= DT:
        return x.copy()
    a = DT / tau
    y = np.empty_like(x)
    prev = np.zeros(x.shape[0])
    for k in range(x.shape[1]):
        prev = prev + a * (x[:, k] - prev)
        y[:, k] = prev
    return y


def rate_limit(x, rmax):
    lim = rmax * DT
    y = np.empty_like(x)
    prev = np.zeros(x.shape[0])
    for k in range(x.shape[1]):
        prev = prev + np.clip(x[:, k] - prev, -lim, lim)
        y[:, k] = prev
    return y


def dead_zone(x, w):
    return np.sign(x) * np.maximum(np.abs(x) - w, 0.0)


def backlash(x, rmax, w):
    """Rate-limited azimuth with play w: moves only when |cmd - d| > w, toward cmd -/+ w."""
    lim = rmax * DT
    y = np.empty_like(x)
    prev = np.zeros(x.shape[0])
    for k in range(x.shape[1]):
        e = x[:, k] - prev
        tgt = np.where(e > w, x[:, k] - w, np.where(e < -w, x[:, k] + w, prev))
        prev = prev + np.clip(tgt - prev, -lim, lim)
        y[:, k] = prev
    return y


def actuators(p, cmd):
    """Lagged / rate-limited actuator state per tick: (T_act, d_act, B_act), each (N,1200)."""
    cT, cB = cmd[:, :, 0], cmd[:, :, 2]
    if p.get('dz_T'):
        cT = dead_zone(cT, p['dz_T'])
    if p.get('dz_B'):
        cB = dead_zone(cB, p['dz_B'])
    if p.get('sat_T'):
        cT = cT / (1.0 + p['sat_T'] * np.abs(cT))
    lag = getattr(simmod, 'thrust_lag', None)
    T = lag(p, cT) if lag is not None and p.get('dtau_rev') else first_order(cT, p['tau_T'])
    if p.get('logtau_rev'):
        T = reverse_command_lag(p, cT)
    B = first_order(cB, p['tau_T'])
    dc = np.clip(cmd[:, :, 1], -simmod.DELTA_MAX, simmod.DELTA_MAX)
    d = backlash(dc, p['rate_d'], p['bl_d']) if p.get('bl_d') else rate_limit(dc, p['rate_d'])
    return T, d, B


def current(i, j_max=None):
    """Per-replay constant current from samples < j_max: ground velocity minus body velocity in the world frame, mean."""
    s = ST[i, :j_max]
    vg = (s[2:, :2] - s[:-2, :2]) / (2 * metric.DT * metric.LOG_EVERY)
    psi, u, v = s[1:-1, 2], s[1:-1, 3], s[1:-1, 4]
    vw = np.stack([u * np.cos(psi) - v * np.sin(psi), u * np.sin(psi) + v * np.cos(psi)], 1)
    return (vg - vw).mean(0)


def windows(p, W, act, st, H, objective='vel', cur=None):
    """W: (K,2) = (row, start sample j). Predicted state at samples j+1..j+H/2:
    'vel' -> (K,H/2,3) = (u,v,r); 'pose' -> (K,H/2,6) with x, y, psi drifted by cur[row] (K,2)."""
    T_act, d_act, B_act = act
    i, j = W[:, 0], W[:, 1]
    u, v, r = st[i, j, 3], st[i, j, 4], st[i, j, 5]
    pose = objective == 'pose'
    if pose:
        x, y, psi = st[i, j, 0], st[i, j, 1], st[i, j, 2]
        cx, cy = cur[i, 0], cur[i, 1]
    pred = np.empty((len(W), H // 2, 6 if pose else 3))
    for k in range(H):
        tk = 2 * j + 2 + k
        T_eff = simmod.effective_thrust(p, T_act[i, tk], u)
        B_eff = B_act[i, tk]
        if p.get('b_u2'):
            B_eff = B_eff / (1.0 + p['b_u2'] * u * u)
        fx, fy, n = thruster_map(T_eff, d_act[i, tk], B_eff)
        dX = np.where(u < 0, simmod.reverse_damping(p, u), 0.0)
        if getattr(simmod, 'ACCEL_SD', False):
            du, dv, dr = simmod.accel(p, u, v, r, fx, fy, n, dX, np.sin(d_act[i, tk]))
        else:
            du, dv, dr = simmod.accel(p, u, v, r, fx, fy, n, dX)
        if pose:
            cp, sp = np.cos(psi), np.sin(psi)
            x = x + DT * (u * cp - v * sp + cx)
            y = y + DT * (u * sp + v * cp + cy)
            psi = psi + DT * r
        u = u + DT * du
        v = v + DT * dv
        r = r + DT * dr
        if k % 2 == 1:
            pred[:, k // 2] = np.stack([x, y, psi, u, v, r] if pose else [u, v, r], 1)
    return pred


def rollout_pose(p, act, W_roll, st0, cur):
    """Scoring rollout (zero state, ticks 0..1199, as data.replay_one) plus the current drift: windows() from
    st0 = zeros with the actuator history shifted by two ticks so that its first tick 2j+2 = 2 reads tick 0."""
    act0 = tuple(np.concatenate([np.zeros((a.shape[0], 2)), a], 1) for a in act)
    return windows(p, W_roll, act0, st0, ROLL_H, 'pose', cur)


def residuals(x, free, n_rows, W, meas, cmd, st, H, objective='vel', w_pose='metric', wsqrt=None, reg=0.0,
              w_roll=0.0, roll=None):
    p = expand(x, free)
    if objective == 'vel':
        act = actuators(p, cmd)
        r = (windows(p, W, act, st, H) - meas) / SIG_VEL
        if wsqrt is not None:
            r = r * wsqrt[:, None, None]
        r = r.ravel()
        if reg:
            r = np.concatenate([r, [np.sqrt(reg) * (p[k] - (p[REG_REF[k]] if k in REG_REF else 0.0)) / REG_SCALE[k]
                                    for k in REG_KEYS if k in free]])
        if w_roll:
            W_roll, st0, meas_roll, cur_rows = roll
            d = rollout_pose(p, act, W_roll, st0, cur_rows)[:, ROLL_FROM:, :3] - meas_roll
            rho = np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2 + ROLL_EPS) / 1.0
            dps = np.arctan2(np.sin(d[..., 2]), np.cos(d[..., 2])) / 0.2
            z = np.stack([ROLL_CAP * np.tanh(rho / ROLL_CAP), ROLL_CAP * np.tanh(dps / ROLL_CAP)], -1)
            r = np.concatenate([r, w_roll * z.ravel()])
        return r
    cur = np.asarray(x[len(free):]).reshape(n_rows, 2)
    d = windows(p, W, actuators(p, cmd), st, H, 'pose', cur) - meas
    d[:, :, 2] = np.arctan2(np.sin(d[:, :, 2]), np.cos(d[:, :, 2]))
    w_pos, w_head = W_POSE[w_pose]
    return (d / np.array([w_pos, w_pos, w_head, *SIG_VEL])).ravel()


def sparsity(n_struct, n_rows, W, H):
    """Jacobian pattern for the pose objective: structural columns dense, current columns only on their replay's windows."""
    K, m_w = len(W), H // 2 * 6
    M = K * m_w
    cc = n_struct + 2 * np.repeat(W[:, 0], m_w)                       # current column of each residual row
    cols = np.concatenate([np.tile(np.arange(n_struct), (M, 1)), np.stack([cc, cc + 1], 1)], 1).ravel()
    rows = np.repeat(np.arange(M), n_struct + 2)
    return csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(M, n_struct + 2 * n_rows))


def fit(rows, variant, x0=None, H=40, stride=10, max_nfev=400, j_end=None,
        objective='vel', w_pose='metric', x0_perturb=0.0, dense=False, restart=0.0, reg=0.0, loss='linear',
        f_scale=1.0, group_w=False, w_roll=0.0, ftol=1e-8, xtol=1e-8, gtol=1e-8, info=None):
    """Fit `variant` on the replays `rows`. Window starts j in range(0, j_end, stride); j_end defaults
    to the whole replay. Returns (params, shooting cost = sum of squares, nfev, status, currents);
    currents is the (len(rows),2) nuisance estimate for 'pose', None for 'vel'. A dict `info` receives njev
    and optimality."""
    if not sim_ok(variant):
        raise ValueError('%s needs a sim module with S3 terms (--sim)' % variant)
    free = VARIANTS[variant]
    rows = list(rows)
    cmd, st = CMD[rows], ST[rows]
    j_max = None if j_end is None else j_end + H // 2       # current() samples: all for a full fit
    if j_end is None:
        j_end = st.shape[1] - H // 2 - 1
    W = np.array([(i, j) for i in range(len(rows)) for j in range(0, j_end, stride)])
    ch = slice(3, 6) if objective == 'vel' else slice(0, 6)
    meas = np.stack([st[W[:, 0], W[:, 1] + 1 + k, ch] for k in range(H // 2)], 1)
    if x0 is None:
        x0 = x0_of(variant, x0_perturb, restart)
    lb = lb_of(variant)
    wsqrt = np.sqrt(W_GROUP[np.asarray(rows)[W[:, 0]]]) if group_w else None
    kw = {}
    if loss != 'linear':
        kw['loss'] = loss
        kw['f_scale'] = f_scale
    if ftol != 1e-8:
        kw['ftol'] = ftol
    if xtol != 1e-8:
        kw['xtol'] = xtol
    if gtol != 1e-8:
        kw['gtol'] = gtol
    if objective == 'pose':
        x0 = np.concatenate([x0, np.concatenate([current(i, j_max) for i in rows])])
        lb = lb + [-np.inf] * (2 * len(rows))
        if not dense:
            kw['jac_sparsity'] = sparsity(len(free), len(rows), W, H)
    args = (free, len(rows), W, meas, cmd, st, H, objective, w_pose, wsqrt, reg)
    if w_roll:
        args += (w_roll, (np.array([(k, 0) for k in range(len(rows))]), np.zeros((len(rows), 1, 6)),
                          st[:, ROLL_FROM:, :3], np.array([current(i) for i in rows])))
    ub = [V11_UB.get(k, np.inf) for k in free] if variant.startswith('free_krev_v11_') else np.inf
    if variant.startswith('free_krev_v11_') and objective == 'pose':
        ub += [np.inf] * (2 * len(rows))
    if variant.startswith('free_krev_v13_'):
        ub = [V13_UB.get(k, np.inf) for k in free]
        if objective == 'pose':
            ub += [np.inf] * (2 * len(rows))
    res = least_squares(residuals, x0, args=args,
                        bounds=(lb, ub), method='trf', x_scale='jac', max_nfev=max_nfev, **kw)
    if info is not None:
        info.update(njev=int(res.njev), optimality=float(res.optimality))
    cur = res.x[len(free):].reshape(len(rows), 2).tolist() if objective == 'pose' else None
    return expand(res.x, free), 2 * res.cost, res.nfev, res.status, cur


class _Module:
    def __init__(self, params):
        self.params = params

    def make_sim(self, config=None, seed=0):
        return simmod.Sim(self.params)


def replay(params, lset):
    return data.replay(_Module(params), lset)


def score(traj, lset):
    E = metric.error(traj, lset.states)
    eg = {g: float(E[lset.rows(g)].mean()) for g in lset.scoring_groups()}
    sk = {g: metric.skill(eg[g], E_BASE[g]) for g in eg}
    return E, eg, metric.s_sim(sk)


def replay_score(params, lset=LSET):
    """Full 60 s open-loop replay with the submission Sim: (E per replay, E_g, S_sim)."""
    return score(replay(params, lset), lset)


def add_args(ap):
    ap.add_argument('--H', type=int, default=40)
    ap.add_argument('--objective', choices=['vel', 'pose'], default='vel')
    ap.add_argument('--w_pose', choices=sorted(W_POSE), default='metric')
    ap.add_argument('--x0_perturb', type=float, default=0.0)
    ap.add_argument('--dense', action='store_true')
    ap.add_argument('--restart', type=float, default=0.0)
    ap.add_argument('--reg', type=float, default=0.0)
    ap.add_argument('--loss', choices=['linear', 'soft_l1', 'huber'], default='linear')
    ap.add_argument('--f_scale', type=float, default=1.0)
    ap.add_argument('--group_w', action='store_true')
    ap.add_argument('--w_roll', type=float, default=0.0)
    ap.add_argument('--ftol', type=float, default=1e-8)
    ap.add_argument('--xtol', type=float, default=1e-8)
    ap.add_argument('--gtol', type=float, default=1e-8)
    ap.add_argument('--max_nfev', type=int, default=400)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=sorted(VARIANTS), default='tied_krev')
    add_args(ap)
    ap.add_argument('--out', default=os.path.join(ROOT, 'submission_v2', 'params.json'))
    ap.add_argument('--sim', default=None)
    a = ap.parse_args()
    if a.sim:
        use_sim(a.sim)
    elif a.variant in VARIANT_SIM:
        use_sim(VARIANT_SIM[a.variant])
    if not sim_ok(a.variant):
        sys.exit('%s needs a sim module with S3 terms (--sim)' % a.variant)

    rid = run_id(a.variant, a.H, a.objective, a.w_pose, a.x0_perturb, a.dense, a.restart, a.reg, a.loss, a.f_scale,
                 a.group_w, a.w_roll, a.ftol, a.xtol, a.gtol, a.max_nfev)
    x0 = x0_of(a.variant, a.x0_perturb, a.restart)
    info = {}
    params, cost, nfev, status, cur = fit(range(len(LSET)), a.variant, x0=x0, H=a.H, max_nfev=a.max_nfev,
                                          objective=a.objective, w_pose=a.w_pose, dense=a.dense, reg=a.reg,
                                          loss=a.loss, f_scale=a.f_scale, group_w=a.group_w, w_roll=a.w_roll,
                                          ftol=a.ftol, xtol=a.xtol, gtol=a.gtol, info=info)
    E, eg, S = replay_score(params)
    print('[%s] cost=%.1f nfev=%d status=%d S_sim=%.2f' % (rid, cost, nfev, status, S))
    print('   ' + ' '.join('%s=%.4g' % (k, params.get(k, 0.0)) for k in simmod.PARAM_KEYS))
    print('   E_g: ' + ' '.join('%s=%.3f' % (g, eg[g]) for g in GROUPS))
    print('   E: ' + ' '.join('%s=%.3f' % (LSET.names[i], E[i]) for i in range(len(LSET))))
    if cur is not None:
        print('   currents: ' + ' '.join('%s=(%+.4f,%+.4f)' % (LSET.names[i], *cur[i]) for i in range(len(LSET))))
    with open(a.out, 'w') as f:
        json.dump({'run_id': rid, 'variant': a.variant, 'H': a.H, 'objective': a.objective,
                   'w_pose': a.w_pose if a.objective == 'pose' else '-', 'x0_perturb': a.x0_perturb,
                   'dense': a.dense, 'restart': a.restart, 'reg': a.reg, 'loss': a.loss, 'f_scale': a.f_scale,
                   'group_w': a.group_w, 'w_roll': a.w_roll, 'x0': x0.tolist(), 'status': status, 'nfev': nfev,
                   'params': params, 'shooting_cost': cost, 'released_S_sim': S, 'currents': cur,
                   'ftol': a.ftol, 'xtol': a.xtol, 'gtol': a.gtol, 'max_nfev': a.max_nfev, **info},
                  f, indent=2)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
