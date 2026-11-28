"""Fit / verify / compare the grey-box physics simulator.

    python src/physfit.py fit --delay {0,1} [--steps 6000] [--device cuda]   -> work/ckpt_physsim.pt | ckpt_physsim_d1.pt
    python src/physfit.py verify --ckpt CKPT                  -> work/diag/phys_verify.json (keyed by ckpt) + REPORT.md
    python src/physfit.py compare --ckpt CKPT [CKPT ...]      -> diag sim / free with Cft, C2ft and each Phys (REPORT.md)
delay = 1: step t is driven by a_{t-1} (lag-1 correlation 0.73 > lag-0 0.63).
Episodes with non-finite L1 / L2 (leg_flag 0) are excluded from fit / verify / compare.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import data as D
import diag as DG
import physsim as P
import train as TR

log = D.log
CKPT = os.path.join(D.WORK, "ckpt_physsim.pt")
H = 8
BATCH = 2048
LR, LR_MIN = 2e-2, 1e-3
W_PSEUDO = 0.3
HUBER = 0.1
EVAL_EVERY = 2000
EVAL_STRIDE = 4
SEED = 0
W_MAX = 30.0            # rad/s: windows with a label rate above this are dropped (label glitches make the explicit
                        # integrator diverge to nan, e.g. pseudo ep 461 v0 = -47 rad/s)
ROLL = dict(substeps=8, x_stop=0.95)   # verify / compare rollouts (|w| > 25 rad/s in labels; max |x| 0.98 D)
COMPARE = {"Cft": os.path.join(D.WORK, "ckpt_statedyn_train_ft.pt"),
           "C2ft": os.path.join(D.WORK, "ckpt_statedyn_train_ft_s1.pt")}


def obs(q):
    return torch.stack([q[..., 0], torch.sin(q[..., 1]), torch.cos(q[..., 1]), torch.sin(q[..., 2]), torch.cos(q[..., 2])], -1)


def statics_ok(tab):
    return np.isfinite(tab.statics).all(1)


class Windows:
    """All (e, t) with valid[t..t+H] (StateTable.eligible, t >= 1) and |w| <= W_MAX on t..t+H in `pool`."""

    def __init__(self, d, tab, pool, delay, stride=1):
        idx, es = [], []
        for e in pool:
            ts = tab.eligible(d, e, H)[::stride]
            ts = ts[(np.abs(tab.v[d.offsets[e] + ts[:, None] + np.arange(H + 1)][..., 1:]) <= W_MAX).all((1, 2))]
            idx.append(d.offsets[e] + ts), es.append(np.full(len(ts), e))
        self.idx = np.concatenate(idx)
        self.es = np.concatenate(es)
        self.aidx = self.idx - self.es - delay                     # action index of frame idx (Data docstring)
        self.n = len(self.idx)


def rollout(m, Q, V, A, ST, w, sel):
    """H-step rollout from label (q, v) at windows `sel` -> predicted q, v (B, H, 3) and their labels."""
    i = torch.from_numpy(w.idx[sel]).to(Q.device)
    ai = torch.from_numpy(w.aidx[sel]).to(Q.device)
    st = ST[torch.from_numpy(w.es[sel]).to(Q.device)]
    q, v, qs, vs = Q[i], V[i], [], []
    for k in range(H):
        q, v = m(q, v, A[ai + k], st)
        qs.append(q), vs.append(v)
    nxt = lambda X: torch.stack([X[i + k + 1] for k in range(H)], 1)
    return torch.stack(qs, 1), torch.stack(vs, 1), nxt(Q), nxt(V)


def held_eval(m, Q, V, A, ST, w):
    """RMSE at h1/h4/h8: angle (rad, both links wrapped), rate (rad/s), x (D) over the heldout windows."""
    dq, dv = [], []
    with torch.no_grad():
        for lo in range(0, w.n, 8192):
            qs, vs, tq, tv = rollout(m, Q, V, A, ST, w, np.arange(lo, min(lo + 8192, w.n)))
            dq.append((qs - tq).cpu().numpy()), dv.append((vs - tv).cpu().numpy())
    dq, dv = np.concatenate(dq), np.concatenate(dv)
    out = {}
    for h in (1, 4, 8):
        out[f"h{h}"] = dict(angle=float(np.sqrt((DG.wrap(dq[:, h - 1, 1:]) ** 2).mean())),
                            rate=float(np.sqrt((dv[:, h - 1, 1:] ** 2).mean())), x=float(np.sqrt((dq[:, h - 1, 0] ** 2).mean())))
    return out


def fmt_eval(ev):
    return " | ".join(f"{k} {v['angle']:.3f}/{v['rate']:.2f}/{v['x']:.3f}" for k, v in ev.items())


def cmd_fit(a):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    dev = torch.device(a.device)
    d = D.Data(a.work)
    tab = TR.StateTable(d)
    ok_st = statics_ok(tab)
    pool = d.state_pool("train")
    pool = pool[ok_st[pool]]
    real, pseudo = pool[d.labelled[pool]], pool[~d.labelled[pool]]
    lab, _ = d.heldout()
    held = lab[(tab.leg_flag[lab] == 0) & ok_st[lab]]
    wr, wp, wh = Windows(d, tab, real, a.delay), Windows(d, tab, pseudo, a.delay), Windows(d, tab, held, a.delay, EVAL_STRIDE)
    log(f"delay {a.delay}; excluded non-finite statics {int((~ok_st & (tab.leg_flag == 0)).sum())}; episodes real {len(real)} "
        f"pseudo {len(pseudo)} heldout {len(held)}; windows real {wr.n} pseudo {wp.n} heldout {wh.n}")
    f = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)
    Q, V, ST = f(tab.q), f(tab.v), f(np.nan_to_num(tab.statics))
    A = f(np.nan_to_num(d.actions).astype(np.float32))
    m = P.PhysSim().to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    ev = held_eval(m, Q, V, A, ST, wh)
    log(f"step 0 params {json.dumps({k: round(v, 4) for k, v in m.describe().items()})} | heldout {fmt_eval(ev)}")
    hist = [dict(step=0, params=m.describe(), heldout=ev)]
    t0 = time.time()
    for step in range(1, a.steps + 1):
        lr = LR_MIN + 0.5 * (LR - LR_MIN) * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        num = den = 0.0
        for w, wt in ((wr, 1.0), (wp, W_PSEUDO)):
            qs, _, tgt, _ = rollout(m, Q, V, A, ST, w, rng.integers(w.n, size=BATCH // 2))
            num = num + wt * F.huber_loss(obs(qs), obs(tgt), delta=HUBER, reduction="none").mean((1, 2)).sum()
            den = den + wt * len(qs)
        loss = num / den
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0:
            log(f"step {step} loss {loss.item():.5f} lr {lr:.4f} ({(time.time() - t0) / step * 1e3:.0f} ms/step)")
        if step % EVAL_EVERY == 0 or step == a.steps:
            ev = held_eval(m, Q, V, A, ST, wh)
            log(f"step {step} params {json.dumps({k: round(v, 4) for k, v in m.describe().items()})} | heldout {fmt_eval(ev)}")
            hist.append(dict(step=step, loss=float(loss.item()), params=m.describe(), heldout=ev))
    torch.save(dict(phys=m.state_dict(), substeps=m.substeps, x_stop=m.x_stop, restitution=m.restitution, delay=a.delay,
                    params=m.describe(), step=a.steps, history=hist,
                    config=dict(H=H, batch=BATCH, lr=LR, lr_min=LR_MIN, w_pseudo=W_PSEUDO, huber=HUBER, seed=SEED,
                                init=P.INIT, fixed=P.FIXED, n_real=int(len(real)), n_pseudo=int(len(pseudo)),
                                n_heldout=int(len(held)))),
               a.out)
    log(f"saved {a.out}")


# -- verify ---------------------------------------------------------------------------------------------------


def cmd_verify(a):
    m, st = P.load(a.ckpt, "cpu")
    m = m.double()
    m.substeps, m.x_stop = ROLL["substeps"], ROLL["x_stop"]
    d = D.Data(a.work)
    tab = TR.StateTable(d)
    ok_st = statics_ok(tab) & (tab.leg_flag == 0)
    statics = torch.from_numpy(tab.statics[ok_st].astype(np.float64))
    med = statics.median(0).values[None]
    p = m.params()
    res = dict(ckpt=a.ckpt, delay=st["delay"], params=m.describe(), rollout=dict(ROLL), fit_substeps=st["substeps"], fit_x_stop=st["x_stop"], median_statics=med[0].tolist(),
               excluded_nonfinite_statics=int((~statics_ok(tab) & (tab.leg_flag == 0)).sum()))
    # (a) upright linearization (+-0.02 central differences)
    zero = torch.zeros(1, 3, dtype=torch.float64)
    ev_up = P.eigs(m.linearize(zero, med)[0])
    J_all = m.linearize(torch.zeros(len(statics), 3, dtype=torch.float64), statics).numpy()
    re_all = np.array([np.linalg.eigvals(J).real.max() for J in J_all])
    rho = float(np.abs(np.linalg.eigvals(discrete_jacobian(m, zero, med))).max())
    res["a"] = dict(eig_upright=[complex_str(z) for z in ev_up], max_real=float(ev_up.real.max()),
                    episodes_unstable=int((re_all > 0).sum()), episodes=int(len(re_all)), step_map_spectral_radius=rho,
                    pass_=bool(ev_up.real.max() > 0 and (re_all > 0).all()))
    # (b) a = 0 energy: 200 heldout label states, 128 steps of the model's integrator on instantaneous rates
    lab, unl = d.heldout()
    held = np.concatenate([lab, unl])
    held = held[ok_st[held]]
    idx = np.concatenate([np.flatnonzero(tab.valid[d.offsets[e]:d.offsets[e + 1]]) + d.offsets[e] for e in held])
    ep_of = np.concatenate([np.full(int(tab.valid[d.offsets[e]:d.offsets[e + 1]].sum()), e) for e in held])
    pick = np.random.default_rng(0).choice(len(idx), 200, replace=False)
    q = torch.from_numpy(tab.q[idx[pick]].astype(np.float64))
    v = torch.from_numpy(tab.v[idx[pick]].astype(np.float64))
    sb = torch.from_numpy(tab.statics[ep_of[pick]].astype(np.float64))
    a0 = torch.zeros(len(q), dtype=torch.float64)
    with torch.no_grad():
        w = v + 0.5 * P.DT * m.accel(q, v, a0, sb, p)
        Es = [m.energy(q, w, sb, p)]
        for _ in range(128):
            q, w = m.integrate(q, w, a0, sb, m.substeps, P.DT / m.substeps, p)
            Es.append(m.energy(q, w, sb, p))
        _, h = m.terms(torch.zeros(len(sb), 3, dtype=torch.float64), sb, p)
        scale = (2 * p["g"] * (h["h2"] + h["h3"])).numpy()            # V(upright) - V(hanging)
    Es = torch.stack(Es, 1).numpy()
    inc = (np.diff(Es, axis=1) / scale[:, None]).max(1)
    res["b"] = dict(n=200, steps=128, max_step_increase_rel=float(inc.max()), frac_increase_gt_1e3=float((inc > 1e-3).mean()),
                    end_minus_start_rel_p50=float(np.median((Es[:, -1] - Es[:, 0]) / scale)),
                    frac_end_above_start=float((Es[:, -1] > Es[:, 0] + 1e-9).mean()),
                    damping=dict(d0=float(p["d0"]), d1=float(p["d1"]), d2=float(p["d2"])),
                    pass_=bool(inc.max() <= 1e-3))
    # (c) input sign at upright rest: model and data
    with torch.no_grad():
        acc = m.accel(zero, zero, torch.ones(1, dtype=torch.float64), med, p)[0].tolist()
        _, v1 = m(zero, zero, torch.ones(1, dtype=torch.float64), med)
    dsign = data_sign(d, tab, st["delay"])
    res["c"] = dict(model_accel_a1=dict(x=acc[0], th1=acc[1], th2=acc[2]), model_step_v=v1[0].tolist(), data=dsign,
                    pass_=bool(acc[0] > 0 and acc[1] < 0 and dsign["upright_corr_x"] > 0 and dsign["upright_corr_w1"] < 0))
    # (d) hanging periods
    hang = torch.tensor([[0.0, math.pi, math.pi]], dtype=torch.float64)
    ev_h = P.eigs(m.linearize(hang, med)[0])
    om = np.sort(np.abs(ev_h.imag[ev_h.imag > 1e-6]))
    g = float(p["g"])
    l1, l2 = float(med[0, 0]), float(med[0, 1])
    s_impl = 9.81 / g                                                  # m per D if the true g is 9.81 (s fixed to 1)
    res["d"] = dict(eig_hanging=[complex_str(z) for z in ev_h], periods_model_s=(2 * np.pi / om).tolist(),
                    periods_cart_fixed_fit_s=cart_fixed_periods(l1, l2, g),
                    periods_cart_fixed_physical_s={f"{x:.2f}": cart_fixed_periods(x, x, 9.81) for x in (0.20, 0.25, 0.30)},
                    l1_D=l1, l2_D=l2, g_eff_D_per_s2=g, implied_m_per_D=s_impl, implied_l1_m=s_impl * l1,
                    implied_l2_m=s_impl * l2, max_real_hanging=float(ev_h.real.max()))
    pm, pp = res["d"]["periods_model_s"], res["d"]["periods_cart_fixed_physical_s"]["0.25"]
    res["d"]["pass_"] = bool(len(pm) == 2 and 0.3 < max(pm) / max(pp) < 3)
    path = os.path.join(DG.OUT, "phys_verify.json")
    allres = json.load(open(path)) if os.path.exists(path) else {}
    allres[os.path.basename(a.ckpt)] = res
    json.dump(allres, open(path, "w"), indent=1)
    rows = [["(a) 직립 선형화", f"고유값 {', '.join(res['a']['eig_upright'])}; max Re {res['a']['max_real']:.2f}; 불안정 에피소드 "
             f"{res['a']['episodes_unstable']}/{res['a']['episodes']}; 1스텝 사상 스펙트럼 반경 {rho:.3f}", ok(res["a"])],
            ["(b) a=0 에너지", f"200 시작·128스텝: 스텝당 최대 증가 {res['b']['max_step_increase_rel']:.2e}(×ΔV), 끝−시작 중앙 "
             f"{res['b']['end_minus_start_rel_p50']:.3f}, 끝>시작 비율 {res['b']['frac_end_above_start']:.2f}; d0/d1/d2 "
             f"{res['b']['damping']['d0']:.3g}/{res['b']['damping']['d1']:.3g}/{res['b']['damping']['d2']:.3g}", ok(res["b"])],
            ["(c) 입력 부호", f"a=+1 정지 직립: ẍ {acc[0]:.2f} D/s², θ̈1 {acc[1]:.2f}, θ̈2 {acc[2]:.2f} rad/s²; 데이터 직립 corr(a, Δẋ) "
             f"{dsign['upright_corr_x']:.2f}, corr(a, Δθ̇1) {dsign['upright_corr_w1']:.2f} (n {dsign['n_upright']})", ok(res["c"])],
            ["(d) hanging 주기", f"모델(카트 자유) {fmt_list(pm)} s; 카트 고정·피팅 {fmt_list(res['d']['periods_cart_fixed_fit_s'])} s; "
             f"카트 고정·물리(l=0.25 m, g 9.81) {fmt_list(pp)} s; g_eff {g:.2f} D/s² → g=9.81이면 {s_impl:.3f} m/D, "
             f"l1/l2 {s_impl * l1:.3f}/{s_impl * l2:.3f} m", ok(res["d"])]]
    body = (f"`{os.path.basename(a.ckpt)}` (delay {st['delay']}; 피팅 substep {st['substeps']}·x_stop {st['x_stop']}, 검증 롤아웃 substep {ROLL['substeps']}·x_stop {ROLL['x_stop']}) 파라미터(ρ = s = 1 고정): " +
            ", ".join(f"{k} {v:.4g}" for k, v in res["params"].items()) +
            f". 중앙 정적치 L1/L2/cart_w = {', '.join(f'{x:.3f}' for x in res['median_statics'])} D. "
            f"정적치 non-finite {res['excluded_nonfinite_statics']}편 제외.\n\n")
    body += DG.md_table(["검증", "수치", "판정"], rows)
    body += ("\n판정 기준(가정): (a) 중앙 정적치 max Re > 0 ∧ 모든 에피소드 정적치에서 불안정; (b) 스텝당 증가 ≤ 1e-3·ΔV(적분 오차 허용); "
             "(c) 모델 ẍ > 0 ∧ θ̈1 < 0 ∧ 데이터 직립 상관 부호 동일; (d) 모델 최장 주기 / 물리 기준 최장 주기 ∈ (0.3, 3). "
             "파일: `work/diag/phys_verify.json`.\n")
    DG.append_report(f"phys_verify {os.path.basename(a.ckpt)} — P1 물리 시뮬레이터 구조 검증", body)
    log(json.dumps({k: res[k]["pass_"] for k in "abcd"}))


def ok(r):
    return "통과" if r["pass_"] else "실패"


def fmt_list(x):
    return "/".join(f"{v:.3f}" for v in x)


def complex_str(z):
    return f"{z.real:.2f}{z.imag:+.2f}j" if abs(z.imag) > 1e-9 else f"{z.real:.2f}"


def discrete_jacobian(m, q0, statics, eps=0.02):
    """Jacobian of the forward() step map (q, v) -> (q', v') at (q0, 0), a = 0."""
    z0 = torch.cat([q0, torch.zeros_like(q0)], 1)
    a = torch.zeros(1, dtype=q0.dtype)
    f = lambda z: torch.cat(m(z[:, :3], z[:, 3:], a, statics), 1)
    cols = []
    with torch.no_grad():
        for k in range(6):
            dz = torch.zeros_like(z0)
            dz[:, k] = eps
            cols.append(((f(z0 + dz) - f(z0 - dz)) / (2 * eps))[0])
    return torch.stack(cols, 1).numpy()


def cart_fixed_periods(l1, l2, g, rho=1.0):
    """Linear normal-mode periods (s) at hanging with the cart held: M_th = [[h4, h5], [h5, h6]], K = g diag(h2, h3)."""
    m1, m2 = rho * l1, rho * l2
    Mt = np.array([[(m1 / 3 + m2) * l1 ** 2, m2 * l1 * l2 / 2], [m2 * l1 * l2 / 2, m2 * l2 ** 2 / 3]])
    K = g * np.diag([(m1 / 2 + m2) * l1, m2 * l2 / 2])
    om2 = np.sort(np.linalg.eigvals(np.linalg.solve(Mt, K)).real)
    return (2 * np.pi / np.sqrt(om2)).tolist()


def data_sign(d, tab, delay):
    """corr(a_{t-delay}, v_{t+1} - v_t) for x and w1 over labelled valid frames with both |th| < 0.3."""
    xs, ws, aa = [], [], []
    for e in np.flatnonzero(d.labelled & (tab.leg_flag == 0) & statics_ok(tab)):
        lo, T = d.offsets[e], d.lengths[e]
        t = np.arange(1, T - 1)
        i = lo + t
        m = tab.valid[i] & tab.valid[i + 1] & (np.abs(DG.wrap(tab.q[i, 1:])) < 0.3).all(1)
        dv = tab.v[i + 1] - tab.v[i]
        xs.append(dv[m, 0]), ws.append(dv[m, 1]), aa.append(d.ep_actions(e)[t - delay][m])
    xs, ws, aa = map(np.concatenate, (xs, ws, aa))
    return dict(upright_corr_x=float(np.corrcoef(aa, xs)[0, 1]), upright_corr_w1=float(np.corrcoef(aa, ws)[0, 1]), n_upright=int(len(aa)))


# -- compare ----------------------------------------------------------------------------------------------------


_load_dyn = TR.load_dyn


def load_any(path, dev):
    st = torch.load(path, map_location="cpu", weights_only=False)
    if "phys" not in st:
        return _load_dyn(path, dev)
    m, st = P.load(path, dev)
    m.substeps, m.x_stop = ROLL["substeps"], ROLL["x_stop"]
    return (P.Delayed(m) if st["delay"] else m), st


def cmd_compare(a):
    """diag sim / free (unchanged code) with Cft, C2ft and the Phys checkpoints; diag's loader is swapped in-process."""
    d = D.Data(a.work)
    bad = set(np.flatnonzero(~np.isfinite(TR.StateTable(d).statics).all(1)).tolist())
    rows = DG.load_windows()
    keep = [r for r in rows if r["e"] not in bad]
    log(f"diag windows {len(rows)}, in non-finite-statics episodes {len(rows) - len(keep)} (dropped)")
    DG.load_windows = lambda: keep
    DG.TR.load_dyn = load_any
    DG.DYN.clear()
    DG.DYN.update(COMPARE)
    DG.DYN.update({"Phys_d" + str(torch.load(c, weights_only=False)["delay"]): c for c in a.ckpt})
    ns = argparse.Namespace(work=a.work, device=a.device, provider="cuda", dyn=[f"{k}={v}" for k, v in DG.DYN.items()])
    DG.cmd_sim(ns)
    DG.cmd_free(ns)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "verify", "compare"])
    ap.add_argument("--work", default=D.WORK)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--delay", type=int, choices=(0, 1), default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt", nargs="*", default=[CKPT])
    ap.add_argument("--roll-substeps", type=int, default=ROLL["substeps"])
    ap.add_argument("--roll-x-stop", type=float, default=ROLL["x_stop"])
    a = ap.parse_args(argv)
    ROLL.update(substeps=a.roll_substeps, x_stop=a.roll_x_stop)
    a.out = a.out or (CKPT if a.delay == 0 else CKPT.replace(".pt", "_d1.pt"))
    if a.cmd == "verify":
        a.ckpt = a.ckpt[0]
    os.makedirs(DG.OUT, exist_ok=True)
    {"fit": cmd_fit, "verify": cmd_verify, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
