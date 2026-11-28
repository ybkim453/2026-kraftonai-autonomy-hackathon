"""Predict-core weight interpolation / extrapolation (WiSE-FT, task arithmetic), no training.

    python src/interp.py grid
    python src/interp.py export-ckpt --ft work/ckpt_dynamics_ft_S.pt --alpha 0.5 --out work/ckpt_dynamics_interp.pt
    python src/interp.py combo
theta(alpha) = theta_S5 + alpha * (theta_ft - theta_S5) on the dynamics core only; the encoder is S5's (frozen in every ft).
Combo: theta(a, b) = theta_S5 + a * (theta_ft2-10k - theta_S5) + b * (theta_ft-12k - theta_S5).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

import data as D
import diag as DG
import graphs as GR
import model as M

BASE = os.path.join(D.WORK, "ckpt_dynamics_all_S.pt")
STEM = os.path.join(D.WORK, "stem_selected.pt")
REF = "ckpt_dynamics_ft2_S_step10000.pt"                       # v4 predict_step
FTS = {"v4": REF, "v5": "ckpt_dynamics_ft_S.pt", "ft3": "ckpt_dynamics_ft3_S.pt", "ft3_8k": "ckpt_dynamics_ft3_S_step8000.pt"}
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
N_BOOT = 10000


def interp(ft, alpha):
    base = torch.load(BASE, map_location="cpu")
    st = torch.load(ft, map_location="cpu")
    core = {k: torch.lerp(v, st["dynamics"][k], alpha) for k, v in base["dynamics"].items()}   # exact at alpha 0 and 1
    return base, core


def ft3_done():
    with open(os.path.join(D.WORK, "logs", "ft3_dynamics.log")) as f:
        return f.read().split()[-2:] == ["EXIT", "0"]


def upright_items(ev, pred, h):
    """FTEval.upright per episode: (upright, labeller valid) at step h."""
    up, valid = [], []
    for (e, _), p in zip(ev.sets["free"], pred):
        th, _ = DG.label_pred(p, np.asarray(ev.d.backgrounds[e]), int(ev.d.states_ep["rail_row"][e]))
        with np.errstate(invalid="ignore"):
            up.append(bool((np.abs(DG.wrap(th[h - 1])) < DG.UP).all()))
        valid.append(bool(np.isfinite(th[h - 1]).all()))
    return np.array(up), np.array(valid)


def evaluate(ev, core, layout, dev):
    """FTEval.run, keeping per-item scores; latent and free sets also split into train pool / heldout."""
    pstep, upd = GR.PredictStep(core, layout).to(dev).eval(), GR.Update(layout)
    r = {"held20": ev.score("held20", ev.rollout(pstep, upd, ev.ctx["held20"], ev.fut["held20"]))}
    s = ev.score("latent", ev.rollout(pstep, upd, ev.ctx["latent"], ev.fut["latent"]))
    g = np.array([t[0] for t in ev.tags])
    h = np.array([t[1] for t in ev.tags])
    r.update(fall=float(s[g == "fall"].mean()), hold=float(s[g == "hold"].mean()),
             fall_heldout=float(s[(g == "fall") & h].mean()), fall_heldout_items=s[(g == "fall") & h].tolist(),
             fall_train=float(s[(g == "fall") & ~h].mean()), hold_train=float(s[(g == "hold") & ~h].mean()),
             hold_heldout=float(s[(g == "hold") & h].mean()), hold_heldout_items=s[(g == "hold") & h].tolist())
    lab, unl = ev.d.heldout()
    fh = np.isin([e for e, _ in ev.sets["free"]], np.concatenate([lab, unl]))
    for key, fut, hh in (("a0_h40", "a0", 40), ("rand_h64", "rand", 64)):
        up, valid = upright_items(ev, ev.rollout(pstep, upd, ev.ctx["free"], ev.fut[fut]), hh)
        r[f"{key}_upright"], r[f"{key}_valid"] = float(up.mean()), float(valid.mean())
        r[f"{key}_upright_train"], r[f"{key}_upright_heldout"] = float(up[~fh].mean()), float(up[fh].mean())
    r["n"] = dict(fall_train=int(((g == "fall") & ~h).sum()), fall_heldout=int(((g == "fall") & h).sum()),
                  hold_train=int(((g == "hold") & ~h).sum()), hold_heldout=int(((g == "hold") & h).sum()),
                  free_train=int((~fh).sum()), free_heldout=int(fh.sum()))
    r["held20"] = float(r["held20"].mean())
    return r


def paired_ci(diff, eps, rng):
    """Episode-unit bootstrap: per-episode mean of the window differences, resample episodes."""
    u = np.unique(eps)
    m = np.array([diff[eps == e].mean() for e in u])
    boot = m[rng.integers(len(m), size=(N_BOOT, len(m)))].mean(1)
    return float(m.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), len(u)


def cmd_grid(a):
    d = D.Data(a.work)
    dev = torch.device(a.device)
    stem = M.load_stem(STEM).to(dev).eval()
    layout, enc, core, _ = GR.new_modules("S")
    base = torch.load(BASE, map_location="cpu")
    enc.load_state_dict(base["encoder"])
    enc = enc.to(dev).eval()
    ev = DG.FTEval(d, stem, enc, layout, dev)
    rows = [r for r in DG.load_windows() if r["t"] >= 31 and (r["group"] == "hold" or r["labelled"])]
    eps = np.array([r["e"] for r in rows if r["group"] == "fall" and r["heldout"]])
    fts = {k: v for k, v in FTS.items() if not k.startswith("ft3") or ft3_done()}
    res = []
    for name, f in fts.items():
        for al in ALPHAS:
            _, sd = interp(os.path.join(D.WORK, f), al)
            core.load_state_dict(sd)
            r = dict(ft=name, ckpt=f, alpha=al, **evaluate(ev, core, layout, dev))
            D.log(f"interp {name} alpha {al}: {DG.fmt_ft(dict(r, n_fall=98, n_hold=88))}")
            res.append(r)
    v4 = next(r for r in res if r["ft"] == "v4" and r["alpha"] == 1.0)
    eps_h = np.array([r["e"] for r in rows if r["group"] == "hold" and r["heldout"]])
    for r in res:
        r["d_fall_heldout_vs_v4"] = paired_ci(np.array(r["fall_heldout_items"]) - np.array(v4["fall_heldout_items"]), eps,
                                              np.random.default_rng(0))
        r["d_hold_heldout_vs_v4"] = paired_ci(np.array(r["hold_heldout_items"]) - np.array(v4["hold_heldout_items"]), eps_h,
                                              np.random.default_rng(0))
    json.dump(dict(base=os.path.basename(BASE), ref=REF, heldout_fall_episodes=eps.tolist(), n_boot=N_BOOT, grid=res),
              open(os.path.join(DG.OUT, "interp_grid.json"), "w"), indent=1)
    tab = []
    ci = lambda c: f"{c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}]"
    for r in res:
        tab.append([r["ft"], r["alpha"], DG.f2(r["held20"]), DG.f2(r["fall_train"]), DG.f2(r["fall_heldout"]),
                    DG.f2(r["hold_train"]), DG.f2(r["hold_heldout"]),
                    f"{r['a0_h40_upright_train'] * 100:.0f} / {r['a0_h40_upright_heldout'] * 100:.0f} % ({r['a0_h40_valid'] * 100:.0f} %)",
                    f"{r['rand_h64_upright_train'] * 100:.0f} / {r['rand_h64_upright_heldout'] * 100:.0f} % ({r['rand_h64_valid'] * 100:.0f} %)",
                    ci(r["d_fall_heldout_vs_v4"]), ci(r["d_hold_heldout_vs_v4"])])
    n = res[0]["n"]
    body = ("θ(α) = θ_S5 + α·(θ_ft − θ_S5), predict core만(encoder = S5). θ_S5 = `ckpt_dynamics_all_S.pt`; "
            "v4 = `ckpt_dynamics_ft2_S_step10000.pt`, v5 = `ckpt_dynamics_ft_S.pt`, ft3 = `ckpt_dynamics_ft3_S.pt`(12k), ft3_8k = `ckpt_dynamics_ft3_S_step8000.pt`(둘 다 학습 로그 EXIT 0일 때만). "
            "평가 = `diag.FTEval`(torch fp32): 보류 20편 t=31 S_pred, latent 고정 집합 경로 ①(낙하·유지 창), "
            "free 50편 a=0 h40·U(−1,1) h64 라벨러 직립 비율(학습 풀 / 보류, 괄호 = 전체 라벨러 유효율). "
            f"학습 풀 = 미세조정 풀 `--episodes train`(낙하 {n['fall_train']}·유지 {n['hold_train']}창, free {n['free_train']}편), "
            f"보류 = 보류 60편(낙하 {n['fall_heldout']}·유지 {n['hold_heldout']}창, free {n['free_heldout']}편). "
            "보류도 미세조정에만 미사용이고 S5(`episodes=all`) 학습에는 포함(독립 검증 아님). "
            f"Δ = 같은 창의 (후보 − v4 α=1) 차이를 에피소드 평균 후 에피소드 단위 bootstrap {N_BOOT}회 95 % 백분위 CI(행마다 seed 0) "
            f"(보류 낙하 {len(np.unique(eps))}편, 보류 유지 {len(np.unique(eps_h))}편).\n\n")
    body += DG.md_table(["ft", "α", "보류 20", f"낙하 학습 {n['fall_train']}", f"낙하 보류 {n['fall_heldout']}",
                         f"유지 학습 {n['hold_train']}", f"유지 보류 {n['hold_heldout']}", "a=0 h40 직립 학습/보류 (유효)",
                         "U h64 직립 학습/보류 (유효)", "Δ낙하 보류 vs v4 [95 % CI]", "Δ유지 보류 vs v4 [95 % CI]"], tab)
    DG.append_report("interp — predict core 가중치 보간/외삽 격자", body + "\n파일: `work/diag/interp_grid.json`.\n")


COMBO_A = (0.5, 0.6, 0.75, 0.9)
COMBO_B = (0.0, 0.1, 0.2, 0.3, 0.4)
COMBO_REFS = ((0.0, 0.0), (1.0, 0.0), (0.75, 0.0))                 # v2 (S5), v4, v7: unl40 path check first
COMBO_OUT = os.path.join(D.WORK, "ckpt_dynamics_combo_S.pt")


def combo(base, f1, f2, a, b):
    """lerp(S5, ft2-10k, a) + b * (ft-12k - S5); b = 0 is the earlier interp value bit for bit."""
    out = {}
    for k, v in base["dynamics"].items():
        c = torch.lerp(v, f1["dynamics"][k], a)
        out[k] = c + b * (f2["dynamics"][k] - v) if b else c
    return out


def add_unl40(ev, enc, layout, dev):
    """Unlabelled heldout 40 at t=31 with pseudo actions (context and future), as scratchpad unl40/unl.py did through ORT."""
    d = ev.d
    _, unl = d.heldout()
    cs = []
    with torch.no_grad():
        for e in unl:
            g = ev.grids(int(e), list(range(32)))
            acts = torch.from_numpy(d.ep_actions(e, pseudo=True).astype(np.float32)).to(dev)
            cs.append(layout.pack(g[None, 31], g[None, 24:32], acts[None, 24:31], enc(g[None, :32], acts[None, :31])))
    ev.sets["unl40"] = [(int(e), 31) for e in unl]
    ev.ctx["unl40"] = torch.cat(cs)
    ev.fut["unl40"] = np.stack([d.ep_actions(e, pseudo=True)[31:31 + DG.L] for e in unl])


def gate(r, v7):
    return (r["held20"] >= v7["held20"] and r["unl40"] >= v7["unl40"] and r["fall_heldout"] >= v7["fall_heldout"]
            and r["hold_heldout"] >= v7["hold_heldout"] - 0.5 and r["a0_h40_upright_heldout"] <= 0.2)


def cmd_combo(a):
    d = D.Data(a.work)
    dev = torch.device(a.device)
    stem = M.load_stem(STEM).to(dev).eval()
    layout, enc, core, _ = GR.new_modules("S")
    base = torch.load(BASE, map_location="cpu")
    f1 = torch.load(os.path.join(D.WORK, FTS["v4"]), map_location="cpu")
    f2 = torch.load(os.path.join(D.WORK, FTS["v5"]), map_location="cpu")
    enc.load_state_dict(base["encoder"])
    enc = enc.to(dev).eval()
    ev = DG.FTEval(d, stem, enc, layout, dev)
    add_unl40(ev, enc, layout, dev)
    pstep, upd = GR.PredictStep(core, layout).to(dev).eval(), GR.Update(layout)
    grid = list(COMBO_REFS) + [(x, y) for x in COMBO_A for y in COMBO_B if (x, y) != (0.75, 0.0)]
    res = []
    for x, y in grid:
        core.load_state_dict(combo(base, f1, f2, x, y))
        r = dict(a=x, b=y, ref=(x, y) in COMBO_REFS, **evaluate(ev, core, layout, dev))
        r["unl40"] = float(ev.score("unl40", ev.rollout(pstep, upd, ev.ctx["unl40"], ev.fut["unl40"])).mean())
        D.log(f"combo a {x} b {y}: held20 {r['held20']:.2f} unl40 {r['unl40']:.2f} fall_heldout {r['fall_heldout']:.2f} "
              f"hold_heldout {r['hold_heldout']:.2f} a0_h40 heldout {r['a0_h40_upright_heldout'] * 100:.0f} % (all {r['a0_h40_upright'] * 100:.0f} %)")
        res.append(r)
    v7 = next(r for r in res if r["a"] == 0.75 and r["b"] == 0.0)
    rows = [r for r in DG.load_windows() if r["t"] >= 31 and (r["group"] == "hold" or r["labelled"])]
    eps = np.array([r["e"] for r in rows if r["group"] == "fall" and r["heldout"]])
    eps_h = np.array([r["e"] for r in rows if r["group"] == "hold" and r["heldout"]])
    for r in res:
        r["sum4"] = r["held20"] + r["unl40"] + r["fall_heldout"] + r["hold_heldout"]
        r["gate"] = bool(gate(r, v7)) and not r["ref"]
        r["d_fall_heldout_vs_v7"] = paired_ci(np.array(r["fall_heldout_items"]) - np.array(v7["fall_heldout_items"]), eps,
                                              np.random.default_rng(0))
        r["d_hold_heldout_vs_v7"] = paired_ci(np.array(r["hold_heldout_items"]) - np.array(v7["hold_heldout_items"]), eps_h,
                                              np.random.default_rng(0))
    passed = [r for r in res if r["gate"]]
    best = max(passed, key=lambda r: r["sum4"]) if passed else None
    if best is not None:
        torch.save(dict(encoder=base["encoder"], dynamics=combo(base, f1, f2, best["a"], best["b"]), variant=base["variant"],
                        step=0, args=dict(base=os.path.basename(BASE), ft1=FTS["v4"], ft2=FTS["v5"], a=best["a"], b=best["b"])),
                   COMBO_OUT)
        D.log(f"saved {COMBO_OUT} (a {best['a']}, b {best['b']})")
    json.dump(dict(base=os.path.basename(BASE), ft1=FTS["v4"], ft2=FTS["v5"], unl40_ref_ort=dict(v2=77.84, v4=75.89, v7=76.26),
                   best=None if best is None else dict(a=best["a"], b=best["b"]), n_boot=N_BOOT, grid=res),
              open(os.path.join(DG.OUT, "combo_grid.json"), "w"), indent=1)
    ci = lambda c: f"{c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}]"
    tab = [[r["a"], r["b"], DG.f2(r["held20"]), DG.f2(r["unl40"]), DG.f2(r["fall_heldout"]), DG.f2(r["hold_heldout"]),
            f"{r['a0_h40_upright_heldout'] * 100:.0f} % ({r['a0_h40_upright'] * 100:.0f} %)", DG.f2(r["sum4"]),
            ci(r["d_fall_heldout_vs_v7"]), ci(r["d_hold_heldout_vs_v7"]),
            "참조" if r["ref"] else ("통과" if r["gate"] else "-")] for r in res]
    body = ("θ(a, b) = θ_S5 + a·(θ_ft2-10k − θ_S5) + b·(θ_ft-12k − θ_S5), predict core만(encoder = S5). 평가 = `diag.FTEval`(torch fp32) + "
            "무라벨 보류 40편 t=31 S_pred(가짜 행동 문맥·미래, scratchpad unl40/unl.py의 ORT 정의를 torch로; ORT 기준 v2 77.84 / v4 75.89 / v7 76.26). "
            "참조 행: (0, 0) = v2(S5), (1, 0) = v4, (0.75, 0) = v7. 게이트(v7 대비, 보류만): 보류 20 ≥, 무라벨 40 ≥, 보류 낙하 14 ≥, "
            "보류 유지 12 ≥ v7 − 0.5, a=0 h40 직립(보류 24편) ≤ 20 %. 합 = 보류 20 + 무라벨 40 + 보류 낙하 + 보류 유지. "
            f"Δ = (후보 − v7) 에피소드 bootstrap {N_BOOT}회 95 % CI. 보류 60편(보류 20·무라벨 40 포함)은 미세조정에 미사용, S5(`episodes=all`) 학습에는 포함(독립 검증 아님).\n\n")
    body += DG.md_table(["a", "b", "보류 20", "무라벨 40", "낙하 보류 14", "유지 보류 12", "a=0 h40 직립 보류 (전체)", "합",
                         "Δ낙하 보류 vs v7", "Δ유지 보류 vs v7", "게이트"], tab)
    pick = "없음" if best is None else f"a={best['a']}, b={best['b']} → `work/ckpt_dynamics_combo_S.pt`"
    body += f"\n선택: {pick}. 파일: `work/diag/combo_grid.json`.\n"
    DG.append_report("combo — v4·v5 task vector 결합 격자", body)


def cmd_export(a):
    base, core = interp(a.ft, a.alpha)
    torch.save(dict(encoder=base["encoder"], dynamics=core, variant=base["variant"], step=0,
                    args=dict(base=BASE, ft=a.ft, alpha=a.alpha)), a.out)
    D.log(f"saved {a.out} (alpha {a.alpha}, ft {a.ft})")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["grid", "export-ckpt", "combo"])
    ap.add_argument("--work", default=D.WORK)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ft")
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    {"grid": cmd_grid, "export-ckpt": cmd_export, "combo": cmd_combo}[a.cmd](a)


if __name__ == "__main__":
    main()
