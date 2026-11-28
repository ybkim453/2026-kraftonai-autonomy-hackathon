"""Diagnostics: read-only checks, no submission change.

    python src/diag.py falls            V3'   fall windows from the labelled states
    python src/diag.py latent [--provider cuda]   V3'-a  submission_v2 (S5 3-1 graphs) on the fall / upright-hold windows
    python src/diag.py sim              V3'-b  C / C2 under the recorded actions on the same windows
    python src/diag.py head             V4    head precision near upright, BC / CL action change, residual-block rollouts in C2
    python src/diag.py free             V1/V2 a = 0 / a ~ U(-1, 1) upright retention (C, C2, latent model)
Outputs: work/diag/*.json, *.csv and REPORT.md (each subcommand appends its section).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
import torch

import data as D
import scoring as SC
import states as S
import train as TR
from wam import contract as CT
from wam import runner as RN

log = D.log
OUT = os.path.join(D.WORK, "diag")
REPORT = os.path.join(OUT, "REPORT.md")
SUB = os.path.join(D.ROOT, "submission_v2")
CKPT = os.path.join(D.WORK, "ckpt_dynamics_all_S.pt")
DYN = {"C": os.path.join(D.WORK, "ckpt_statedyn_train_sg.pt"), "C2": os.path.join(D.WORK, "ckpt_statedyn_train_sg_s1.pt")}
POL = {"BC": os.path.join(D.WORK, "ckpt_ctrl_bc_train.pt"), "CL": os.path.join(D.WORK, "ckpt_ctrl_cl_train.pt")}
L = 32                  # prediction horizon (3-1)
UP = S.UPRIGHT          # 0.45 rad
W_SLOW = 1.0            # rad/s
RUN = 8                 # sustained departure
KICK, CALM = 0.7, 0.3
HS = (1, 4, 8, 16, 32)


def wrap(a):
    return S.wrap(np.asarray(a, np.float64))


def out_mask(th):
    """th (n, 2) -> either |wrap th| > 0.45 (nan -> False)."""
    with np.errstate(invalid="ignore"):
        return (np.abs(wrap(th)) > UP).any(1)


def onset(th, run=RUN):
    """First k (1-based) of a departure lasting min(run, steps left) inside th (n, 2) = steps 1..n; 0 if none."""
    o = out_mask(th)
    n = len(o)
    for k in range(n):
        if o[k:k + min(run, n - k)].all():
            return k + 1
    return 0


def append_report(title, body):
    with open(REPORT, "a") as f:
        f.write(f"\n## {title} ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})\n\n{body}\n")


def md_table(head, rows):
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    return s + "".join("| " + " | ".join(str(x) for x in r) + " |\n" for r in rows)


def f2(x, n=2):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"


def save_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def load_windows():
    return json.load(open(os.path.join(OUT, "falls.json")))


# -- falls (V3') ---------------------------------------------------------------------------------------------


def upright_slow(th, w):
    with np.errstate(invalid="ignore"):
        return (np.abs(wrap(th)) < UP).all(1) & (np.abs(w) < W_SLOW).all(1)


def cmd_falls(a):
    d = D.Data(a.work)
    rng = np.random.default_rng(0)
    lab, unl = d.heldout()
    held = set(np.concatenate([lab, unl]).tolist())
    lf = np.asarray(d.states_ep["leg_flag"]).astype(int)
    falls, holds = [], []
    for e in range(d.n_episodes):
        if lf[e]:
            continue
        st = d.ep_states(e)
        T = d.lengths[e]
        th = np.stack([st["th1"], st["th2"]], 1)
        ok_slow = upright_slow(th, st["v"][:, 1:]) & st["valid"]
        o = out_mask(th)
        sus = np.array([o[k:k + RUN].all() and len(o[k:k + RUN]) == RUN and (k == 0 or not o[k - 1]) for k in range(T)])
        onsets = np.flatnonzero(sus)
        acts = d.ep_actions(e)
        true = bool(d.labelled[e])
        base = dict(id=int(d.ids[e]), e=int(e), labelled=true, heldout=int(e) in held, kind=str(st["kind"]))
        events = []
        for i, oo in enumerate(onsets):
            prev = onsets[i - 1] if i else -1
            cand = np.arange(max(1, oo - L, prev + 1), oo)
            cand = cand[(cand <= T - L - 1) & ok_slow[cand]]
            if len(cand) == 0:
                continue
            if 31 in cand:
                t, layer = 31, "t31"
            elif (cand >= 31).any():
                t, layer = int(rng.choice(cand[cand >= 31])), "t>=31"
            else:
                t, layer = int(rng.choice(cand)), "t<31"
            seg = acts[t:oo]                                   # a_t .. a_{o-1}: actions from the window start to the fall
            pre = acts[max(0, oo - 8):oo]
            n_kick = int((np.abs(seg) > KICK).sum())
            if not true:
                cause = "unknown"
            elif n_kick > 0:
                cause = "kick"
            elif (np.abs(pre) < CALM).all():
                cause = "no_kick_disturbance"
            else:
                cause = "unknown"
            gt32 = onset(th[t + 1:t + L + 1])
            events.append(dict(base, t=t, onset=int(oo), lead=int(oo - t), gt_onset32=int(gt32), layer=layer,
                               pre8_absmax=float(np.abs(pre).max()), seg_absmax=float(np.abs(seg).max()),
                               seg_n_kick=n_kick, cause=cause, group="fall"))
        pri = {"t31": 0, "t>=31": 1, "t<31": 2}
        events.sort(key=lambda r: (pri[r["layer"]], r["t"]))
        falls += events[:2]
        if true:
            hold = np.array([t for t in range(31, T - L) if ok_slow[t] and
                             (np.abs(wrap(th[t:t + L + 1])) < UP).all()], np.int64)
            if len(hold):
                t = 31 if hold[0] == 31 else int(rng.choice(hold))
                holds.append(dict(base, t=t, onset=0, lead=0, gt_onset32=0, layer="t31" if t == 31 else "t>=31",
                                  pre8_absmax=float("nan"), seg_absmax=float(np.abs(acts[t:t + L]).max()),
                                  seg_n_kick=int((np.abs(acts[t:t + L]) > KICK).sum()), cause="", group="hold"))
    fall_eps = {r["e"] for r in falls if r["labelled"]}
    ctrl = [r for r in holds if r["e"] in fall_eps]
    if len(ctrl) < 20:
        rest = [r for r in holds if r["e"] not in fall_eps]
        ctrl += [rest[i] for i in rng.permutation(len(rest))[:20 - len(ctrl)]]
    rows = falls + ctrl
    json.dump(rows, open(os.path.join(OUT, "falls.json"), "w"), indent=0)
    save_csv(os.path.join(OUT, "falls.csv"), rows)
    log(f"falls: {len(falls)} fall windows, {len(ctrl)} hold controls")

    tab = []
    for name, sel in (("주(진짜 행동)", lambda r: r["labelled"]), ("보조(가짜 행동)", lambda r: not r["labelled"])):
        fr = [r for r in falls if sel(r)]
        for split in ("train", "heldout"):
            g = [r for r in fr if r["heldout"] == (split == "heldout")]
            tab.append([name, split, len(g), len({r["e"] for r in g}),
                        sum(r["layer"] == "t31" for r in g), sum(r["layer"] == "t>=31" for r in g),
                        sum(r["layer"] == "t<31" for r in g),
                        sum(r["cause"] == "kick" for r in g), sum(r["cause"] == "no_kick_disturbance" for r in g),
                        sum(r["cause"] == "unknown" for r in g)])
    body = ("낙하 구간: t에서 두 각 |θ|<0.45 ∧ 두 각속도 <1 rad/s ∧ valid, t+1..t+32 안에 어느 한 각이 0.45를 넘어 8스텝 이상 지속(평활 라벨 `ep_states`). "
            "사건(지속 이탈 시작 o)마다 후보 t ∈ [o−32, o−1] 중 t=31 > t≥31 무작위 > t<31 무작위로 하나, 에피소드당 우선 층 순으로 ≤2. "
            "원인: 진짜 행동에서 a_t..a_{o−1} 중 |a|>0.7 있으면 kick, 없고 직전 8스텝 |a|<0.3이면 no_kick_disturbance(외란 의심), 그 밖·가짜 행동은 unknown.\n\n")
    body += md_table(["표", "분할", "구간", "에피소드", "t=31", "t≥31", "t<31", "kick", "외란 의심", "미확인"], tab)
    m = [r for r in falls if r["labelled"]]
    if m:
        lead = np.array([r["lead"] for r in m])
        body += (f"\n주 표 리드(o−t) 분포: p10/50/90 = {np.percentile(lead, [10, 50, 90]).round(1).tolist()}; "
                 f"시작 kind: { {k: sum(r['kind'] == k for r in m) for k in S.KINDS} }; "
                 f"구간 |a| 최대 p50 {np.median([r['seg_absmax'] for r in m]):.2f}, 킥 스텝 수 p50 {np.median([r['seg_n_kick'] for r in m]):.0f}.\n")
    body += (f"\n대조군(직립 유지: t부터 t+32까지 두 각 <0.45, t≥31, 진짜 행동): {len(ctrl)}개 "
             f"(낙하 에피소드 안 {sum(r['e'] in fall_eps for r in ctrl)}, heldout {sum(r['heldout'] for r in ctrl)}). "
             f"파일: `work/diag/falls.json`, `falls.csv`.\n")
    append_report("falls — V3′ 낙하 구간", body)


# -- latent (V3'-a) ---------------------------------------------------------------------------------------------


def label_pred(frames, bg, rail):
    r = S.label_episode(frames, bg, rail)
    th = r["states"][:, 1:3].astype(np.float64)
    return th, float(np.isnan(th).any(1).mean())


def cmd_latent(a):
    d = D.Data(a.work)
    rows = [r for r in load_windows() if r["t"] >= 31]
    sub = RN.Submission(SUB, provider=a.provider)
    ref = RN.open_stem(os.path.join(D.KIT, "stem"), provider=a.provider)
    seeds = CT.seed_bundle(0, L, 1)[0]
    by_ep = {}
    for r in rows:
        by_ep.setdefault(r["e"], []).append(r)
    res = []
    t0 = time.time()
    for i, (e, rs) in enumerate(by_ep.items()):
        fr = d.ep_frames(e)
        acts = d.ep_actions(e).astype(np.float32)
        bg = np.asarray(d.backgrounds[e])
        rail = int(d.states_ep["rail_row"][e])
        grids = np.concatenate([sub.visual_encode(fr[s:s + 256]) for s in range(0, len(fr), 256)])
        ctx = sub.run("encode", grids=grids[None, :32], actions=acts[None, :31])["ctx"]
        need = {r["t"] for r in rs}
        snap = {31: ctx} if 31 in need else {}
        for t in range(32, max(need) + 1):                # path 1: diagnostic encode, then observe the real frames
            ctx = sub.run("observe", ctx=ctx, grid=grids[t][None], action_prev=acts[t - 1:t])["ctx_next"]
            if t in need:
                snap[t] = ctx
        for r in rs:
            t = r["t"]
            gt = fr[t + 1:t + L + 1]
            fut = acts[None, t:t + L]
            cl = SC.score_frames(SC.copy_last(ref, fr[t]), gt, bg)
            th_gt, nan_gt = label_pred(gt, bg, rail)
            out = dict(r, copy_last=cl["s_pred"], gt_lab32_onset=onset(th_gt), gt_lab32_nan=nan_gt)
            for path, c in (("p1", snap[t]),
                            ("p2", sub.run("encode", grids=grids[None, t - 31:t + 1], actions=acts[None, t - 31:t])["ctx"])):
                pred, _ = sub.predict(c, fut, seeds)
                sc = SC.score_frames(pred[0], gt, bg)
                th, nan = label_pred(pred[0], bg, rail)
                out.update({f"{path}_s": sc["s_pred"], f"{path}_T": sc["T"], f"{path}_nan": nan,
                            f"{path}_onset": onset(th) if nan <= 0.5 else -1})
            res.append(out)
        if (i + 1) % 20 == 0:
            log(f"latent: {i + 1}/{len(by_ep)} episodes ({time.time() - t0:.0f} s)")
    json.dump(res, open(os.path.join(OUT, "latent.json"), "w"), indent=0)
    save_csv(os.path.join(OUT, "latent.csv"), res)

    def summ(g, path):
        s = np.array([r[f"{path}_s"] for r in g])
        cl = np.array([r["copy_last"] for r in g])
        po = np.array([r[f"{path}_onset"] for r in g])
        go = np.array([r["gt_onset32"] for r in g])
        lf = po == -1
        both = (po > 0) & (go > 0)
        err = (po - go)[both]
        return [len(g), f2(s.mean()), f2(cl.mean()), f2(np.mean([r[f"{path}_T"] for r in g]), 1),
                f"{(po > 0).mean() * 100:.0f} %", f"{(po == 0).mean() * 100:.0f} %", f"{lf.mean() * 100:.0f} %",
                f2(np.mean(err), 1) if len(err) else "—", f2(np.median(np.abs(err)), 1) if len(err) else "—"]
    groups = [("낙하·주·t=31", lambda r: r["group"] == "fall" and r["labelled"] and r["layer"] == "t31"),
              ("낙하·주·t≥31 전체", lambda r: r["group"] == "fall" and r["labelled"]),
              ("낙하·주·kick", lambda r: r["group"] == "fall" and r["labelled"] and r["cause"] == "kick"),
              ("낙하·주·외란 의심", lambda r: r["group"] == "fall" and r["labelled"] and r["cause"] == "no_kick_disturbance"),
              ("낙하·주·heldout", lambda r: r["group"] == "fall" and r["labelled"] and r["heldout"]),
              ("낙하·보조(가짜 행동)", lambda r: r["group"] == "fall" and not r["labelled"]),
              ("대조·직립 유지", lambda r: r["group"] == "hold")]
    tab = []
    for name, sel in groups:
        g = [r for r in res if sel(r)]
        if g:
            for path in ("p1", "p2"):
                tab.append([name, "①" if path == "p1" else "②"] + summ(g, path))
    gl = [r for r in res if r["group"] == "fall"]
    body = ("`submission_v2`(3-1 = S5 그래프) ORT `" + a.provider + "`, 시드 묶음 0. 경로 ① = 진단 32장 encode → 실제 프레임 observe로 t까지(러너와 같은 호출), "
            "② = 프레임 t−31..t 재encode. 예측 = 기록 행동 a_t..a_{t+31}, 정답 = 프레임 t+1..t+32, 점수 = official-v5(배경 `backgrounds.npy`), "
            "copy-last = 프레임 t를 킷 stem에 통과시켜 반복. 낙하 시점: 예측 프레임 32장에 `states.label_episode`(그 32장으로 L1 추정) → 어느 각 >0.45가 min(8, 남은 스텝) 지속하는 첫 스텝; "
            "실제 = 평활 라벨 같은 규칙. 라벨러 미검출 = 각도 nan 프레임 >50 %(별도 집계, 낙하 판정에서 제외).\n\n")
    body += md_table(["구간", "경로", "n", "S_pred", "copy-last", "T 평균", "예측 낙하", "예측 무낙하", "라벨 미검출",
                      "시점 오차 평균(예측−실제)", "\\|오차\\| 중앙"], tab)
    if gl:
        body += (f"\n참고: 정답 32장에 같은 라벨러를 적용한 낙하 검출률(라벨러 자체 재현) {np.mean([r['gt_lab32_onset'] > 0 for r in gl]) * 100:.0f} %, "
                 f"정답 nan 비율 평균 {np.mean([r['gt_lab32_nan'] for r in gl]):.3f}. 리더보드 '직립에서 넘어짐' 19.86 (5구간 평균 62.79). 파일: `work/diag/latent.json`, `latent.csv`.\n")
    append_report("latent — V3′-a 잠재 모델(submission_v2)", body)


# -- sim (V3'-b) ----------------------------------------------------------------------------------------------


def encoder_e(d, dev):
    layout, enc, _ = TR.load_encoder(CKPT, dev)
    return TR.encode_all(d, enc, dev, np.arange(d.n_episodes))


def cmd_sim(a):
    d = D.Data(a.work)
    dev = torch.device(a.device)
    rows = load_windows()
    tab = TR.StateTable(d)
    e_all = encoder_e(d, dev)
    es = np.array([r["e"] for r in rows])
    ts = np.array([r["t"] for r in rows])
    b = TR.start_batch(d, tab, e_all, es, ts, dev)
    acts = TR.to_dev(d.actions[(d.act_offsets[es] + ts)[:, None] + np.arange(L)[None]].astype(np.float32), dev)
    idx = (d.offsets[es] + ts)[:, None] + np.arange(1, L + 1)[None]
    tgt_q, tgt_v, valid = tab.q[idx], tab.v[idx], tab.valid[idx]
    out = {}
    for name, path in DYN.items():
        dyn, _ = TR.load_dyn(path, dev)
        q, v, qs, vs = b["q"], b["v"], [], []
        with torch.no_grad():
            for h in range(L):
                q, v = dyn(q, v, acts[:, h], b["st"], b["e"])
                qs.append(q.cpu().numpy()), vs.append(v.cpu().numpy())
        qs, vs = np.stack(qs, 1), np.stack(vs, 1)
        out[name] = (qs, vs)
        for i, r in enumerate(rows):
            r[f"{name}_onset"] = onset(qs[i, :, 1:])
    groups = [("낙하·주·t=31", lambda r: r["group"] == "fall" and r["labelled"] and r["layer"] == "t31"),
              ("낙하·주 전체", lambda r: r["group"] == "fall" and r["labelled"]),
              ("낙하·주·kick", lambda r: r["group"] == "fall" and r["labelled"] and r["cause"] == "kick"),
              ("낙하·주·외란 의심", lambda r: r["group"] == "fall" and r["labelled"] and r["cause"] == "no_kick_disturbance"),
              ("낙하·주·heldout", lambda r: r["group"] == "fall" and r["labelled"] and r["heldout"]),
              ("낙하·보조(가짜 행동)", lambda r: r["group"] == "fall" and not r["labelled"]),
              ("대조·직립 유지", lambda r: r["group"] == "hold")]
    tab_rows, summary = [], {}
    for gname, sel in groups:
        m = np.array([sel(r) for r in rows])
        if not m.any():
            continue
        for name in DYN:
            qs, vs = out[name]
            cells = []
            for h in HS:
                ok = valid[m, h - 1]
                ang = wrap(qs[m, h - 1, 1:] - tgt_q[m, h - 1, 1:])[ok]
                w = (vs[m, h - 1, 1:] - tgt_v[m, h - 1, 1:])[ok]
                x = (qs[m, h - 1, 0] - tgt_q[m, h - 1, 0])[ok]
                cells.append(f"{np.sqrt((ang ** 2).mean()):.3f}/{np.sqrt((w ** 2).mean()):.2f}/{np.sqrt((x ** 2).mean()):.3f}")
            po = np.array([r[f"{name}_onset"] for r in rows])[m]
            go = np.array([r["gt_onset32"] for r in rows])[m]
            both = (po > 0) & (go > 0)
            err = (po - go)[both]
            tab_rows.append([gname, name, int(m.sum())] + cells +
                            [f"{(po > 0).mean() * 100:.0f} %", f2(err.mean(), 1) if len(err) else "—",
                             f2(np.median(np.abs(err)), 1) if len(err) else "—"])
            summary[f"{gname}|{name}"] = dict(n=int(m.sum()), pred_fall_rate=float((po > 0).mean()),
                                               onset_err_mean=float(err.mean()) if len(err) else None)
    tag = "_" + "_".join(DYN) if a.dyn else ""
    json.dump(dict(rows=rows, summary=summary), open(os.path.join(OUT, f"sim{tag}.json"), "w"), indent=0)
    save_csv(os.path.join(OUT, f"sim{tag}.csv"), rows)
    body = ("시작 = 평활 라벨 (q, v) at t, 기록 행동 a_t..a_{t+31}(주 = 진짜, 보조 = 가짜) 개루프 32스텝. "
            "칸 = RMSE 각도(rad, 두 링크 wrap)/각속도(rad/s)/x(D), 정답 valid 프레임만. 낙하 시점 규칙은 latent와 동일(시뮬레이터 각도). 모든 t 포함(t<31 포함).\n\n")
    body += md_table(["구간", "모델", "n"] + [f"h{h}" for h in HS] + ["예측 낙하율", "시점 오차 평균", "\\|오차\\| 중앙"], tab_rows)
    body += f"\n모델: " + ", ".join(f"{k} = `{os.path.basename(v)}`" for k, v in DYN.items()) + f". 파일: `work/diag/sim{tag}.json`, `sim{tag}.csv`.\n"
    append_report(f"sim{tag} — V3′-b 상태 시뮬레이터", body)


# -- head (V4) -------------------------------------------------------------------------------------------------


def masks(q, v):
    up = (np.abs(wrap(q[:, 1:])) < UP).all(1)
    fast = (np.abs(v[:, 1:]) >= W_SLOW).any(1)
    return {"저속 직립": up & ~fast, "고속 catch": up & fast, "그 밖": ~up}


def rollout_noise(ctrl, dyn, b, noise, steps=TR.CTRL_STEPS):
    """C2 closed loop: controller input = true features + noise[:, h] (B, steps, 10)."""
    q, v, qs = b["q"], b["v"], []
    with torch.no_grad():
        for h in range(steps):
            s10 = torch.cat([dyn.features(q, v), b["st"][:, :2]], 1) + noise[:, h]
            q, v = dyn(q, v, ctrl(s10, b["e"]), b["st"], b["e"])
            qs.append(q)
    return TR.upright_runs(torch.stack(qs, 1)).mean(1) * 100


def cmd_head(a):
    d = D.Data(a.work)
    dev = torch.device(a.device)
    layout, enc, _ = TR.load_encoder(CKPT, dev)
    tab = TR.StateTable(d)
    e_all = TR.encode_all(d, enc, dev, np.arange(d.n_episodes))
    pols = {k: TR.load_policy(p, dev) for k, p in POL.items()}
    head = pols["BC"][0].head.eval()
    lab, unl = d.heldout()
    held = np.concatenate([lab, unl])
    held = held[tab.leg_flag[held] == 0]
    P, Y, EP, TT = [], [], [], []
    for e in held:
        lo, T = d.offsets[e], d.lengths[e]
        ts = np.flatnonzero(tab.valid[lo + 31:lo + T]) + 31
        for s0 in range(0, len(ts), 1024):
            tt = ts[s0:s0 + 1024]
            ctx = TR.ctx_batch(d, e_all, np.full(len(tt), e), tt, dev, layout)
            with torch.no_grad():
                P.append(head(*layout.unpack(ctx)[1:]).float().cpu().numpy())
        Y.append(tab.s10(d, lo + ts, np.full(len(ts), e))), EP.append(np.full(len(ts), e)), TT.append(ts)
    P, Y, EP, TT = map(np.concatenate, (P, Y, EP, TT))
    idx = d.offsets[EP] + TT
    q, v = tab.q[idx], tab.v[idx]
    R = P - Y
    ang = np.stack([wrap(np.arctan2(P[:, 2], P[:, 3]) - np.arctan2(Y[:, 2], Y[:, 3])),
                    wrap(np.arctan2(P[:, 5], P[:, 6]) - np.arctan2(Y[:, 5], Y[:, 6]))], 1)
    comp = {"x": R[:, 0], "vx": R[:, 1], "θ1": ang[:, 0], "ω1": R[:, 4], "θ2": ang[:, 1], "ω2": R[:, 7]}
    ms = masks(q, v)
    consec = np.flatnonzero((np.diff(TT) == 1) & (np.diff(EP) == 0))
    t1, summary = [], {}
    for mname, m in ms.items():
        for cname, r in comp.items():
            eps = [e for e in held if (m & (EP == e)).sum() >= 10]
            eb = np.array([r[m & (EP == e)].mean() for e in eps])
            c = consec[m[consec] & m[consec + 1]]
            ac = float(np.corrcoef(r[c], r[c + 1])[0, 1]) if len(c) > 2 else float("nan")
            row = dict(n=int(m.sum()), rmse=float(np.sqrt((r[m] ** 2).mean())), bias=float(r[m].mean()),
                       ep_bias_std=float(eb.std()) if len(eb) else float("nan"), n_ep=len(eps), lag1=ac)
            summary[f"{mname}|{cname}"] = row
            t1.append([mname, cname, row["n"], f2(row["rmse"], 4), f"{row['bias']:+.4f}", f2(row["ep_bias_std"], 4),
                       row["n_ep"], f2(row["lag1"], 3)])
    e_t = TR.to_dev(e_all[EP], dev)
    acts = {}
    with torch.no_grad():
        for k, (pol, _) in pols.items():
            c = pol.ctrl.eval()
            acts[k] = (c(TR.to_dev(Y.astype(np.float32), dev), e_t).cpu().numpy(),
                       c(TR.to_dev(P.astype(np.float32), dev), e_t).cpu().numpy())
    t2 = []
    for mname, m in ms.items():
        for k, (al, ah) in acts.items():
            row = dict(mae=float(np.abs(ah - al)[m].mean()), sign=float((np.sign(ah) != np.sign(al))[m].mean()),
                       sat_label=float((np.abs(al) > 0.99)[m].mean()), sat_head=float((np.abs(ah) > 0.99)[m].mean()))
            summary[f"act|{mname}|{k}"] = row
            t2.append([mname, k, int(m.sum()), f2(row["mae"], 3), f"{row['sign'] * 100:.1f} %",
                       f"{row['sat_label'] * 100:.1f} %", f"{row['sat_head'] * 100:.1f} %"])

    # residual-block rollouts in C2 from the selection set's upright starts
    rng = np.random.default_rng(0)
    sel, kinds = TR.selection_set(d, tab, e_all, dev)
    keep = np.flatnonzero(kinds == "upright")
    b = {k: (x[keep] if not torch.is_tensor(x) else x[torch.from_numpy(keep).to(dev)]) for k, x in sel.items()}
    B, n = len(keep), TR.CTRL_STEPS
    up_m = ms["저속 직립"] | ms["고속 catch"]
    pools = {"all": np.ones(len(R), bool), "upright": up_m}

    def block(pool):
        series = [R[pool & (EP == e)] for e in held]
        series = [s for s in series if len(s) >= 128]
        out = np.zeros((B, n, 10), np.float32)
        for i in range(B):
            s = series[rng.integers(len(series))]
            if len(s) >= n:
                o = rng.integers(len(s) - n + 1)
                out[i] = s[o:o + n]
            else:
                out[i] = np.resize(s, (n, 10))            # cycle shorter series
        return out, len(series), int(sum(len(s) >= n for s in series))

    sigma = pols["BC"][1]["noise_sigma"].astype(np.float32)
    variants = {"없음": np.zeros((B, n, 10), np.float32),
                "i.i.d. 가우스 σ=noise_sigma": rng.standard_normal((B, n, 10)).astype(np.float32) * sigma}
    blk_info = {}
    for pname, pm in pools.items():
        Rp = R[pm].astype(np.float32)
        variants[f"i.i.d. 셔플 잔차({pname})"] = Rp[rng.integers(len(Rp), size=(B, n))]
        variants[f"block 잔차({pname})"], ns, nl = block(pm)
        blk_info[pname] = (ns, nl)
    dyn2, _ = TR.load_dyn(DYN["C2"], dev)
    t3 = []
    for vname, nz in variants.items():
        row = [vname]
        for k, (pol, _) in pols.items():
            u = rollout_noise(pol.ctrl.eval(), dyn2, b, TR.to_dev(nz, dev))
            summary[f"roll|{vname}|{k}"] = float(u.mean())
            row.append(f2(float(u.mean()), 1))
        t3.append(row)
    json.dump(summary, open(os.path.join(OUT, "head.json"), "w"), indent=1)
    body = (f"보류 {len(held)}편, t≥31 valid 프레임 {len(R)}개, 헤드 `ckpt_statehead_train_S_w128.pt`(ctx = 학습 경로 `ctx_batch`, cmd_d4와 같음). "
            "마스크는 평활 라벨 기준: 저속 직립 = 두 각 <0.45 ∧ 두 각속도 <1 rad/s, 고속 catch = 두 각 <0.45 ∧ 어느 각속도 ≥1, 그 밖. "
            "에피소드 바이어스 표준편차 = 마스크 프레임 ≥10인 에피소드별 평균 잔차의 표준편차. lag-1 = 같은 에피소드 연속 프레임 쌍.\n\n")
    body += md_table(["마스크", "성분", "n", "RMSE", "바이어스", "에피소드 바이어스 SD", "에피소드 수", "lag-1"], t1)
    body += "\n행동 차이(같은 제어기, 라벨 상태 입력 vs 헤드 출력 입력; 포화 = |a|>0.99):\n\n"
    body += md_table(["마스크", "제어기", "n", "MAE", "부호 불일치", "포화(라벨)", "포화(헤드)"], t2)
    body += (f"\nC₂(`_sg_s1`) 폐루프, selection_set의 upright 시작 {B}개, 512스텝, push 없음, 값 = 100·mean u_t. 잡음은 제어기 입력 10차원에 더함. "
             f"block = 한 보류 에피소드의 잔차 시계열(시간순, flag 공백은 건너뜀)에서 연속 512개, 길이 <512면 순환; "
             f"all 풀 사용 가능 에피소드 {blk_info['all'][0]}(≥512: {blk_info['all'][1]}), upright 풀 {blk_info['upright'][0]}(≥512: {blk_info['upright'][1]}). "
             f"i.i.d. 셔플 = 같은 풀에서 스텝마다 독립 추출.\n\n")
    body += md_table(["입력 잡음", "BC", "CL"], t3)
    body += "\n파일: `work/diag/head.json`.\n"
    append_report("head — V4 헤드 직립 정밀도", body)


# -- free (V1/V2 reference) -------------------------------------------------------------------------------------


def cmd_free(a):
    if a.sub:
        return free_submission(a)
    d = D.Data(a.work)
    dev = torch.device(a.device)
    tab = TR.StateTable(d)
    e_all = encoder_e(d, dev)
    sel, kinds = TR.selection_set(d, tab, e_all, dev)
    keep = np.flatnonzero(kinds == "upright")[:50]
    b = {k: (x[keep] if not torch.is_tensor(x) else x[torch.from_numpy(keep).to(dev)]) for k, x in sel.items()}
    rng = np.random.default_rng(0)
    n, H = len(keep), 128
    acts = {"a=0": np.zeros((n, H), np.float32), "a~U(-1,1)": rng.uniform(-1, 1, (n, H)).astype(np.float32)}
    pts = (1, 8, 16, 32, 40, 64, 128)
    t1, summary = [], {}
    for name, path in DYN.items():
        dyn, _ = TR.load_dyn(path, dev)
        for an, ac in acts.items():
            q, v, qs = b["q"], b["v"], []
            at = TR.to_dev(ac, dev)
            with torch.no_grad():
                for h in range(H):
                    q, v = dyn(q, v, at[:, h], b["st"], b["e"])
                    qs.append(q.cpu().numpy())
            qs = np.stack(qs, 1)
            upf = (np.abs(wrap(qs[:, :, 1:])) < UP).all(-1).mean(0)
            summary[f"{name}|{an}"] = upf.tolist()
            t1.append([name, an] + [f"{upf[p - 1] * 100:.0f}" for p in pts])
    tag = "_" + "_".join(DYN) if a.dyn else ""
    if a.dyn:
        json.dump(summary, open(os.path.join(OUT, f"free{tag}.json"), "w"), indent=1)
        body = ("상태 시뮬레이터만(`--dyn` " + ", ".join(f"{k} = `{os.path.basename(v)}`" for k, v in DYN.items()) +
                "): selection_set upright 시작 50개, 128스텝, 값 = 그 스텝에 두 각 <0.45인 시작 비율(%).\n\n")
        body += md_table(["모델", "행동"] + [f"h{p}" for p in pts], t1)
        append_report(f"free{tag} — 상태 시뮬레이터 무제어·무작위 행동", body + f"\n파일: `work/diag/free{tag}.json`.\n")
        return
    sub = RN.Submission(SUB, provider=a.provider)
    seeds = CT.seed_bundle(0, L, 1)[0]
    lab, unl = d.heldout()
    up_eps = [e for e in np.concatenate([lab, unl, d.episodes("train")]) if d.states_ep["kind"][e] == "upright"
              and not d.states_ep["leg_flag"][e]][:50]
    t2 = []
    for an in acts:
        fr_up, nan_r = [], []
        for e in up_eps:
            fr = d.ep_frames(e, 0, 32)
            ac = d.ep_actions(e).astype(np.float32)
            ctx = sub.encode_context(fr[None], ac[None, :31])
            fut = np.zeros((1, L), np.float32) if an == "a=0" else rng.uniform(-1, 1, (1, L)).astype(np.float32)
            pred, _ = sub.predict(ctx, fut, seeds)
            th, nr = label_pred(pred[0], np.asarray(d.backgrounds[e]), int(d.states_ep["rail_row"][e]))
            with np.errstate(invalid="ignore"):
                fr_up.append((np.abs(wrap(th)) < UP).all(1))
            nan_r.append(nr)
        upf = np.mean(fr_up, 0)
        summary[f"latent|{an}"] = dict(upright=upf.tolist(), nan=float(np.mean(nan_r)))
        t2.append([an, len(up_eps)] + [f"{upf[p - 1] * 100:.0f}" for p in (1, 8, 16, 32)] + [f"{(1 - np.mean(nan_r)) * 100:.0f} %"])
    json.dump(summary, open(os.path.join(OUT, "free.json"), "w"), indent=1)
    body = ("참고치(확정 기준 없음). 상태 시뮬레이터: selection_set upright 시작 50개, 128스텝, 값 = 그 스텝에 두 각 <0.45인 시작 비율(%).\n\n")
    body += md_table(["모델", "행동"] + [f"h{p}" for p in pts], t1)
    body += ("\n잠재 모델(`submission_v2`): kind=upright 에피소드 50편(보류 우선), 진단 32장 encode 후 32스텝 예측, 예측 프레임 라벨러 각도로 직립 비율(nan은 비직립으로 셈).\n\n")
    body += md_table(["행동", "n", "h1", "h8", "h16", "h32", "라벨러 유효(각도 비nan) 비율"], t2)
    body += "\n파일: `work/diag/free.json`.\n"
    append_report("free — V1/V2 보조(무제어·무작위 행동)", body)


def free_submission(a):
    """Existing free episode ordering, with finite-angle crossing times and explicit split columns."""
    d = D.Data(a.work)
    lab, unl = d.heldout()
    held = set(np.concatenate([lab, unl]).tolist())
    es = [int(e) for e in np.concatenate([lab, unl, d.episodes('train')])
          if d.states_ep['kind'][e] == 'upright' and not d.states_ep['leg_flag'][e]][:50]
    sub = RN.Submission(a.sub, provider=a.provider)
    seeds = CT.seed_bundle(0, L, 1)[0]
    rows = []
    for e in es:
        ctx = sub.encode_context(d.ep_frames(e, 0, 32)[None], d.ep_actions(e)[None, :31].astype(np.float32))
        pred, _ = sub.predict(ctx, np.zeros((1, L), np.float32), seeds)
        th, nr = label_pred(pred[0], np.asarray(d.backgrounds[e]), int(d.states_ep['rail_row'][e]))
        valid = np.isfinite(th)
        with np.errstate(invalid='ignore'):
            hit = np.flatnonzero((valid & (np.abs(wrap(th)) >= UP)).any(1))
        rows.append(dict(e=e, id=int(d.ids[e]), heldout=e in held, steps=int(hit[0] + 1) if len(hit) else L + 1,
                         censored=not bool(len(hit)), invalid_frames=int((~valid.all(1)).sum()), nan=float(nr)))
    summary = {}
    for split in ('all', 'train', 'heldout'):
        part = [r for r in rows if split == 'all' or r['heldout'] == (split == 'heldout')]
        summary[split] = dict(n=len(part), median=float(np.median([r['steps'] for r in part])),
                              censored=sum(r['censored'] for r in part),
                              invalid_frames=sum(r['invalid_frames'] for r in part))
    json.dump(dict(sub=a.sub, horizon=L, threshold=UP, rows=rows, summary=summary), open(a.out, 'w'), indent=1)
    log('zero-force finite-angle crossing:', summary)


# -- A2' fine-tune evaluation (torch, called from train.py dynamics --init) --------------------------------


class FTEval:
    """Fixed sets, ctx precomputed once (the encoder is frozen): heldout-20 t=31 (evaluate.pred), the latent set
    (main fall windows t>=31 + upright-hold controls, path 1 = direct pack, equal to encode -> observe (ctxcheck)),
    and the 50 upright-kind episodes of `free` (a = 0 for 40 steps, a ~ U(-1, 1) seed 0 for 64 steps).
    The rollout mirrors evaluate.torch_rollout (predict_step -> decode -> quantize -> update) in fp32, batched."""

    def __init__(self, d, stem, enc, layout, dev):
        self.d, self.stem, self.layout, self.dev = d, stem, layout, dev
        lab, unl = d.heldout()
        rows = [r for r in load_windows() if r["t"] >= 31 and (r["group"] == "hold" or r["labelled"])]
        up_eps = [e for e in np.concatenate([lab, unl, d.episodes("train")]) if d.states_ep["kind"][e] == "upright"
                  and not d.states_ep["leg_flag"][e]][:50]
        self.sets = {"held20": [(int(e), 31) for e in lab], "latent": [(r["e"], r["t"]) for r in rows],
                     "free": [(int(e), 31) for e in up_eps]}
        self.tags = [(r["group"], r["heldout"]) for r in rows]
        self.ctx = {}
        with torch.no_grad():
            for name, items in self.sets.items():
                cs = []
                for e, t in items:
                    g = self.grids(e, list(range(32)) + list(range(t - 7, t + 1)))
                    acts = torch.from_numpy(d.ep_actions(e).astype(np.float32)).to(dev)
                    ctx31 = layout.pack(g[None, 31], g[None, 24:32], acts[None, 24:31], enc(g[None, :32], acts[None, :31]))
                    e_vec = layout.unpack(ctx31)[3]
                    cs.append(layout.pack(g[None, 31], g[None, 32:], acts[None, t - 7:t], e_vec))
                self.ctx[name] = torch.cat(cs)
        rng = np.random.default_rng(0)
        self.fut = {"held20": np.stack([d.ep_actions(e)[31:31 + L] for e, _ in self.sets["held20"]]),
                    "latent": np.stack([d.ep_actions(e)[t:t + L] for e, t in self.sets["latent"]]),
                    "a0": np.zeros((len(up_eps), 40), np.float32),
                    "rand": rng.uniform(-1, 1, (len(up_eps), 64)).astype(np.float32)}

    def grids(self, e, ts):
        fr = self.d.ep_frames(e)[ts]
        x = torch.from_numpy(fr).to(self.dev).permute(0, 3, 1, 2).float() / 255.0
        return self.stem.encoder(x)

    def rollout(self, pstep, upd, ctx, fut, chunk=32):
        out = []
        with torch.no_grad():
            for s in range(0, len(ctx), chunk):
                c = ctx[s:s + chunk]
                a = torch.from_numpy(np.asarray(fut[s:s + chunk], np.float32)).to(self.dev)
                fr = []
                for h in range(a.shape[1]):
                    z = pstep(None, None, None, a[:, h:h + 1], c)
                    fr.append(CT.quantize(self.stem.decoder(z[:, 0]).permute(0, 2, 3, 1).cpu().numpy()))
                    c = upd(c, z, a[:, h:h + 1])
                out.append(np.stack(fr, 1))
        return np.concatenate(out)

    def score(self, name, pred):
        s = []
        for (e, t), p in zip(self.sets[name], pred):
            s.append(SC.score_frames(p, self.d.ep_frames(e, t + 1, t + 1 + L), np.asarray(self.d.backgrounds[e]))["s_pred"])
        return np.array(s)

    def upright(self, pred, h):
        up, valid = [], []
        for (e, _), p in zip(self.sets["free"], pred):
            th, _ = label_pred(p, np.asarray(self.d.backgrounds[e]), int(self.d.states_ep["rail_row"][e]))
            with np.errstate(invalid="ignore"):
                up.append(bool((np.abs(wrap(th[h - 1])) < UP).all()))
            valid.append(bool(np.isfinite(th[h - 1]).all()))
        return float(np.mean(up)), float(np.mean(valid))

    def run(self, pstep, upd):
        r = {"held20": float(self.score("held20", self.rollout(pstep, upd, self.ctx["held20"], self.fut["held20"])).mean())}
        s = self.score("latent", self.rollout(pstep, upd, self.ctx["latent"], self.fut["latent"]))
        g = np.array([t[0] for t in self.tags])
        h = np.array([t[1] for t in self.tags])
        r.update(fall=float(s[g == "fall"].mean()), hold=float(s[g == "hold"].mean()),
                 fall_heldout=float(s[(g == "fall") & h].mean()), n_fall=int((g == "fall").sum()), n_hold=int((g == "hold").sum()))
        r["a0_h40_upright"], r["a0_h40_valid"] = self.upright(self.rollout(pstep, upd, self.ctx["free"], self.fut["a0"]), 40)
        r["rand_h64_upright"], r["rand_h64_valid"] = self.upright(self.rollout(pstep, upd, self.ctx["free"], self.fut["rand"]), 64)
        return r


def fmt_ft(r):
    return (f"FT eval: heldout-20 S_pred {r['held20']:.2f} | latent set path 1: fall({r['n_fall']}) {r['fall']:.2f} "
            f"[heldout {r['fall_heldout']:.2f}] hold({r['n_hold']}) {r['hold']:.2f} | free: a=0 h40 upright {r['a0_h40_upright'] * 100:.0f} % "
            f"(labeller valid {r['a0_h40_valid'] * 100:.0f} %), U(-1,1) h64 upright {r['rand_h64_upright'] * 100:.0f} % "
            f"(valid {r['rand_h64_valid'] * 100:.0f} %)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["falls", "latent", "sim", "head", "free"])
    ap.add_argument("--work", default=D.WORK)
    ap.add_argument("--provider", default="cuda")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dyn", nargs="*", default=None, help="sim/free: NAME=ckpt pairs replacing C, C2 (free then skips the latent model)")
    ap.add_argument("--sub", help="free: evaluate this submission's zero-force crossing times")
    ap.add_argument("--out", help="free --sub: result JSON path")
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    if a.dyn:
        DYN.clear()
        DYN.update(x.split("=", 1) for x in a.dyn)
    {"falls": cmd_falls, "latent": cmd_latent, "sim": cmd_sim, "head": cmd_head, "free": cmd_free}[a.cmd](a)


if __name__ == "__main__":
    main()
