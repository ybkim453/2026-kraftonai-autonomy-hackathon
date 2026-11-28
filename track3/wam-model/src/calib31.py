"""3-1 per-regime evaluator calibrated against the leaderboard's per-regime S_pred.

    python src/calib31.py windows                      # -> work/diag/calib31_windows.json
    python src/calib31.py calib  [--sub submission_v2]  # hypotheses H1..H4 on the original model
    python src/calib31.py models [--subs ...]           # per-regime S_pred, paired diff vs the original + bootstrap CI

Window = the episode's opening, as in the rules: context o[0..31] + a[0..30] (the diagnostic segment), future
a[31..62], targets o[32..63] (README "Published constants": L = 32).  Regime of each window from the colour-geometry
states (`Data.ep_states`, frames 32..63) and the start kind (`states.start_kind`), rules in `regime`.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

import data as D
import diag as DG
import scoring as SC
import states as S
from wam import contract as CT
from wam import runner as RN

log = D.log
OUT = os.path.join(D.WORK, "diag")
T0, L = CT.DIAG_FRAMES, SC.L
REGIMES = ("weak", "pump", "upright_fall", "catch", "big")
NAMES = {"weak": "매달린 채 약하게 구동", "pump": "매달린 채 에너지를 높임", "upright_fall": "직립에서 넘어짐",
         "catch": "흔들어 올려 받아내기", "big": "크게 흔들림"}
LEADERBOARD = {"weak": 76.59, "pump": 79.30, "upright_fall": 19.86, "catch": 66.87, "big": 71.32}
ORIG = "submission_v2"
MODELS = ("submission_v2", "submission_v4", "submission_v7", "submission_v8", "cand_a05", "submission_v5")

UP = 0.45              # rules' upright band (rad)
FALL_RUN = 3           # upright_fall: some |th| > UP for this many consecutive frames in 32..63
CATCH_RUN = 5          # catch: both |th| < UP for this many consecutive frames in 32..63 (rules' 5-step standing run)
BIG_AMP = np.pi / 2    # big: link 1 beyond horizontal (distance from hanging) already in frames 32..47
PUMP_GAIN = 0.2        # pump: max link-1 amplitude of 48..63 exceeds that of 32..47 by this (rad)
BIG2_AMP = 1.0         # big, variant "sustained" (H6): link-1 amplitude >= this in 32..63 and not rising by PUMP_GAIN
WEAK_AMP = 1.2         # weak: link-1 amplitude below this through 32..63
WEAK_RMS = 0.35        # weak: rms of the future actions a[31..62] at most this
LEAD = (3, 6)          # upright_fall: fall onset o - window end t
EXTRA = ("fall_ep0",)  # episode-opening upright falls (H1 definition), reported beside the five
CAP = 60               # windows per regime
BATCH = 32
N_BOOT = 2000


def longest_run(m) -> int:
    best = cur = 0
    for v in m:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def features(d: D.Data, e: int) -> dict:
    st = d.ep_states(e)
    th = np.stack([st["th1"], st["th2"]], 1)[:T0 + L]
    a = d.ep_actions(e)[CT.DIAG_ACTIONS:CT.DIAG_ACTIONS + L]
    with np.errstate(invalid="ignore"):
        out = (np.abs(S.wrap(th)) > UP).any(1)[T0:]
        up = (np.abs(S.wrap(th)) < UP).all(1)[T0:]
        hang = np.abs(S.wrap(th[:, 0] - np.pi))
    return dict(e=int(e), id=int(d.ids[e]), kind=str(st["kind"]), labelled=bool(d.labelled[e]),
                fall_run=longest_run(out), up_run=longest_run(up),
                amp1=float(np.nanmax(hang[T0:T0 + 16])), amp2=float(np.nanmax(hang[T0 + 16:T0 + L])),
                a_rms=float(np.sqrt((a ** 2).mean())), a_max=float(np.abs(a).max()))


def regime(f: dict, big: str = "horizontal", pump_max: float = np.inf) -> str | None:
    """Rules order: upright start -> upright_fall (if it falls) / none (holds: not one of the five regimes);
    else catch > big > pump > weak; anything else none."""
    if f["kind"] == "upright":
        return "upright_fall" if f["fall_run"] >= FALL_RUN else None
    if f["up_run"] >= CATCH_RUN:
        return "catch"
    if big == "horizontal" and f["amp1"] >= BIG_AMP:
        return "big"
    if big == "sustained" and max(f["amp1"], f["amp2"]) >= BIG2_AMP and f["amp2"] - f["amp1"] < PUMP_GAIN:
        return "big"
    if f["amp2"] - f["amp1"] >= PUMP_GAIN and max(f["amp1"], f["amp2"]) < pump_max:
        return "pump"
    if f["kind"] == "hanging" and max(f["amp1"], f["amp2"]) < WEAK_AMP and f["a_rms"] <= WEAK_RMS:
        return "weak"
    return None


def cmd_windows(a):
    d = D.Data(a.work)
    lab, unl = d.heldout()
    held = set(np.concatenate([lab, unl]).tolist())
    lf = np.asarray(d.states_ep["leg_flag"]).astype(int)
    feats = [features(d, e) for e in range(d.n_episodes) if not lf[e]]
    rng = np.random.default_rng(0)
    sel, counts = [], {}
    for r in REGIMES:
        g = [dict(f, regime=r, heldout=f["e"] in held) for f in feats if regime(f, a.big, a.pump_max) == r]
        order = sorted(range(len(g)), key=lambda i: (not g[i]["labelled"], not g[i]["heldout"], rng.random()))
        pick = [g[i] for i in order[:a.cap]]
        counts[r] = dict(pool=len(g), pool_true=sum(x["labelled"] for x in g), picked=len(pick),
                         picked_true=sum(x["labelled"] for x in pick), picked_heldout=sum(x["heldout"] for x in pick))
        sel += pick
    counts["fall_ep0"] = counts.pop("upright_fall")
    sel = [dict(w, t=T0 - 1) if w["regime"] != "upright_fall" else dict(w, regime="fall_ep0", t=T0 - 1) for w in sel]
    fl = lead_windows(d, held, rng)
    order = sorted(range(len(fl)), key=lambda i: (not fl[i]["labelled"], not fl[i]["heldout"], rng.random()))
    pick = [fl[i] for i in order[:a.cap]]
    counts["upright_fall"] = dict(pool=len(fl), pool_true=sum(x["labelled"] for x in fl), picked=len(pick),
                                  picked_true=sum(x["labelled"] for x in pick), picked_heldout=sum(x["heldout"] for x in pick))
    sel += pick
    none = sum(regime(f, a.big, a.pump_max) is None for f in feats)
    json.dump(dict(rules=dict(rules(), big=a.big, pump_max=a.pump_max), counts=counts, unassigned=none, windows=sel),
              open(a.windows, "w"), indent=0)
    log("windows:", counts, "unassigned", none)


def lead_windows(d: D.Data, held, rng) -> list:
    """upright_fall: fall events of `diag.cmd_falls` (work/diag/falls.json: onset o = first frame of a
    sustained exit from the upright band); window end t = o - lead, lead in LEAD drawn among those with
    `diag.upright_slow` & valid at t (upright and slow at the window end), T0 - 1 <= t <= len - L - 1."""
    rows = [r for r in json.load(open(os.path.join(OUT, "falls.json"))) if r["group"] == "fall"]
    seen, out = set(), []
    for r in rows:
        e, o = r["e"], r["onset"]
        if (e, o) in seen:
            continue
        seen.add((e, o))
        st = d.ep_states(e)
        th = np.stack([st["th1"], st["th2"]], 1)
        with np.errstate(invalid="ignore"):
            ok = DG.upright_slow(th, st["v"][:, 1:]) & st["valid"]
        cand = [o - k for k in range(LEAD[0], LEAD[1] + 1) if T0 - 1 <= o - k <= d.lengths[e] - L - 1 and ok[o - k]]
        if not cand:
            continue
        t = int(rng.choice(cand))
        out.append(dict(e=int(e), id=int(d.ids[e]), kind=str(st["kind"]), labelled=bool(d.labelled[e]),
                        heldout=int(e) in held, regime="upright_fall", t=t, onset=int(o), lead=int(o - t)))
    return out


def rules() -> dict:
    return dict(UP=UP, LEAD=LEAD, FALL_RUN=FALL_RUN, CATCH_RUN=CATCH_RUN, BIG_AMP=BIG_AMP, BIG2_AMP=BIG2_AMP, PUMP_GAIN=PUMP_GAIN,
                WEAK_AMP=WEAK_AMP, WEAK_RMS=WEAK_RMS, CAP=CAP)


def load_windows(path):
    return json.load(open(path))["windows"]


def clean_background(d: D.Data, e: int) -> np.ndarray:
    """H3: median of the 64 frames `make_backgrounds` uses, excluding pixels the colour classifier calls machine
    (orange | blue | dark, dilated 2 px); pixels never free fall back to the plain median."""
    sel = np.linspace(0, d.lengths[e] - 1, 64).astype(np.int64)
    fr = np.stack([d.frames[d.offsets[e] + t] for t in sel]).astype(np.float32)
    m = np.stack([SC.dilate(o | b | k) for o, b, k in (S.classify(f) for f in fr)])
    x = np.where(m[..., None], np.nan, fr)
    bg = np.nanmedian(x, axis=0)
    plain = np.median(fr, axis=0)
    return np.where(np.isnan(bg), plain, bg).astype(np.uint8)


def rollout(d: D.Data, sub_dir: str, wins, pseudo_all: bool, provider: str):
    sub = RN.Submission(sub_dir, provider=provider)
    out = []
    for s in range(0, len(wins), BATCH):
        part = wins[s:s + BATCH]
        ins = []
        for w in part:
            act, t = d.ep_actions(w["e"], pseudo=pseudo_all), w["t"]
            ins.append((d.ep_frames(w["e"], t + 1 - T0, t + 1), act[t + 1 - T0:t], act[t:t + L]))
        cf, ca, fa = (np.stack(x).astype(np.float32 if i else np.uint8) for i, x in enumerate(zip(*ins)))
        out.append(RN.rollout_prediction(sub, cf, ca, fa, seed_base=0, n_seeds=1)[0])
    return np.concatenate(out)


def score(d: D.Data, wins, preds, bgs) -> np.ndarray:
    return np.array([SC.score_frames(p, d.ep_frames(w["e"], w["t"] + 1, w["t"] + 1 + L), bg)["s_pred"]
                     for w, p, bg in zip(wins, preds, bgs)])


def table(wins, s, mask=None) -> dict:
    reg = np.array([w["regime"] for w in wins])
    keep = np.ones(len(wins), bool) if mask is None else mask
    res = {r: dict(n=int((keep & (reg == r)).sum()),
                   s=float(s[keep & (reg == r)].mean()) if (keep & (reg == r)).any() else float("nan")) for r in REGIMES}
    res["mean"] = float(np.nanmean([res[r]["s"] for r in REGIMES]))
    lab = np.array([w["labelled"] for w in wins])
    for name, m in (("fall_true", (reg == "upright_fall") & lab), ("fall_pseudo", (reg == "upright_fall") & ~lab),
                    ("fall_ep0", reg == "fall_ep0")):
        res[name] = dict(n=int((keep & m).sum()), s=float(s[keep & m].mean()) if (keep & m).any() else float("nan"))
    return res


def calibrated(t: dict) -> dict:
    ours = np.array([t[r]["s"] for r in REGIMES])
    lb = np.array([LEADERBOARD[r] for r in REGIMES])
    rank_ok = bool((np.argsort(np.argsort(ours)) == np.argsort(np.argsort(lb))).all())
    diff = ours - lb
    return dict(within5=bool(np.nanmax(np.abs(diff)) <= 5), rank_match=rank_ok, max_abs_diff=float(np.nanmax(np.abs(diff))), fall_le_35=bool(t["upright_fall"]["s"] <= 35),
                calibrated=bool(rank_ok and np.nanmax(np.abs(diff)) <= 10 and t["upright_fall"]["s"] <= 35),
                diff={r: float(x) for r, x in zip(REGIMES, diff)})


def md(rows_by_name: dict) -> str:
    head = (["시도"] + [f"{NAMES[r]} (n)" for r in REGIMES] + ["평균", "순위 일치", "최대 |차|", "교정(±10)", "±5 안"]
            + ["넘어짐·진짜 행동", "넘어짐·가짜 행동", "넘어짐·에피소드 시작 창"])
    rows = [["리더보드"] + [f"{LEADERBOARD[r]:.2f}" for r in REGIMES] + [f"{np.mean(list(LEADERBOARD.values())):.2f}"] + [""] * 7]
    for name, t in rows_by_name.items():
        c = calibrated(t)
        rows.append([name] + [f"{t[r]['s']:.2f} ({t[r]['n']})" for r in REGIMES] +
                    [f"{t['mean']:.2f}", str(c["rank_match"]), f"{c['max_abs_diff']:.1f}", str(c["calibrated"]),
                     str(c["max_abs_diff"] <= 5)] + [f"{t[k]['s']:.2f} ({t[k]['n']})" for k in ("fall_true", "fall_pseudo", "fall_ep0")])
    return DG.md_table(head, rows)


def cmd_calib(a):
    d = D.Data(a.work)
    wins = load_windows(a.windows)
    bg_med = [np.asarray(d.backgrounds[w["e"]]) for w in wins]
    bg_clean = [clean_background(d, w["e"]) for w in wins]
    log("backgrounds ready")
    held = np.array([w["heldout"] for w in wins])
    true = np.array([w["labelled"] for w in wins])
    p_auto = rollout(d, a.sub, wins, False, a.provider)
    log("rollout auto done")
    p_pseudo = rollout(d, a.sub, wins, True, a.provider)
    log("rollout pseudo done")
    s = {"auto_med": score(d, wins, p_auto, bg_med), "auto_clean": score(d, wins, p_auto, bg_clean),
         "pseudo_med": score(d, wins, p_pseudo, bg_med), "pseudo_clean": score(d, wins, p_pseudo, bg_clean)}
    tabs = {"H1 행동=진짜/가짜(auto), B=시간 중앙값": table(wins, s["auto_med"]),
            "H2 행동=전부 가짜(IDM), B=시간 중앙값": table(wins, s["pseudo_med"]),
            "H3 행동=auto, B=기계 제외 중앙값": table(wins, s["auto_clean"]),
            "H3b 행동=전부 가짜, B=기계 제외 중앙값": table(wins, s["pseudo_clean"]),
            "H4 보류 에피소드만, auto, B=중앙값": table(wins, s["auto_med"], held),
            "H4b 보류만, auto, B=기계 제외": table(wins, s["auto_clean"], held),
            "H5 진짜 행동 창만, B=중앙값": table(wins, s["auto_med"], true),
            "H5b 진짜 행동 창만, B=기계 제외": table(wins, s["auto_clean"], true)}
    for k, t in tabs.items():
        log(k, {r: round(t[r]["s"], 2) for r in REGIMES}, calibrated(t))
    json.dump(dict(sub=a.sub, windows=a.windows, tables=tabs, verdicts={k: calibrated(t) for k, t in tabs.items()},
                   per_window={k: v.tolist() for k, v in s.items()}),
              open(os.path.join(OUT, a.calib_out), "w"), indent=0)
    print(md(tabs))


def boot_ci(x, rng) -> list:
    if len(x) == 0:
        return [float("nan"), float("nan")]
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(N_BOOT)])
    return np.percentile(m, [2.5, 97.5]).tolist()


def cmd_models(a):
    d = D.Data(a.work)
    wins = load_windows(a.windows)
    bg_fn = (lambda w: clean_background(d, w["e"])) if a.bg == "clean" else (lambda w: np.asarray(d.backgrounds[w["e"]]))
    bgs = [bg_fn(w) for w in wins]
    reg = np.array([w["regime"] for w in wins])
    scores, tabs = {}, {}
    for m in a.subs:
        scores[m] = score(d, wins, rollout(d, os.path.join(D.ROOT, m), wins, a.pseudo_all, a.provider), bgs)
        tabs[m] = table(wins, scores[m])
        log(m, {r: round(tabs[m][r]["s"], 2) for r in REGIMES}, "mean", round(tabs[m]["mean"], 2))
    rng = np.random.default_rng(0)
    paired = {}
    for m in a.subs[1:]:
        paired[m] = {}
        for r in REGIMES:
            x = (scores[m] - scores[a.subs[0]])[reg == r]
            paired[m][r] = dict(diff=float(x.mean()), ci95=boot_ci(x, rng))
        dm = []
        for _ in range(N_BOOT):                               # regime mean of the paired diff, regimes resampled within
            dm.append(np.mean([(lambda x: x[rng.integers(0, len(x), len(x))].mean())((scores[m] - scores[a.subs[0]])[reg == r])
                               for r in REGIMES]))
        paired[m]["mean"] = dict(diff=float(np.mean([paired[m][r]["diff"] for r in REGIMES])),
                                 ci95=np.percentile(dm, [2.5, 97.5]).tolist())
    json.dump(dict(windows_file=a.windows, bg=a.bg, pseudo_all=a.pseudo_all, base=a.subs[0], tables=tabs, paired=paired,
                   split_tables={split: {m: table(wins, s, np.array([w['heldout'] == (split == 'heldout') for w in wins]))
                                         for m, s in scores.items()} for split in ('train', 'heldout')},
                   per_window={m: v.tolist() for m, v in scores.items()},
                   windows=[dict(e=w["e"], id=w["id"], regime=w["regime"], labelled=w["labelled"], heldout=w["heldout"])
                            for w in wins]),
              open(os.path.join(OUT, a.out), "w"), indent=0)
    print(md(tabs))
    head = ["모델"] + [NAMES[r] for r in REGIMES] + ["구간 평균"]
    rows = [[m] + [f"{paired[m][k]['diff']:+.2f} [{paired[m][k]['ci95'][0]:+.2f}, {paired[m][k]['ci95'][1]:+.2f}]"
                   for k in REGIMES + ("mean",)] for m in paired]
    print(DG.md_table(head, rows))


def paired_table(scores: dict, reg, base: str, rng) -> dict:
    out = {}
    for m in scores:
        if m == base:
            continue
        x = {r: (scores[m] - scores[base])[reg == r] for r in REGIMES}
        boot = [np.mean([x[r][rng.integers(0, len(x[r]), len(x[r]))].mean() for r in REGIMES]) for _ in range(N_BOOT)]
        out[m] = {r: dict(diff=float(x[r].mean()), ci95=boot_ci(x[r], rng)) for r in REGIMES}
        out[m]["mean"] = dict(diff=float(np.mean([x[r].mean() for r in REGIMES])), ci95=np.percentile(boot, [2.5, 97.5]).tolist())
    return out


def cmd_paired(a):
    """Re-base the paired differences of a `models` output on another model (no rollouts)."""
    path = os.path.join(OUT, a.out)
    j = json.load(open(path))
    scores = {m: np.array(v) for m, v in j["per_window"].items()}
    reg = np.array([w["regime"] for w in j["windows"]])
    if a.episode_bootstrap:
        p = episode_paired(scores, j['windows'], a.base)
        j['episode_paired_by_split'] = {
            split: episode_paired({m: s[mask] for m, s in scores.items()},
                                  [w for w, keep in zip(j['windows'], mask) if keep], a.base)
            for split in ('train', 'heldout')
            for mask in [np.array([w['heldout'] == (split == 'heldout') for w in j['windows']])]}
        j['bootstrap'] = dict(unit='episode', replicates=N_BOOT, seed=0,
                              method='joint episode resampling, retain all within-episode windows')
    else:
        p = paired_table(scores, reg, a.base, np.random.default_rng(0))
    j.setdefault("paired_by_base", {})[a.base] = p
    json.dump(j, open(path, "w"), indent=0)
    head = ["모델 − " + a.base] + [NAMES[r] for r in REGIMES] + ["구간 평균"]
    print(DG.md_table(head, [[m] + [f"{p[m][k]['diff']:+.2f} [{p[m][k]['ci95'][0]:+.2f}, {p[m][k]['ci95'][1]:+.2f}]"
                                    for k in REGIMES + ("mean",)] for m in p]))


def episode_paired(scores, windows, base):
    """Paired cluster bootstrap; one multiplicity per episode shared by all its regimes/windows."""
    reg = np.array([w['regime'] for w in windows])
    eps = np.array([w['e'] for w in windows])
    unique = np.unique(eps[np.isin(reg, REGIMES)])
    out = {}
    for model, score in scores.items():
        if model == base:
            continue
        delta = score - scores[base]
        sums = np.array([[delta[(eps == e) & (reg == r)].sum() for r in REGIMES] for e in unique])
        counts = np.array([[((eps == e) & (reg == r)).sum() for r in REGIMES] for e in unique])
        rng, boot = np.random.default_rng(0), []
        while len(boot) < N_BOOT:
            ids = rng.integers(len(unique), size=len(unique))
            n = counts[ids].sum(0)
            if (n > 0).all():
                boot.append(sums[ids].sum(0) / n)
        boot = np.array(boot)
        point = sums.sum(0) / counts.sum(0)
        out[model] = {r: dict(diff=float(point[i]), ci95=np.percentile(boot[:, i], [2.5, 97.5]).tolist(),
                              episodes=int((counts[:, i] > 0).sum()), windows=int(counts[:, i].sum()))
                      for i, r in enumerate(REGIMES)}
        out[model]['mean'] = dict(diff=float(point.mean()), ci95=np.percentile(boot.mean(1), [2.5, 97.5]).tolist())
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["windows", "calib", "models", "paired"])
    p.add_argument("--work", default=D.WORK)
    p.add_argument("--cap", type=int, default=CAP)
    p.add_argument("--big", choices=["horizontal", "sustained"], default="horizontal")
    p.add_argument("--pump-max", type=float, default=np.inf, help="H7: pump only below this link-1 amplitude")
    p.add_argument("--windows", default=os.path.join(OUT, "calib31_windows.json"))
    p.add_argument("--calib-out", default="calib31_calib.json")
    p.add_argument("--sub", default=os.path.join(D.ROOT, ORIG))
    p.add_argument("--subs", nargs="+", default=list(MODELS))
    p.add_argument("--bg", choices=["median", "clean"], default="median")
    p.add_argument("--pseudo-all", action="store_true")
    p.add_argument("--out", default="calib31.json")
    p.add_argument("--base", default="submission_v8")
    p.add_argument("--provider", default="cuda")
    p.add_argument("--episode-bootstrap", action="store_true", help="paired: cluster windows by episode; retain split columns")
    a = p.parse_args(argv)
    {"windows": cmd_windows, "calib": cmd_calib, "models": cmd_models, "paired": cmd_paired}[a.cmd](a)


if __name__ == "__main__":
    main()
