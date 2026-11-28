"""Local evaluation of a submission directory.

    python src/evaluate.py pred   --sub submission [--provider cpu|cuda] [--episodes heldout_labelled|heldout_unlabelled] [--actions true|pseudo]
    python src/evaluate.py oracle --stem-dir work/stem_export_retrained
    python src/evaluate.py ctrl   --sub submission [--d2] [--d4 --ckpt ... --ckpt-policy ...]
                                  [--d2p --ckpt-policy ... --ckpt-dyn <C2> [--ckpt-dyn-c <C>] --push-table work/push_table.npz]
    python src/evaluate.py bench  --sub submission --provider cuda
    python src/evaluate.py ctxcheck --sub submission --ckpt ... --ckpt-policy ... --stem ...
    python src/evaluate.py rollout-compare --sub submission --ckpt ... --ckpt-policy ... --stem ...
    python src/evaluate.py econsist --sub submission
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time

import numpy as np
import torch

import data as D
import graphs as GR
import model as M
import scoring as SC
import train as TR
from wam import contract as CT
from wam import runner as RN
from wam import runtime as RT

log = D.log
L = SC.L
T0 = CT.DIAG_FRAMES            # 32: first predicted frame index


def ref_stem(provider):
    return RN.open_stem(os.path.join(D.KIT, "stem"), provider=provider)


def eval_pool(d: D.Data, which: str):
    lab, unl = d.heldout()
    return lab if which == "heldout_labelled" else unl


def episode_inputs(d: D.Data, e: int, pseudo: bool = False):
    a = d.ep_actions(e, pseudo=pseudo)
    return (d.ep_frames(e, 0, T0), a[:CT.DIAG_ACTIONS].astype(np.float32),
            a[CT.DIAG_ACTIONS:CT.DIAG_ACTIONS + L].astype(np.float32), d.ep_frames(e, T0, T0 + L))


def score_set(d: D.Data, pool, preds, ref, sub=None) -> dict:
    """preds: (B, L, R, R, 3) uint8.  Returns per-episode s_pred, copy-last and (if sub) oracle."""
    rows = []
    for i, e in enumerate(pool):
        bg = np.asarray(d.backgrounds[e])
        gt = d.ep_frames(e, T0, T0 + L)
        r = SC.score_frames(preds[i], gt, bg)
        cl = SC.score_frames(SC.copy_last(ref, d.ep_frames(e, T0 - 1, T0)[0]), gt, bg)
        row = dict(id=int(d.ids[e]), s_pred=r["s_pred"], T=r["T"], copy_last=cl["s_pred"], errors=r["errors"])
        if sub is not None:
            row["oracle"] = SC.score_frames(SC.oracle(sub, gt), gt, bg)["s_pred"]
        rows.append(row)
    return rows


def summarize(rows, tag=""):
    s = np.array([r["s_pred"] for r in rows])
    cl = np.array([r["copy_last"] for r in rows])
    msg = f"{tag} metric={SC.METRIC} n {len(rows)} S_pred {s.mean():.2f} copy-last {cl.mean():.2f} ratio {s.mean() / cl.mean():.3f} (>=1.15 needed)"
    if "oracle" in rows[0]:
        msg += f" oracle {np.mean([r['oracle'] for r in rows]):.2f}"
    log(msg)
    log("  per-episode s_pred:", [round(r["s_pred"], 1) for r in rows])
    log("  per-episode T:", [r["T"] for r in rows])
    log("  mean e_t:", np.mean([r["errors"] for r in rows], axis=0).round(3).tolist())
    return msg


def cmd_pred(a):
    d = D.Data(a.work)
    pool = eval_pool(d, a.episodes)
    sub = RN.Submission(a.sub, provider=a.provider)
    ref = ref_stem(a.provider)
    ins = [episode_inputs(d, e, pseudo=(a.actions == "pseudo")) for e in pool]
    ctxf, ctxa, futa, _ = (np.stack(x) for x in zip(*ins))
    preds = RN.rollout_prediction(sub, ctxf, ctxa, futa, seed_base=0, n_seeds=1)[0]
    rows = score_set(d, pool, preds, ref, sub)
    summarize(rows, f"[pred {a.episodes} actions={a.actions}]")


def cmd_oracle(a):
    d = D.Data(a.work)
    pool = eval_pool(d, "heldout_labelled")
    sub = RN.open_stem(a.stem_dir, provider=a.provider)
    ref = ref_stem(a.provider)
    rows = []
    for e in pool:
        bg = np.asarray(d.backgrounds[e])
        gt = d.ep_frames(e, T0, T0 + L)
        rows.append(dict(id=int(d.ids[e]), oracle=SC.score_frames(SC.oracle(sub, gt), gt, bg)["s_pred"],
                         copy_last=SC.score_frames(SC.copy_last(ref, d.ep_frames(e, T0 - 1, T0)[0]), gt, bg)["s_pred"]))
    o, c = np.mean([r["oracle"] for r in rows]), np.mean([r["copy_last"] for r in rows])
    log(f"[oracle {a.stem_dir}] metric={SC.METRIC} reconstruction baseline {o:.2f}  copy-last(reference stem) {c:.2f}")
    log("  per-episode oracle:", [round(r["oracle"], 1) for r in rows])


# -- 3-2 proxies ------------------------------------------------------------------------------


def cmd_ctrl(a):
    d = D.Data(a.work)
    pool = eval_pool(d, "heldout_labelled")
    sub = RN.Submission(a.sub, provider=a.provider)
    exp = TR.expert_flags(d, a.work, pool)
    err, early, sat, is_exp = [], [], [], []
    for e, x in zip(pool, exp):
        T = d.lengths[e]
        acts = d.ep_actions(e)
        ctx = sub.encode_context(d.ep_frames(e, 0, T0)[None], acts[None, :CT.DIAG_ACTIONS])
        n = T - 1                                                       # D1 over every t >= 31 with a target a_t
        grids = sub.visual_encode(d.ep_frames(e, T0, n + 1))
        for t in range(CT.DIAG_ACTIONS, n):
            p = float(sub.act(ctx)[0])
            err.append(abs(p - acts[t])), early.append(t < CT.DIAG_ACTIONS + 20), sat.append(abs(acts[t]) > 0.9)
            is_exp.append(x)
            ctx = sub.run("observe", ctx=ctx, grid=grids[t - CT.DIAG_ACTIONS][None], action_prev=acts[t:t + 1])["ctx_next"]
    err, early, sat, is_exp = map(np.array, (err, early, sat, is_exp))
    log(f"[ctrl D1 all 20] MAE all {err.mean():.4f} first20 {err[early].mean():.4f} later {err[~early].mean():.4f} "
        f"saturated {err[sat].mean():.4f} (n {len(err)})")
    e2, y2, s2 = err[is_exp], early[is_exp], sat[is_exp]
    log(f"[ctrl D1 expert subset, {int(exp.sum())} episodes] MAE all {e2.mean():.4f} first20 {e2[y2].mean():.4f} "
        f"later {e2[~y2].mean():.4f} saturated {e2[s2].mean():.4f} (n {len(e2)})")
    if a.d2:
        r_thresh = json.load(open(os.path.join(a.work, "analysis.json")))["r_thresh"]
        up, sat_frac, flips = [], [], []
        for e in pool[:a.d2_episodes]:
            acts = d.ep_actions(e)
            bg = np.asarray(d.backgrounds[e])
            rail = SC.rail_row(bg)
            ctx = sub.encode_context(d.ep_frames(e, 0, T0)[None], acts[None, :CT.DIAG_ACTIONS])
            seq, rows = [], []
            for t in range(512):
                act = sub.act(ctx)
                z = sub.run("predict_step", z=CT.initial_latent(0, 1, 1), level=np.zeros(1, np.float32),
                            step=np.ones(1, np.float32), actions=act[:, None], ctx=ctx)["z_next"]
                fr = CT.quantize(sub.run("visual_decode", z_final=z)["frames"][0, 0].transpose(1, 2, 0))
                rows.append(SC.rail_ratio(SC.object_mask(fr, bg), rail))
                ctx = sub.run("observe", ctx=ctx, grid=z[:, 0], action_prev=act)["ctx_next"]
                seq.append(float(act[0]))
            seq = np.array(seq)
            up.append(float(SC.upright_proxy(rows, r_thresh).mean()))
            sat_frac.append(float((np.abs(seq) > 0.99).mean()))
            flips.append(float((np.sign(seq[1:]) != np.sign(seq[:-1])).mean()))
        log(f"[ctrl D2/D3 diagnostic, self world model] S_ctrl proxy = 100 x mean u_t (r_t > {r_thresh:.3f}, 5 consecutive) "
            f"{np.round(100 * np.array(up), 1).tolist()} "
            f"saturation {np.round(sat_frac, 3).tolist()} sign-flip rate {np.round(flips, 3).tolist()}")


    if a.d4:
        cmd_d4(a)
    if a.d2p:
        cmd_d2p(a)


def cmd_d4(a):
    """Design §5 D4: StateHead vs labels on the heldout 60 (t >= 31, valid): RMSE per component (angles recovered by
    atan2, wrapped), angular velocity against the raw and the 5-point centred moving-average labels, bias and the
    lag-1 autocorrelation of the residual series within episodes."""
    d = D.Data(a.work)
    dev = torch.device(a.device)
    layout, enc, _ = TR.load_encoder(a.ckpt, dev)
    pol, ps = TR.load_policy(a.ckpt_policy, dev)
    head = pol.head.eval()
    tab = TR.StateTable(d)
    lab, unl = d.heldout()
    held = np.concatenate([lab, unl])
    held = held[tab.leg_flag[held] == 0]
    e_all = TR.encode_all(d, enc, dev, held)
    res, res_s, lag = [], [], []
    for e in held:
        lo, T = d.offsets[e], d.lengths[e]
        ts = np.flatnonzero(tab.valid[lo + T0 - 1:lo + T]) + T0 - 1
        if len(ts) == 0:
            continue
        p = []
        for s0 in range(0, len(ts), 1024):
            ctx = TR.ctx_batch(d, e_all, np.full(len(ts[s0:s0 + 1024]), e), ts[s0:s0 + 1024], dev, layout)
            with torch.no_grad():
                p.append(head(*layout.unpack(ctx)[1:]).float().cpu().numpy())
        p = np.concatenate(p)
        tgt = tab.s10(d, lo + ts, np.full(len(ts), e))
        r = p - tgt
        r[:, 2] = SC_wrap(np.arctan2(p[:, 2], p[:, 3]) - np.arctan2(tgt[:, 2], tgt[:, 3]))
        r[:, 5] = SC_wrap(np.arctan2(p[:, 5], p[:, 6]) - np.arctan2(tgt[:, 5], tgt[:, 6]))
        w_full = tab.v[lo:lo + T, 1:]
        sm = np.stack([np.convolve(np.pad(w_full[:, k], 2, mode="edge"), np.ones(5) / 5, mode="valid") for k in range(2)], 1)
        rs = r.copy()
        rs[:, 4] = p[:, 4] - sm[ts, 0]
        rs[:, 7] = p[:, 7] - sm[ts, 1]
        res.append(r), res_s.append(rs)
        consec = np.flatnonzero(np.diff(ts) == 1)
        lag.append(np.stack([r[consec], r[consec + 1]], 0))
    r, rs = np.concatenate(res), np.concatenate(res_s)
    lag = np.concatenate(lag, axis=1)
    rmse = np.sqrt((r ** 2).mean(0))
    rmse_s = np.sqrt((rs ** 2).mean(0))
    bias = r.mean(0)
    ac1 = np.array([np.corrcoef(lag[0, :, k], lag[1, :, k])[0, 1] for k in range(10)])
    names = ["x", "vx", "th1", "sin/cos1", "w1", "th2", "sin/cos2", "w2", "L1", "L2"]
    log(f"[D4 heldout {len(held)} episodes, n {len(r)}] policy {a.ckpt_policy}")
    log("  component      RMSE     RMSE(smooth w)  bias      lag1-ac")
    for k, nme in enumerate(names):
        log(f"  {nme:10s} {rmse[k]:9.4f} {rmse_s[k]:12.4f} {bias[k]:+9.4f} {ac1[k]:9.3f}")
    gate = rmse[2] < 0.08 and rmse[5] < 0.08 and rmse_s[4] < 0.5 and rmse_s[7] < 0.5 and rmse[0] < 0.1
    log(f"  gate (th < 0.08 rad, w(smooth) < 0.5 rad/s, x < 0.1 D): {'PASS' if gate else 'FAIL'}")


def SC_wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def cmd_d2p(a):
    """Design §5 D2': closed loop in the state simulator C2 (seed 1, not used for policy training) on the fixed
    selection set; C (training) numbers for reference when --ckpt-dyn-c is given."""
    d = D.Data(a.work)
    dev = torch.device(a.device)
    layout, enc, _ = TR.load_encoder(a.ckpt, dev)
    pol, ps = TR.load_policy(a.ckpt_policy, dev)
    ctrl = pol.ctrl.eval()
    tab = TR.StateTable(d)
    e_all = TR.encode_all(d, enc, dev, np.arange(d.n_episodes))
    sel, kinds = TR.selection_set(d, tab, e_all, dev)
    push = np.load(a.push_table)["push"] if a.push_table else np.zeros((0, 3), np.float32)
    sigma = ps["noise_sigma"]
    for tag, path in (("C2", a.ckpt_dyn), ("C", a.ckpt_dyn_c)):
        if path is None:
            continue
        dyn, ds = TR.load_dyn(path, dev)
        r = TR.d2p_eval(ctrl, dyn, sel, kinds, sigma, push, seed=0)
        log(f"[D2' {tag} {os.path.basename(path)} (H_ok {ds.get('h_ok')})] policy {os.path.basename(a.ckpt_policy)} step {ps.get('step')}: {TR.fmt_d2p(r)}")
        log(f"  cells: " + ", ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))


# -- timing ----------------------------------------------------------------------------------


def gpu_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split("\n")
    idx = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    return int(out[idx].strip())


class MemPoll(threading.Thread):
    """Peak of nvidia-smi memory.used minus the baseline before the sessions opened (design 6; on a shared GPU
    other processes' fluctuations are included -- this pid is not visible to nvidia-smi inside a PID namespace)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.base = gpu_used_mib()
        self.peak, self.stop = 0, False

    def run(self):
        while not self.stop:
            self.peak = max(self.peak, gpu_used_mib() - self.base)
            time.sleep(0.05)


def cmd_bench(a):
    d = D.Data(a.work)
    pool = eval_pool(d, "heldout_labelled")
    poll = MemPoll()
    poll.start()
    sub = RN.Submission(a.sub, provider=a.provider)
    for i, e in enumerate(pool[:5]):                                    # 1 warm-up + 4 measured episodes
        if i == 1:
            sub.reset_stats()
        cf, ca, fa, _ = episode_inputs(d, e)
        RN.rollout_prediction(sub, cf[None], ca[None], fa[None])
    st = sub.stats
    K = sub.manifest.chunk_size
    n_blocks = len(st["update"].times)
    ps = np.array(st["predict_step"].times).reshape(n_blocks, -1).sum(1)
    block = (ps + np.array(st["visual_decode"].times) + np.array(st["update"].times)) / K * 1e3
    log(f"[bench {a.provider}] 3-1 frame generation ms: p95 {np.percentile(block, 95):.2f} mean {block.mean():.2f} "
        f"(n {len(block)} blocks); encode p95 {np.percentile(np.array(st['encode'].times) * 1e3, 95):.2f} ms")
    sub.reset_stats()
    steps = []
    for i, e in enumerate(pool[5:8]):                                   # 8 warm-up steps + 2 x 512 steps
        acts = d.ep_actions(e)
        ctx = sub.encode_context(d.ep_frames(e, 0, T0)[None], acts[None, :CT.DIAG_ACTIONS])
        n = 8 if i == 0 else 512
        avail = d.lengths[e] - T0
        frames = d.ep_frames(e, T0, T0 + min(n, avail))[np.arange(n) % avail]     # GT frames; cycled when T < 32 + n
        if n > avail:
            log(f"  bench 3-2: episode {int(d.ids[e])} has {avail} frames after the diagnostic segment; cycling to {n} steps (timing only)")
        for t in range(n):
            t0 = time.perf_counter()
            act = sub.act(ctx)
            ctx = sub.observe(ctx, frames[t:t + 1], act)
            if i > 0:
                steps.append((time.perf_counter() - t0) * 1e3)
    steps = np.array(steps)
    log(f"[bench {a.provider}] 3-2 control step ms (visual_encode+observe+act): p95 {np.percentile(steps, 95):.2f} "
        f"mean {steps.mean():.2f} (n {len(steps)})")
    poll.stop = True
    poll.join()
    import onnxruntime as ort
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.split("\n")[0]
    log(f"[bench] GPU {gpu}, ORT {ort.__version__}, peak GPU memory.used above baseline {poll.peak} MiB (baseline {poll.base} MiB, nvidia-smi polling 50 ms)")
    log("  per-graph p95 ms:", {k: round(v["p95_ms"], 2) for k, v in sub.timing().items()})


# -- ctx semantics -------------------------------------------------------------------------------


def cmd_ctxcheck(a):
    d = D.Data(a.work)
    e = eval_pool(d, "heldout_labelled")[0]
    sub = RN.Submission(a.sub, provider=a.provider)
    b = GR.build(a.ckpt, a.ckpt_policy, a.stem)
    lay = b["layout"]
    frames, acts = d.ep_frames(e, 0, T0 + 8), d.ep_actions(e)[:CT.DIAG_ACTIONS + 8]
    grids = sub.visual_encode(frames)                                   # (40, C, g, g)
    ctx = sub.run("encode", grids=grids[None, :T0], actions=acts[None, :CT.DIAG_ACTIONS])["ctx"]
    an, win, ac, ev = (x.numpy() for x in lay.unpack(torch.from_numpy(ctx)))
    ok = True

    def check(name, cond, val):
        nonlocal ok
        ok &= bool(cond)
        log(f"  {'PASS' if cond else 'FAIL'} {name} ({val:.2e})")
    check("encode: anchor == grids[31]", np.abs(an[0] - grids[31]).max() <= 1e-6, np.abs(an[0] - grids[31]).max())
    check("encode: window == grids[24..31]", np.abs(win[0] - grids[24:32]).max() <= 1e-6, np.abs(win[0] - grids[24:32]).max())
    check("encode: acts == actions[24..30]", np.abs(ac[0] - acts[24:31]).max() <= 1e-6, np.abs(ac[0] - acts[24:31]).max())
    z = grids[32][None, None]
    up = sub.run("update", ctx=ctx, z_final=z, actions=acts[None, 31:32])["ctx_next"]
    ob = sub.run("observe", ctx=ctx, grid=grids[32][None], action_prev=acts[31:32])["ctx_next"]
    with torch.no_grad():
        up_t = b["graphs"]["update"](torch.from_numpy(ctx), torch.from_numpy(z), torch.from_numpy(acts[None, 31:32])).numpy()
    check("update == torch update", np.abs(up - up_t).max() <= 1e-6, np.abs(up - up_t).max())
    check("update == observe (same inputs)", np.abs(up - ob).max() <= 1e-6, np.abs(up - ob).max())
    an2, win2, ac2, ev2 = (x.numpy() for x in lay.unpack(torch.from_numpy(up)))
    check("update: anchor, e unchanged", max(np.abs(an2 - an).max(), np.abs(ev2 - ev).max()) <= 1e-6,
          max(np.abs(an2 - an).max(), np.abs(ev2 - ev).max()))
    check("update: window shift+append", np.abs(win2[0] - grids[25:33]).max() <= 1e-6, np.abs(win2[0] - grids[25:33]).max())
    check("update: acts shift+append", np.abs(ac2[0] - acts[25:32]).max() <= 1e-6, np.abs(ac2[0] - acts[25:32]).max())
    c = ctx
    for k in range(1, 8):                                               # GT latents: encode -> update x k vs direct pack at t = 31 + k
        c = sub.run("update", ctx=c, z_final=grids[31 + k][None, None], actions=acts[None, 31 + k - 1:31 + k])["ctx_next"]
    t = 31 + 7
    direct = lay.pack(torch.from_numpy(grids[31][None]), torch.from_numpy(grids[t - 7:t + 1][None]),
                      torch.from_numpy(acts[t - 7:t][None]), torch.from_numpy(ev)).numpy()
    check("encode->update x7 == direct pack at t=38", np.abs(c - direct).max() <= 1e-6, np.abs(c - direct).max())
    fed = []
    orig = sub.run

    def spy(name, **kw):
        if name == "predict_step":
            fed.append(float(kw["actions"][0, 0]))
        return orig(name, **kw)
    sub.run = spy
    fut = d.ep_actions(e)[CT.DIAG_ACTIONS:CT.DIAG_ACTIONS + L]
    sub.predict(ctx, fut[None], CT.seed_bundle(0, L, 1)[0])
    check("runner predict(): block b action == a[31+b]", np.abs(np.array(fed) - fut).max() <= 1e-7, np.abs(np.array(fed) - fut).max())
    log("[ctxcheck]", "ALL PASS" if ok else "FAILURES")
    return 0 if ok else 1


def torch_rollout(b, frames_ctx, acts_ctx, fut):
    """Torch reference of runner.predict for K=N=1: encode -> L x [predict_step -> decode -> update]."""
    stem, g = b["stem"], b["graphs"]
    with torch.no_grad():
        x = torch.from_numpy(frames_ctx).permute(0, 3, 1, 2).float() / 255.0
        grids = stem.encoder(x)[None]
        ctx = g["encode"](grids, torch.from_numpy(acts_ctx)[None])
        out = []
        for t in range(len(fut)):
            a = torch.tensor([[fut[t]]])
            z = g["predict_step"](None, None, None, a, ctx)
            out.append(CT.quantize(stem.decoder(z[:, 0]).permute(0, 2, 3, 1).numpy()[0]))
            ctx = g["update"](ctx, z, a)
    return np.stack(out), ctx.numpy()


def cmd_rollout_compare(a):
    d = D.Data(a.work)
    pool = eval_pool(d, "heldout_labelled")
    b = GR.build(a.ckpt, a.ckpt_policy, a.stem)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    subs = {p: RN.Submission(a.sub, provider=p) for p in a.providers}
    res = {p: dict(u8=[], ctx=[], ds=[]) for p in a.providers}
    for e in pool:
        cf, ca, fa, gt = episode_inputs(d, e)
        bg = np.asarray(d.backgrounds[e])
        ref_fr, ref_ctx = torch_rollout(b, cf, ca, fa)
        s_ref = SC.score_frames(ref_fr, gt, bg)["s_pred"]
        for p, sub in subs.items():
            ctx0 = sub.encode_context(cf[None], ca[None])
            pred, ctx1 = sub.predict(ctx0, fa[None], CT.seed_bundle(0, L, 1)[0])
            res[p]["u8"].append(int(np.abs(pred[0].astype(int) - ref_fr.astype(int)).max()))
            res[p]["ctx"].append(float(np.abs(ctx1 - ref_ctx).max()))
            res[p]["ds"].append(abs(SC.score_frames(pred[0], gt, bg)["s_pred"] - s_ref))
    ok = True
    for p, r in res.items():
        passed = max(r["u8"]) <= 2 and max(r["ctx"]) <= 1e-3 and max(r["ds"]) <= 0.1
        ok &= passed
        log(f"[rollout-compare {p}] uint8 max diff {max(r['u8'])} (<=2), final ctx max abs diff {max(r['ctx']):.2e} (<=1e-3), "
            f"max |ds_pred| {max(r['ds']):.3f} (<=0.1) over {len(pool)} episodes -> {'PASS' if passed else 'FAIL'}")
    return 0 if ok else 1


def cmd_econsist(a):
    d = D.Data(a.work)
    pool = eval_pool(d, "heldout_labelled")
    sub = RN.Submission(a.sub, provider=a.provider)
    lay = M.CtxLayout()
    es = []
    for e in pool:
        acts = d.ep_actions(e)
        starts = list(range(0, d.lengths[e] - T0, a.stride))[:a.max_windows]
        rows = []
        for s in starts:
            ctx = sub.encode_context(d.ep_frames(e, s, s + T0)[None], acts[None, s:s + CT.DIAG_ACTIONS])
            rows.append(lay.unpack(torch.from_numpy(ctx))[3].numpy()[0])
        es.append(np.stack(rows))
    within = np.mean([r.var(axis=0).mean() for r in es])
    between = np.stack([r.mean(axis=0) for r in es]).var(axis=0).mean()
    log(f"[econsist] within-episode var {within:.4e} / between-episode var {between:.4e} = ratio {within / between:.3f} "
        f"(<<1 suggests e carries episode-fixed traits)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pred", "oracle", "ctrl", "bench", "ctxcheck", "rollout-compare", "econsist"])
    ap.add_argument("--work", default=D.WORK)
    ap.add_argument("--sub", default=os.path.join(D.ROOT, "submission"))
    ap.add_argument("--provider", default="cpu")
    ap.add_argument("--providers", nargs="*", default=["cpu"])
    ap.add_argument("--episodes", default="heldout_labelled", choices=["heldout_labelled", "heldout_unlabelled"])
    ap.add_argument("--actions", default="true", choices=["true", "pseudo"])
    ap.add_argument("--stem-dir", default=None)
    ap.add_argument("--stem", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--ckpt-policy", default=None)
    ap.add_argument("--d2", action="store_true")
    ap.add_argument("--d4", action="store_true")
    ap.add_argument("--d2p", action="store_true")
    ap.add_argument("--ckpt-dyn", default=None, help="C2 (D2')")
    ap.add_argument("--ckpt-dyn-c", default=None, help="C, reference (D2')")
    ap.add_argument("--push-table", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--d2-episodes", type=int, default=4)
    ap.add_argument("--stride", type=int, default=64)
    ap.add_argument("--max-windows", type=int, default=6)
    a = ap.parse_args(argv)
    return {"pred": cmd_pred, "oracle": cmd_oracle, "ctrl": cmd_ctrl, "bench": cmd_bench, "ctxcheck": cmd_ctxcheck,
            "rollout-compare": cmd_rollout_compare, "econsist": cmd_econsist}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main() or 0)
