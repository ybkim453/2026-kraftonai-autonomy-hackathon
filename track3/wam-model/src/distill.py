"""Distil the cl_ft2 act (StateHead w128 + Controller, 491,381 parameters) into a small StatePolicy
(StateHead w32 + SmallController w64).

    python src/distill.py train --out work/ckpt_ctrl_distill.pt
    python src/distill.py finetune --ckpt-policy work/ckpt_ctrl_distill_w40.pt --lr 1e-4 --out work/ckpt_ctrl_distill_w40_ft.pt
    python src/distill.py gate --ckpt-policy work/ckpt_ctrl_distill.pt
    python src/distill.py selffb --subs submission_v8 work/tmp_submission_v8d
Head: real ctx (train split, t in [31, T-2]) -> teacher head z (Huber).  Controller: teacher head outputs on real ctx
(+ N(0, sigma) on half the rows) and the inputs seen along 512-step rollouts in Cft (teacher, then the student twice,
DAgger) -> teacher controller output (Huber).
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import data as D
import model as M
import train as TR
from wam import package as PK
from wam import runner as RN

log = D.log
TEACHER = os.path.join(D.WORK, "ckpt_ctrl_cl_ft2.pt")
HEAD_HIDDEN, CTRL_W = 64, 64
STEPS = TR.CTRL_STEPS
SELFFB_IDS = [64, 238, 307, 395, 504, 710, 797, 834]


def root(p):
    return os.path.join(D.ROOT, p)


def ctx_rows(d: D.Data, pool):
    """(e, t) for every t in [31, T-2] of the pool's episodes."""
    es = np.concatenate([np.full(d.lengths[e] - TR.CT.DIAG_FRAMES, e) for e in pool])
    ts = np.concatenate([np.arange(TR.CT.DIAG_FRAMES - 1, d.lengths[e] - 1) for e in pool])
    return es, ts


def setup(a, dev):
    d = D.Data(a.work)
    d.latents_to_ram()
    teacher, tst = TR.load_policy(TEACHER, dev)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    layout, enc, _ = TR.load_encoder(root(tst["dynamics_ckpt"]), dev)
    e_all = TR.encode_all(d, enc, dev, np.arange(d.n_episodes))
    return d, teacher, tst, layout, e_all


def recording(ctrl, buf):
    def f(s, e):
        buf.append(s)
        return ctrl(s, e)
    return f


def rollout_inputs(ctrl, dyn, starts, push, sigma, n, rng, gen, dev, series=None):
    """Controller inputs along n 512-step Cft rollouts of `ctrl` (K2 guideline pushes).  Input noise i.i.d. N(0, sigma),
    or with `series` (head residual segments) the teacher's ctrl-cl --k2 mix: residual blocks for half the rows, i.i.d.
    for the other half."""
    buf = []
    b = starts.sample(n, dev)
    ev = TR.k2_events(push, n, rng, dev, (100, 140), (40, 100), STEPS)
    nz = None
    if series is not None:
        nz = TR.residual_noise(series, n, STEPS, rng, dev)
        iid = torch.randn(nz["up"].shape, generator=gen, device=dev) * torch.as_tensor(sigma, dtype=torch.float32, device=dev)
        blk = torch.rand(n, 1, 1, generator=gen, device=dev) < 0.5
        nz = {k: torch.where(blk, v, iid) for k, v in nz.items()}
    with torch.no_grad():
        TR.closed_loop_rollout(recording(ctrl, buf), dyn, b, STEPS, sigma, gen, noise=nz, events=ev)
    return torch.cat(buf)


def act_compare(teacher, student, d, e_all, layout, es, ts, dev):
    """Teacher and student actions on real ctx rows (chunks of 2048)."""
    ya, yb = [], []
    with torch.no_grad():
        for s in range(0, len(es), 2048):
            w, ac, e = layout.unpack(TR.ctx_batch(d, e_all, es[s:s + 2048], ts[s:s + 2048], dev, layout))[1:]
            ya.append(teacher(w, ac, e))
            yb.append(student(w, ac, e))
    return torch.cat(ya), torch.cat(yb)


def train(a):
    dev = torch.device(a.device)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    d, teacher, tst, layout, e_all = setup(a, dev)
    es_tr, ts_tr = ctx_rows(d, d.episodes("train"))
    lab, unl = d.heldout()
    es_h, ts_h = ctx_rows(d, np.concatenate([lab, unl]))
    hi = rng.choice(len(es_h), 8192, replace=False)
    es_h, ts_h = es_h[hi], ts_h[hi]
    student = M.StatePolicy(M.StateHead(w=a.head_w, c2=a.head_w, hidden=HEAD_HIDDEN), M.SmallController(w=CTRL_W)).to(dev)
    student.head.mu.copy_(teacher.head.mu)
    student.head.sigma.copy_(teacher.head.sigma)
    log(f"distill: student {M.n_params(student):,} params (head {M.n_params(student.head):,}, ctrl {M.n_params(student.ctrl):,}), "
        f"teacher {M.n_params(teacher):,}; train ctx rows {len(es_tr):,}, heldout eval rows {len(es_h):,}")

    head = student.head.train()
    opt = torch.optim.Adam(head.parameters(), lr=a.lr)
    t0 = time.time()
    for step in range(1, a.head_steps + 1):
        TR.cosine_lr(opt, step, a.head_steps, a.lr, a.lr * 1e-2)
        i = rng.integers(len(es_tr), size=a.batch)
        w, ac, e = layout.unpack(TR.ctx_batch(d, e_all, es_tr[i], ts_tr[i], dev, layout))[1:]
        with torch.no_grad():
            zt = teacher.head.z(w, ac, e)
        loss = F.huber_loss(head.z(w, ac, e), zt, delta=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 2000 == 0 or step == a.head_steps:
            head.eval()
            with torch.no_grad():
                zr = []
                for s in range(0, len(es_h), 2048):
                    w, ac, e = layout.unpack(TR.ctx_batch(d, e_all, es_h[s:s + 2048], ts_h[s:s + 2048], dev, layout))[1:]
                    zr.append(head.z(w, ac, e) - teacher.head.z(w, ac, e))
                zr = torch.cat(zr).pow(2).mean(0).sqrt()
            head.train()
            log(f"head step {step}/{a.head_steps} loss {loss.item():.5f} heldout z RMSE {zr.cpu().numpy().round(4).tolist()} "
                f"{TR.eta(t0, step, a.head_steps)}")
    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)

    dyn, _ = TR.load_dyn(root(tst["args"]["ckpt_dyn"]), dev)
    push = np.load(root(tst["args"]["push_table"]))["push"]
    sigma = tst["noise_sigma"]
    sig = torch.as_tensor(sigma, dtype=torch.float32, device=dev)
    tab = TR.StateTable(d)
    starts = TR.StartSampler(d, tab, d.state_pool("train"), rng, e_all)
    ctrl = student.ctrl.train()
    z64 = lambda n: torch.zeros(n, D.D_E, device=dev)
    pool_s = [rollout_inputs(teacher.ctrl, dyn, starts, push, sigma, a.n_roll, rng, gen, dev)]
    with torch.no_grad():
        pool_y = [teacher.ctrl(pool_s[0], z64(len(pool_s[0])))]
    log(f"teacher rollouts: {len(pool_s[0]):,} inputs, action mean |a| {pool_y[0].abs().mean().item():.3f} std {pool_y[0].std().item():.3f}")
    S, Y = pool_s[0], pool_y[0]
    opt = torch.optim.Adam(ctrl.parameters(), lr=a.lr)
    t0 = time.time()
    per = a.ctrl_steps // (a.dagger + 1)
    for step in range(1, a.ctrl_steps + 1):
        TR.cosine_lr(opt, step, a.ctrl_steps, a.lr, a.lr * 1e-2)
        if step > 1 and (step - 1) % per == 0 and len(pool_s) <= a.dagger:
            ctrl.eval()
            s_new = rollout_inputs(ctrl, dyn, starts, push, sigma, a.n_roll, rng, gen, dev)
            with torch.no_grad():
                pool_s.append(s_new)
                pool_y.append(teacher.ctrl(s_new, z64(len(s_new))))
            S, Y = torch.cat(pool_s), torch.cat(pool_y)
            ctrl.train()
            log(f"DAgger round {len(pool_s) - 1} at step {step}: +{len(s_new):,} student-rollout inputs")
        n = a.batch // 2
        i = rng.integers(len(es_tr), size=a.batch - n)
        w, ac, e = layout.unpack(TR.ctx_batch(d, e_all, es_tr[i], ts_tr[i], dev, layout))[1:]
        with torch.no_grad():
            s_ctx = teacher.head(w, ac, e)
            s_ctx = s_ctx + torch.randn(s_ctx.shape, generator=gen, device=dev) * sig * (torch.rand(len(s_ctx), 1, generator=gen, device=dev) < 0.5)
            y_ctx = teacher.ctrl(s_ctx, e)
        j = torch.from_numpy(rng.integers(len(S), size=n)).to(dev)
        s_in, y = torch.cat([s_ctx, S[j]]), torch.cat([y_ctx, Y[j]])
        loss = F.huber_loss(ctrl(s_in, None), y, delta=TR.HUBER_DELTA)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 1000 == 0 or step == a.ctrl_steps:
            ctrl.eval()
            ya, yb = act_compare(teacher, student, d, e_all, layout, es_h, ts_h, dev)
            ctrl.train()
            log(f"ctrl step {step}/{a.ctrl_steps} loss {loss.item():.5f} heldout real ctx: MAE {(ya - yb).abs().mean().item():.4f} "
                f"sign agree {(torch.sign(ya) == torch.sign(yb)).float().mean().item():.4f} {TR.eta(t0, step, a.ctrl_steps)}")
    student.eval()
    torch.save(dict(kind="distill", policy=student.cpu().state_dict(), head_width=a.head_w, head_c2=a.head_w,
                    head_hidden=HEAD_HIDDEN, ctrl_width=CTRL_W, teacher=TEACHER, args=vars(a)), a.out)
    log("saved", a.out)


def finetune(a):
    """End-to-end fine-tune of a distilled student: Huber(student act(ctx), teacher act(ctx)) on real train ctx
    + 0.2 x head z regression + controller-only term on Cft rollout inputs (teacher, then the starting student),
    rollout noise = residual blocks 50 % + i.i.d. 50 %."""
    dev = torch.device(a.device)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    d, teacher, tst, layout, e_all = setup(a, dev)
    sp = torch.load(a.ckpt_policy, map_location="cpu", weights_only=False)
    student = load_student(a.ckpt_policy, dev)
    es_tr, ts_tr = ctx_rows(d, d.episodes("train"))
    lab, unl = d.heldout()
    held = np.concatenate([lab, unl])
    es_h, ts_h = ctx_rows(d, held)
    hi = rng.choice(len(es_h), 8192, replace=False)
    es_h, ts_h = es_h[hi], ts_h[hi]
    dyn, _ = TR.load_dyn(root(tst["args"]["ckpt_dyn"]), dev)
    push = np.load(root(tst["args"]["push_table"]))["push"]
    sigma = tst["noise_sigma"]
    tab = TR.StateTable(d)
    series = TR.head_residual_segments(d, tab, e_all, teacher.head, layout, dev, held[tab.leg_flag[held] == 0])
    starts = TR.StartSampler(d, tab, d.state_pool("train"), rng, e_all)
    z64 = lambda n: torch.zeros(n, D.D_E, device=dev)
    S = torch.cat([rollout_inputs(teacher.ctrl, dyn, starts, push, sigma, a.n_roll, rng, gen, dev, series),
                   rollout_inputs(student.ctrl, dyn, starts, push, sigma, a.n_roll, rng, gen, dev, series)])
    with torch.no_grad():
        Y = teacher.ctrl(S, z64(len(S)))
    ya, yb = act_compare(teacher, student, d, e_all, layout, es_h, ts_h, dev)
    log(f"finetune from {a.ckpt_policy}: {M.n_params(student):,} params; rollout inputs {len(S):,} (teacher + student); "
        f"step 0 heldout real ctx MAE {(ya - yb).abs().mean().item():.4f} sign agree {(torch.sign(ya) == torch.sign(yb)).float().mean().item():.4f}")
    student.train()
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        TR.cosine_lr(opt, step, a.steps, a.lr, a.lr * 0.1)
        n = a.batch // 2
        i = rng.integers(len(es_tr), size=a.batch - n)
        w, ac, e = layout.unpack(TR.ctx_batch(d, e_all, es_tr[i], ts_tr[i], dev, layout))[1:]
        with torch.no_grad():
            zt = teacher.head.z(w, ac, e)
            yt = teacher.ctrl(zt * teacher.head.sigma + teacher.head.mu, e)
        z = student.head.z(w, ac, e)
        l_act = F.huber_loss(student.ctrl(z * student.head.sigma + student.head.mu, e), yt, delta=TR.HUBER_DELTA)
        l_head = F.huber_loss(z, zt, delta=1.0)
        j = torch.from_numpy(rng.integers(len(S), size=n)).to(dev)
        l_ctrl = F.huber_loss(student.ctrl(S[j], None), Y[j], delta=TR.HUBER_DELTA)
        loss = l_act + a.lam_head * l_head + l_ctrl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 1000 == 0 or step == a.steps:
            student.eval()
            ya, yb = act_compare(teacher, student, d, e_all, layout, es_h, ts_h, dev)
            student.train()
            log(f"ft step {step}/{a.steps} act {l_act.item():.5f} head {l_head.item():.5f} ctrl {l_ctrl.item():.5f} "
                f"heldout real ctx: MAE {(ya - yb).abs().mean().item():.4f} sign agree {(torch.sign(ya) == torch.sign(yb)).float().mean().item():.4f} "
                f"{TR.eta(t0, step, a.steps)}")
    student.eval()
    torch.save(dict(sp, policy=student.cpu().state_dict(), init=a.ckpt_policy, args=vars(a)), a.out)
    log("saved", a.out)


def load_student(path, dev):
    sp = torch.load(path, map_location="cpu", weights_only=False)
    pol = M.StatePolicy(M.StateHead(w=sp["head_width"], c2=sp["head_c2"], hidden=sp["head_hidden"]),
                        M.SmallController(w=sp["ctrl_width"]))
    pol.load_state_dict(sp["policy"])
    return pol.to(dev).eval()


def gate(a):
    """(i) heldout real ctx MAE / sign agreement; (iii) K2 D2' on C2ft, seeds 0-2, fixed selection set, paired CIs."""
    dev = torch.device(a.device)
    d, teacher, tst, layout, e_all = setup(a, dev)
    student = load_student(a.ckpt_policy, dev)
    lab, unl = d.heldout()
    held = np.concatenate([lab, unl])
    es, ts = ctx_rows(d, held)
    ya, yb = act_compare(teacher, student, d, e_all, layout, es, ts, dev)
    mae, sgn = (ya - yb).abs().mean().item(), (torch.sign(ya) == torch.sign(yb)).float().mean().item()
    log(f"(i) heldout {len(held)} episodes, {len(es):,} real ctx rows: student-teacher MAE {mae:.4f}, sign agreement {sgn:.4f}; "
        f"teacher std {ya.std().item():.4f}, student std {yb.std().item():.4f} -> {'PASS' if mae <= 0.1 and sgn >= 0.95 else 'FAIL'}")

    dyn2, _ = TR.load_dyn(root(tst["args"]["ckpt_dyn2"]), dev)
    push = np.load(root(tst["args"]["push_table"]))["push"]
    tab = TR.StateTable(d)
    sel, kinds = TR.selection_set(d, tab, e_all, dev)
    es_sel = np.asarray(sel["es"])
    held = held[tab.leg_flag[held] == 0]
    ser = {k: TR.head_residual_segments(d, tab, e_all, p.head, layout, dev, held) for k, p in (("teacher", teacher), ("student", student))}
    u = {"teacher": TR.d2p_k2(teacher.ctrl, dyn2, sel, kinds, push, ser["teacher"]),
         "student": TR.d2p_k2(student.ctrl, dyn2, sel, kinds, push, ser["student"]),
         "student (teacher residuals)": TR.d2p_k2(student.ctrl, dyn2, sel, kinds, push, ser["teacher"])}
    for k, (uu, ns, na, nk) in u.items():
        log(f"(iii) K2 D2'(C2ft) {k}: {TR.k2_summary(uu, kinds, es_sel)} push scheduled {ns} applied {na} boundary-skipped {nk}")
    up = kinds == "upright"
    ok = True
    for k in ("student", "student (teacher residuals)"):
        pu = TR.paired_ci(u[k][0], u["teacher"][0], es_sel, up)
        pa = TR.paired_ci(u[k][0], u["teacher"][0], es_sel, np.ones_like(up))
        bc = TR.balanced_ci(u[k][0], u["teacher"][0], kinds, es_sel)
        log(f"(iii) {k} - teacher: upright paired {pu['diff']:+.2f} [{pu['lo']:+.2f}, {pu['hi']:+.2f}] n_ep {pu['n_ep']}; "
            f"all paired {pa['diff']:+.2f} [{pa['lo']:+.2f}, {pa['hi']:+.2f}]; balanced {bc['diff']:+.2f} bootstrap [{bc['lo']:+.2f}, {bc['hi']:+.2f}]")
        if k == "student":
            ok = bc["lo"] > -2 and pu["lo"] > -2
    log(f"(iii) gate (student own-head residuals: balanced and upright CI lower > -2) -> {'PASS' if ok else 'FAIL'}")


def selffb(a):
    """Self-feedback test: ctx from frames 0-31, then 300 steps of act -> observe(true frame, own action)."""
    std = {}
    for path in a.subs:
        sub = RN.Submission(path, provider="CUDAExecutionProvider")
        out = []
        for e in SELFFB_IDS:
            f, act = PK.load_episode(os.path.join(D.KIT, "dataset"), e)
            c = sub.encode_context(f[None, :32], act[None, :31])
            acts = []
            for t in range(32, min(len(f), 32 + 300)):
                u = float(np.clip(sub.act(c)[0], -1, 1))
                acts.append(u)
                c = sub.observe(c, f[None, t], np.array([u], np.float32))
            acts = np.array(acts)
            out.append(acts)
            print(f"{path} ep{e}: mean {acts.mean():+.3f} std {acts.std():.3f} |u|>0.99 frac {(np.abs(acts) > 0.99).mean():.2f} "
                  f"last10 std {acts[-10:].std():.3f} last50 std {acts[-50:].std():.3f}")
        std[path] = np.array([x.std() for x in out])
        print(f"{path}: mean per-episode std {std[path].mean():.4f}, min {std[path].min():.4f}")
    t, s = std[a.subs[0]], std[a.subs[1]]
    print(f"(ii) {a.subs[1]} / {a.subs[0]} mean std ratio {s.mean() / t.mean():.3f} (per-episode min ratio {(s / t).min():.3f}) "
          f"-> {'PASS' if s.mean() >= 0.7 * t.mean() else 'FAIL'}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "finetune", "gate", "selffb"])
    ap.add_argument("--work", default=D.WORK)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--head-w", type=int, default=32)
    ap.add_argument("--head-steps", type=int, default=20000)
    ap.add_argument("--ctrl-steps", type=int, default=15000)
    ap.add_argument("--dagger", type=int, default=2)
    ap.add_argument("--n-roll", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lam-head", type=float, default=0.2)
    ap.add_argument("--out", default=os.path.join(D.WORK, "ckpt_ctrl_distill.pt"))
    ap.add_argument("--ckpt-policy")
    ap.add_argument("--subs", nargs=2)
    a = ap.parse_args(argv)
    return {"train": train, "finetune": finetune, "gate": gate, "selffb": selffb}[a.cmd](a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
