"""TinyPolicy act (Linear(55 -> 1) -> tanh), behaviour cloning on the true-action S103 train episodes.

    python src/tiny.py train --out work/ckpt_ctrl_tiny.pt
    python src/tiny.py check --sub submission_v7s --ckpt work/ckpt_dynamics_v4a075_S.pt --ckpt-policy work/ckpt_ctrl_tiny.pt \
        --stem work/stem_selected.pt --providers cpu cuda
Features at t (31 <= t <= T-2) are what the act graph sees in ctx: acts a[t-7..t-1] and the spatial mean of latent g[t].
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import data as D
import export as EXP
import graphs as GR
import model as M
import train as TR
from wam import contract as CT
from wam import runner as RN

log = D.log


def features(d: D.Data, pool):
    """(N, 55) [acts a[t-7..t-1], mean_hw g[t]] and a_t (N,) over t in [31, T-2] of each episode."""
    xs, ys = [], []
    for e in pool:
        lo, T = d.offsets[e], d.lengths[e]
        ts = np.arange(CT.DIAG_FRAMES - 1, T - 1)
        acts = d.ep_actions(e)
        g = np.asarray(d.latents[lo + ts[0]:lo + ts[-1] + 1], np.float32).mean(axis=(2, 3))
        xs.append(np.concatenate([acts[ts[:, None] + np.arange(-D.N_WINDOW + 1, 0)[None]], g], 1))
        ys.append(acts[ts])
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32)


def train(a):
    d = D.Data(a.work)
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    pool = d.episodes("train", s103_only=True, labelled_only=True)
    lab, _ = d.heldout()
    x, y = features(d, pool)
    xh, yh = features(d, lab)
    pol = M.TinyPolicy().to(dev)
    pol.mu.copy_(torch.from_numpy(x.mean(0)))
    pol.sigma.copy_(torch.from_numpy(x.std(0)))
    X, Y, XH, YH = (torch.from_numpy(v).to(dev) for v in (x, y, xh, yh))
    opt = torch.optim.Adam(pol.parameters(), lr=a.lr)
    log(f"tiny: {len(pool)} episodes, {len(x):,} train rows, {len(xh):,} heldout rows (labelled 20), {M.n_params(pol)} params")
    t0 = time.time()
    for step in range(1, a.steps + 1):
        i = torch.from_numpy(rng.integers(len(x), size=a.batch)).to(dev)
        p = pol.lin((X[i] - pol.mu) / pol.sigma)[:, 0]
        loss = F.huber_loss(torch.tanh(p), Y[i], delta=TR.HUBER_DELTA)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 2000 == 0 or step == a.steps:
            with torch.no_grad():
                ph = torch.tanh(pol.lin((XH - pol.mu) / pol.sigma)[:, 0])
            log(f"tiny step {step}/{a.steps} loss {loss.item():.5f} heldout MAE {(ph - YH).abs().mean().item():.4f} "
                f"(zero {YH.abs().mean().item():.4f}, median {(YH - YH.median()).abs().mean().item():.4f}) "
                f"out std {ph.std().item():.4f} range [{ph.min().item():+.3f}, {ph.max().item():+.3f}] nan {bool(ph.isnan().any())} "
                f"{time.time() - t0:.0f}s")
    torch.save(dict(kind="tiny", policy=pol.cpu().state_dict(), step=a.steps, args=vars(a)), a.out)
    log("saved", a.out)


def check(a):
    """6 (static), 6b (torch vs ORT at B=1 and B=2), determinism (two ORT runs bit-identical), range [-1, 1]."""
    EXP.no_tf32()
    b = GR.build(a.ckpt, a.ckpt_policy, a.stem)
    ok = EXP.act_static_checks(os.path.join(a.sub, "graphs", "act.onnx"))
    ctx, tags = EXP.act_ctx_set(a.work, b, b["stem"])
    with torch.no_grad():
        ref = b["graphs"]["act"](ctx).numpy()
    for prov in a.providers:
        sub = RN.Submission(a.sub, provider=prov)
        one = np.concatenate([sub.run("act", ctx=ctx[i:i + 1].numpy())["action"] for i in range(len(ctx))])
        two = np.concatenate([sub.run("act", ctx=ctx[i:i + 2].numpy())["action"] for i in range(0, len(ctx) - 1, 2)])
        again = np.concatenate([sub.run("act", ctx=ctx[i:i + 1].numpy())["action"] for i in range(len(ctx))])
        d1, d2 = float(np.abs(one - ref).max()), float(np.abs(two - ref[:len(two)]).max())
        det = bool((one == again).all())
        rng_ok = bool(np.isfinite(one).all() and np.abs(one).max() <= 1.0)
        passed = d1 <= EXP.TOL and d2 <= EXP.TOL and det and rng_ok
        ok &= passed
        print(f"  act 6b ({prov}): {len(ctx)} ctx rows {sorted(set(t for _, t in tags))}: B=1 max diff {d1:.2e}, B=2 max diff {d2:.2e}, "
              f"deterministic {det}, range [{one.min():+.4f}, {one.max():+.4f}] std {one.std():.4f} finite/in [-1, 1] {rng_ok} "
              f"-> {'PASS' if passed else 'FAIL'}")
    print("tiny check", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "check"])
    ap.add_argument("--work", default=D.WORK)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=os.path.join(D.WORK, "ckpt_ctrl_tiny.pt"))
    ap.add_argument("--sub")
    ap.add_argument("--ckpt")
    ap.add_argument("--ckpt-policy")
    ap.add_argument("--stem")
    ap.add_argument("--providers", nargs="*", default=["cpu"])
    a = ap.parse_args(argv)
    return {"train": train, "check": check}[a.cmd](a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
