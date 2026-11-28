"""Training stages.

    python src/train.py stem     --out work/stem_retrained.pt
    python src/train.py idm      --out work/ckpt_idm.pt
    python src/train.py pseudo   --idm work/ckpt_idm.pt
    python src/train.py dynamics --episodes train|all --variant L|S
    python src/train.py policy   --ckpt work/ckpt_dynamics_train_L.pt --episodes train|all
    -- v2 (design v2) --
    python src/train.py statehead --ckpt work/ckpt_dynamics_all_S.pt --episodes train|all
    python src/train.py statedyn  --ckpt work/ckpt_dynamics_all_S.pt --episodes train|all [--seed 1] [--no-e]
    python src/train.py ctrl-bc   --ckpt ... --ckpt-head work/ckpt_statehead_train_S.pt --episodes train|all
    python src/train.py ctrl-cl   --ckpt ... --ckpt-policy work/ckpt_ctrl_bc_train.pt --ckpt-dyn work/ckpt_statedyn_train.pt \
        --ckpt-dyn2 work/ckpt_statedyn_train_s1.pt --push-table work/push_table.npz --episodes train|all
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
import graphs as GR
import model as M
import scoring as SC
from wam import contract as CT
from wam import stem as ST

log = D.log
C, G = CT.C_GRID, CT.GRID
HUBER_DELTA = 0.1


def cosine_lr(opt, step, total, lr, lr_min):
    v = lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * min(step, total) / total))
    for g in opt.param_groups:
        g["lr"] = v


def to_dev(x, dev):
    return torch.from_numpy(np.array(x)).to(dev, non_blocking=True)


def frames_to_input(fr_u8, dev):
    return to_dev(fr_u8, dev).permute(0, 3, 1, 2).float() / 255.0


def h_schedule(spec: str):
    """'1:10000,4:25000,8:45000,16:80000' -> [(H, last_step)]."""
    return [(int(h), int(s)) for h, s in (p.split(":") for p in spec.split(","))]


def h_at(sched, step):
    for h, last in sched:
        if step <= last:
            return h
    return sched[-1][0]


def pixel_steps(H: int) -> list:
    return sorted(set(max(1, int(round(H * i / 4))) for i in range(1, 5)))


def eta(t0, step, total):
    dt = (time.time() - t0) / step
    return f"{dt * 1e3:.0f} ms/step, eta {(total - step) * dt / 3600:.2f} h"


# -- S0b: stem -------------------------------------------------------------------------


def frame_sampler(d: D.Data, pool, rng):
    lens = d.lengths[pool]
    p = lens / lens.sum()

    def sample(B):
        es = rng.choice(pool, B, p=p)
        ts = (rng.random(B) * d.lengths[es]).astype(np.int64)
        fr = np.stack([d.frames[d.offsets[e] + t] for e, t in zip(es, ts)])
        bg = np.stack([d.backgrounds[e] for e in es])
        return fr, bg
    return sample


def train_stem(a):
    d = D.Data(a.work)
    dev = torch.device(a.device)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    stem = M.load_stem(a.stem).to(dev).train()
    pool = d.episodes(a.episodes)
    sample = frame_sampler(d, pool, rng)
    opt = torch.optim.AdamW(stem.parameters(), lr=a.lr, weight_decay=a.wd)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        cosine_lr(opt, step, a.steps, a.lr, a.lr_min)
        fr, bg = sample(a.batch)
        x = frames_to_input(fr, dev)
        mask = SC.object_mask_torch(x, frames_to_input(bg, dev))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
            y = stem(x)
        loss = ST.stem_loss(y.float(), x, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(stem.parameters(), a.clip)
        opt.step()
        if step % 100 == 0 or step == 200:
            log(f"stem step {step}/{a.steps} loss {loss.item():.5f} lr {opt.param_groups[0]['lr']:.2e} {eta(t0, step, a.steps)}")
        if step % a.save_every == 0 or step == a.steps:
            torch.save(dict(cfg=vars(stem.cfg), state=stem.state_dict(),
                            recipe=dict(steps=a.steps, batch=a.batch, lr=a.lr, lr_min=a.lr_min, init="kit reference",
                                        episodes=a.episodes, loss="stem.stem_loss(lam=4, delta=0.05, w_edge=0.25) + local mask")),
                       a.out)
    log("saved", a.out)


# -- S1: IDM -----------------------------------------------------------------------------


def idm_batch(d: D.Data, pool, rng, B, dev):
    es = rng.choice(pool, B)
    ts = np.array([rng.integers(2, d.lengths[e] - 2) for e in es])          # centre t in 2..T-3
    g5 = np.stack([d.ep_latents(e, t - 2, t + 3) for e, t in zip(es, ts)])
    tgt = np.array([d.ep_actions(e)[t] for e, t in zip(es, ts)], np.float32)
    return to_dev(g5, dev).float(), to_dev(tgt, dev)


def train_idm(a):
    d = D.Data(a.work)
    dev = torch.device(a.device)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    idm = M.IDM().to(dev).train()
    pool = d.episodes(a.episodes, labelled_only=True)
    held, _ = d.heldout()
    held_b = idm_batch(d, held, np.random.default_rng(1), 1024, dev)
    opt = torch.optim.AdamW(idm.parameters(), lr=a.lr, weight_decay=a.wd)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        g5, tgt = idm_batch(d, pool, rng, a.batch, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
            pred = idm(g5)
        loss = F.huber_loss(pred.float(), tgt, delta=HUBER_DELTA)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(idm.parameters(), a.clip)
        opt.step()
        if step % 100 == 0 or step == 200:
            log(f"idm step {step}/{a.steps} loss {loss.item():.5f} {eta(t0, step, a.steps)}")
        if step % a.eval_every == 0 or step == a.steps:
            idm.eval()
            with torch.no_grad():
                mae = (idm(held_b[0]).float() - held_b[1]).abs().mean().item()
            idm.train()
            log(f"idm step {step} heldout MAE {mae:.4f}")
            torch.save(dict(idm=idm.state_dict(), step=step), a.out)
    log("saved", a.out)


# -- S2: pseudo labels --------------------------------------------------------------------


def pseudo_episode(idm_fn, g: np.ndarray) -> np.ndarray:
    """g (T, C, g, g) -> actions (T-1,).  Valid centres t = 2..T-3 from idm_fn on g[t-2..t+2];
    action indices 0, 1 copy index 2 and T-2 copies T-3."""
    T = len(g)
    a = np.empty(T - 1, np.float32)
    centres = np.arange(2, T - 2)
    win = np.stack([g[t - 2:t + 3] for t in centres])
    a[2:T - 2] = idm_fn(win)
    a[0] = a[1] = a[2]
    a[T - 2] = a[T - 3]
    return a


def idm_runner(idm, dev, chunk=512):
    def fn(win):
        out = []
        with torch.no_grad():
            for s in range(0, len(win), chunk):
                out.append(idm(to_dev(win[s:s + chunk], dev).float()).float().cpu().numpy())
        return np.concatenate(out)
    return fn


def r2(pred, true):
    return float(1 - ((pred - true) ** 2).sum() / ((true - true.mean()) ** 2).sum())


def idm_report(d: D.Data, held):
    """The S1 gate table (design 3.1) on the held-out labelled episodes from the S2 output."""
    rows = {k: ([], []) for k in ("all", "diag", "boundary", "saturated", "rest")}
    for e in held:
        t, p = d.ep_actions(e), d.ep_actions(e, pseudo=True)
        n = len(t)
        idx = np.arange(n)
        seg = dict(all=np.ones(n, bool), diag=idx < CT.DIAG_ACTIONS, boundary=np.isin(idx, [0, 1, n - 1]),
                   saturated=np.abs(t) > 0.9)
        seg["rest"] = ~(seg["diag"] | seg["boundary"] | seg["saturated"])
        for k, m in seg.items():
            rows[k][0].append(p[m])
            rows[k][1].append(t[m])
    log("IDM gate (held-out labelled, S2 path output):")
    for k, (p, t) in rows.items():
        p, t = np.concatenate(p), np.concatenate(t)
        extra = f" R2 {r2(p, t):.4f}" if k == "all" else ""
        extra += f" sign-agree {(np.sign(p) == np.sign(t)).mean():.4f}" if k == "saturated" else ""
        log(f"  {k:10s} n {len(t):6d} MAE {np.abs(p - t).mean():.4f}{extra}")
    p = np.concatenate([d.ep_actions(e, pseudo=True) for e in range(d.n_episodes) if not d.labelled[e]])
    t = np.concatenate([d.ep_actions(e) for e in range(d.n_episodes) if d.labelled[e]])
    q = [1, 5, 25, 50, 75, 95, 99]
    log(f"  quantiles {q}: pseudo(unlabelled) {np.percentile(p, q).round(3).tolist()} true(labelled) {np.percentile(t, q).round(3).tolist()}")
    log(f"  frac |a|>0.9: pseudo {(np.abs(p) > 0.9).mean():.4f} true {(np.abs(t) > 0.9).mean():.4f}; pseudo outside [-1,1]: {((np.abs(p) > 1).mean()):.5f}")


def run_pseudo(a):
    d = D.Data(a.work)
    dev = torch.device(a.device)
    idm = M.IDM().to(dev).eval()
    idm.load_state_dict(torch.load(a.idm, map_location=dev)["idm"])
    fn = idm_runner(idm, dev)
    out = np.full_like(d.actions_true, np.nan)
    for e in range(d.n_episodes):
        lo = d.act_offsets[e]
        out[lo:lo + d.lengths[e] - 1] = pseudo_episode(fn, d.ep_latents(e))
        if (e + 1) % 200 == 0:
            log(f"  pseudo: {e + 1}/{d.n_episodes}")
    np.save(os.path.join(a.work, "actions_pseudo.npy"), out)
    d = D.Data(a.work)
    idm_report(d, d.heldout()[0])


# -- S3: dynamics ----------------------------------------------------------------------------


FALL_L = 32


def fall_windows(d: D.Data, pool, true_weight: float):
    """Fall windows of `diag falls` (work/diag/falls.json, group 'fall') inside `pool` -> (es, ts, p): true-action
    windows weighted `true_weight` x the pseudo-action ones."""
    rows = [r for r in json.load(open(os.path.join(d.work, "diag", "falls.json"))) if r["group"] == "fall"]
    rows = [r for r in rows if r["e"] in set(np.asarray(pool).tolist())]
    w = np.array([true_weight if r["labelled"] else 1.0 for r in rows])
    return np.array([r["e"] for r in rows], np.int64), np.array([r["t"] for r in rows], np.int64), w / w.sum()


class DynSampler:
    def __init__(self, d: D.Data, pool, rng, t_w=D.N_WINDOW, fall=None, fall_frac=0.0,
                 window_pools=None, fall_true_frac=0.8, replay_pools=None, moving_context=False):
        self.d, self.pool, self.rng, self.t_w = d, pool, rng, t_w
        self.fall, self.fall_frac = fall, fall_frac
        self.window_pools, self.fall_true_frac = window_pools, fall_true_frac
        self.replay_pools, self.moving_context = replay_pools, moving_context
        self.replay_step = 0
        self.counts = dict(samples=0, true=0, close_fall=0, close_fall_true=0)
        if window_pools is not None:
            allowed = set(pool) & set(d.episodes('train'))
            for rows in window_pools.values():
                assert rows and all(r['e'] in allowed and not r['heldout'] for r in rows)
        if replay_pools is not None:
            allowed = set(pool) & set(d.episodes('train'))
            for rows in replay_pools.values():
                assert rows and all(r['e'] in allowed and not r['heldout'] for r in rows)

    def replay_pick(self, B, H):
        assert B == 40 and H <= 32
        rows = []
        def take(key, n):
            part = self.replay_pools[key]
            chosen = [dict(part[i]) for i in self.rng.integers(len(part), size=n)]
            for r in chosen:
                if r['t'] == -1:
                    r['t'] = int(self.rng.integers(32, self.d.lengths[r['e']] - 32))
            rows.extend(chosen)
            self.counts[key] = self.counts.get(key, 0) + n
        take('fall_true', 6)
        take('fall_pseudo', 2)
        for key in ('weak', 'pump', 'upright_fall', 'catch', 'big'):
            take(key, 2)
        for group, counts in (('hold', (3, 9)), ('broad', (2, 8))):
            for source, n in zip(('true', 'pseudo'), counts):
                n_open = n // 2 + (n % 2 if self.replay_step % 2 == 0 else 0)
                take(f'{group}_{source}_open', n_open)
                take(f'{group}_{source}_move', n - n_open)
        self.replay_step += 1
        self.counts['samples'] += B
        self.counts['true'] += sum(r['labelled'] for r in rows)
        self.counts['close_fall'] += 8
        self.counts['close_fall_true'] += 6
        assert len(rows) == B and all(31 <= r['t'] < self.d.lengths[r['e']] - H for r in rows)
        return np.array([r['e'] for r in rows]), np.array([r['t'] for r in rows])

    def balanced_pick(self, B, H):
        n_f = int(round(B * self.fall_frac))
        keys = ('weak', 'pump', 'upright_fall', 'catch', 'big')
        assert (B - n_f) % len(keys) == 0
        rows = []
        fall = self.window_pools['close_fall']
        n_true = int(round(n_f * self.fall_true_frac))
        for labelled, n in ((True, n_true), (False, n_f - n_true)):
            part = [r for r in fall if r['labelled'] == labelled]
            rows.extend(part[i] for i in self.rng.integers(len(part), size=n))
        for key in keys:
            part = self.window_pools[key]
            rows.extend(part[i] for i in self.rng.integers(len(part), size=(B - n_f) // len(keys)))
        assert all(31 <= r['t'] < self.d.lengths[r['e']] - H for r in rows)
        self.counts['samples'] += B
        self.counts['true'] += sum(r['labelled'] for r in rows)
        self.counts['close_fall'] += n_f
        self.counts['close_fall_true'] += n_true
        return np.array([r['e'] for r in rows]), np.array([r['t'] for r in rows])

    def fall_pick(self, n, H):
        """n starts from the fall windows: t' uniform in [max(t, 31), t + 32 - H] (clipped to T - H - 1); windows
        where that range is empty for this H (t + 32 - H < 31) are left out."""
        fe, ft, p = self.fall
        ok = ft + FALL_L - H >= CT.DIAG_FRAMES - 1
        fe, ft, p = fe[ok], ft[ok], p[ok] / p[ok].sum()
        i = self.rng.choice(len(fe), n, p=p)
        es = fe[i]
        lo = np.maximum(ft[i], CT.DIAG_FRAMES - 1)
        hi = np.minimum(ft[i] + FALL_L - H, self.d.lengths[es] - H - 1)
        return es, np.array([self.rng.integers(l, h + 1) for l, h in zip(lo, hi)])

    def sample(self, B, H, pix, dev, t_fixed=None):
        d, rng = self.d, self.rng
        n_f = int(round(B * self.fall_frac)) if self.fall is not None and t_fixed is None else 0
        es = rng.choice(self.pool, B - n_f)
        ts = np.array([CT.DIAG_FRAMES - 1 if t_fixed is not None else rng.integers(CT.DIAG_FRAMES - 1, d.lengths[e] - H)
                       for e in es], np.int64)
        if self.replay_pools is not None and t_fixed is None:
            es, ts = self.replay_pick(B, H)
        elif self.window_pools is not None and t_fixed is None:
            es, ts = self.balanced_pick(B, H)
        elif n_f:
            fe, ft = self.fall_pick(n_f, H)
            es, ts = np.concatenate([es, fe]), np.concatenate([ts, ft])
        return self.make_batch(es, ts, H, pix, dev)

    def make_batch(self, es, ts, H, pix, dev):
        d, B = self.d, len(es)
        starts = ts - 31 if self.moving_context else np.zeros(len(es), dtype=int)
        diag = np.stack([d.ep_latents(e, s, s + CT.DIAG_FRAMES) for e, s in zip(es, starts)])
        a_diag = np.stack([d.ep_actions(e)[s:s + CT.DIAG_ACTIONS] for e, s in zip(es, starts)])
        seq = np.stack([d.ep_latents(e, t - self.t_w + 1, t + H + 1) for e, t in zip(es, ts)])    # g[t-7 .. t+H]
        acts = np.stack([d.ep_actions(e)[t - self.t_w + 1:t + H] for e, t in zip(es, ts)])        # a[t-7 .. t+H-1]
        fr = np.stack([np.stack([d.frames[d.offsets[e] + t + h] for h in pix]) for e, t in zip(es, ts)]) if pix \
            else np.zeros((B, 0, CT.RES, CT.RES, 3), np.uint8)
        bg = np.stack([d.backgrounds[e] for e in es])
        f = lambda x: to_dev(x, dev)
        return dict(diag=f(diag).float(), a_diag=f(a_diag), window=f(seq[:, :self.t_w]).float(),
                    acts=f(acts[:, :self.t_w - 1]), fut=f(acts[:, self.t_w - 1:]), tgt=f(seq[:, self.t_w:]).float(),
                    frames=f(fr), bg=f(bg), es=es, ts=ts)


def rollout_loss(mods, b, H, pix, dec, lam, horizons=(), rollout_weight=0.0):
    enc, pstep, upd, layout = mods
    e = enc(b["diag"], b["a_diag"])
    ctx = layout.pack(b["diag"][:, -1], b["window"], b["acts"], e)
    lat, pixel, per_h = 0.0, 0.0, []
    lat_terms, pix_terms = [], {}
    for h in range(H):
        a_h = b["fut"][:, h:h + 1]
        z = pstep(None, None, None, a_h, ctx)
        l_h = F.huber_loss(z[:, 0].float(), b["tgt"][:, h], delta=HUBER_DELTA)
        per_h.append(l_h.detach())
        lat_terms.append(l_h)
        lat = lat + l_h
        if h + 1 in pix and lam > 0:
            i = pix.index(h + 1)
            x = b["frames"][:, i].permute(0, 3, 1, 2).float() / 255.0
            mask = SC.object_mask_torch(x, b["bg"].permute(0, 3, 1, 2).float() / 255.0)
            pix_terms[h + 1] = ST.stem_loss(dec(z[:, 0]).float(), x, mask)
            pixel = pixel + pix_terms[h + 1]
        ctx = upd(ctx, z, a_h)
    loss = lat / H + lam * pixel / max(1, len(pix))
    if horizons:
        primary_pix = pixel_steps(H) if lam > 0 else []
        loss = lat / H + lam * sum(pix_terms[k] for k in primary_pix) / max(1, len(primary_pix))
        prefixes = []
        for horizon in horizons:
            hp = pixel_steps(horizon) if lam > 0 else []
            prefixes.append(sum(lat_terms[:horizon]) / horizon
                            + lam * sum(pix_terms[k] for k in hp) / max(1, len(hp)))
        loss = loss + rollout_weight * sum(prefixes) / len(prefixes)
    return loss, lat.detach() / H, torch.stack(per_h), (pixel.detach() / max(1, len(pix)) if lam > 0 else torch.zeros(()))


def train_dynamics(a):
    d = D.Data(a.work)
    dev = torch.device(a.device)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    stem = M.load_stem(a.stem).to(dev).eval()
    for p in stem.parameters():
        p.requires_grad_(False)
    layout, enc, core, _ = GR.new_modules(a.variant)
    enc, core = enc.to(dev).train(), core.to(dev).train()
    if a.init:                                                  # A2': S5 encoder + core, encoder frozen, core fine-tuned
        st = torch.load(a.init, map_location="cpu")
        assert st["variant"] == a.variant
        enc.load_state_dict(st["encoder"]), core.load_state_dict(st["dynamics"])
        enc.eval()
        for p in enc.parameters():
            p.requires_grad_(False)
    pstep, upd = GR.PredictStep(core, layout), GR.Update(layout)
    mods = (enc, pstep, upd, layout)
    params = list(core.parameters()) if a.init else list(enc.parameters()) + list(core.parameters())
    log(f"dynamics variant {a.variant}: encoder {M.n_params(enc):,} core {M.n_params(core):,} params; init {a.init}, "
        f"trained {sum(p.numel() for p in params):,}")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    anchor, importance, denominator = None, None, None
    if a.anchor_ckpt:
        anchor = {k: v.to(dev) for k, v in torch.load(a.anchor_ckpt, map_location='cpu')['dynamics'].items()}
        importance = ({k: v.to(dev) for k, v in torch.load(a.anchor_importance, map_location='cpu')['importance'].items()}
                      if a.anchor_importance else {k: torch.ones_like(v) for k, v in anchor.items()})
        denominator = sum((importance[k] * (p.detach() - anchor[k]).square()).sum() for k, p in core.named_parameters())
        assert denominator.item() > 0
        log('quadratic anchor denominator', denominator.item(), 'weight', a.anchor_weight)
    pool = d.episodes(a.episodes)
    windows = json.load(open(a.window_pools))['pools'] if a.window_pools else None
    replay = json.load(open(a.replay_pools))['pools'] if a.replay_pools else None
    fall = fall_windows(d, pool, a.fall_true_weight) if a.fall_frac > 0 and windows is None else None
    sampler = DynSampler(d, pool, rng, fall=fall, fall_frac=a.fall_frac,
                         window_pools=windows, fall_true_frac=a.fall_true_frac,
                         replay_pools=replay, moving_context=a.moving_context)
    if fall is not None:
        log(f"fall windows {len(fall[0])} (true-action weight {a.fall_true_weight}, share of batch {a.fall_frac})")
    ft_eval = None
    if a.init and not a.skip_ft_eval:
        import diag as DG
        ft_eval = DG.FTEval(d, stem, enc, layout, dev)
        r = ft_eval.run(pstep, upd)
        ok = abs(r["held20"] - 84.74) <= 0.1
        log(f"dyn step 0 (loaded {a.init}) load check: heldout-20 S_pred {r['held20']:.2f} (expect 84.74 +-0.1) "
            f"{'PASS' if ok else 'FAIL'}; {DG.fmt_ft(r)}")
    held, _ = d.heldout()
    held_s = DynSampler(d, held, np.random.default_rng(1))
    held_b = held_s.sample(len(held), 16, [], dev, t_fixed=True)
    sched = h_schedule(a.h_schedule)
    out = a.out or os.path.join(a.work, f"ckpt_dynamics_{a.episodes}_{a.variant}.pt")
    t0 = time.time()
    for step in range(1, a.steps + 1):
        H = max(a.rollout_horizons) if a.rollout_horizons else h_at(sched, step)
        pix = sorted({k for h in (a.rollout_horizons or [H]) for k in pixel_steps(h)}) if a.lam_pix > 0 else []
        cosine_lr(opt, step, a.steps, a.lr, a.lr_min)
        b = sampler.sample(a.batch, H, pix, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
            loss, lat, per_h, pixel = rollout_loss(mods, b, H, pix, stem.decoder, a.lam_pix,
                                                  a.rollout_horizons, a.rollout_weight)
        penalty = torch.zeros((), device=dev)
        if anchor is not None:
            penalty = sum((importance[k] * (p - anchor[k]).square()).sum() for k, p in core.named_parameters()) / denominator
            loss = loss + a.anchor_weight * penalty
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
        opt.step()
        if step % 100 == 0 or step == 200:
            log(f"dyn step {step}/{a.steps} H {H} loss {loss.item():.5f} lat {lat.item():.5f} pix {pixel.item():.5f} "
                f"gn {gn.item():.2f} lr {opt.param_groups[0]['lr']:.2e} {eta(t0, step, a.steps)}")
            if anchor is not None:
                log('anchor normalized displacement', float(penalty.detach()))
        if step % a.eval_every == 0 or step == a.steps:
            enc.eval(), core.eval()
            with torch.no_grad():
                _, _, ph, _ = rollout_loss(mods, held_b, 16, [], stem.decoder, 0.0)
            log(f"dyn step {step} heldout(t=31) huber h1 {ph[0].item():.5f} h8 {ph[7].item():.5f} h16 {ph[15].item():.5f}")
            ck = dict(encoder=enc.state_dict(), dynamics=core.state_dict(), variant=a.variant, step=step, args=vars(a),
                      sampling=sampler.counts)
            if windows is not None or replay is not None:
                log('sampling', sampler.counts)
            if ft_eval is not None:
                r = ft_eval.run(pstep, upd)
                log(f"dyn step {step} {DG.fmt_ft(r)}")
                ck["ft_eval"] = r
                torch.save(ck, out.replace(".pt", f"_step{step}.pt"))
            core.train()
            if not a.init:
                enc.train()
            torch.save(ck, out)
    log("saved", out)


# -- S4: policy -----------------------------------------------------------------------------------


def encode_all(d: D.Data, enc, dev, pool):
    e_all = np.zeros((d.n_episodes, D.D_E), np.float32)
    with torch.no_grad():
        for s in range(0, len(pool), 64):
            es = pool[s:s + 64]
            g = to_dev(np.stack([d.ep_latents(e, 0, CT.DIAG_FRAMES) for e in es]), dev).float()
            a = to_dev(np.stack([d.ep_actions(e)[:CT.DIAG_ACTIONS] for e in es]), dev)
            e_all[es] = enc(g, a).cpu().numpy()
    return e_all


class PolSampler:
    def __init__(self, d: D.Data, pool, rng, e_all, t_w=D.N_WINDOW):
        self.d, self.pool, self.rng, self.e_all, self.t_w = d, pool, rng, e_all, t_w

    def sample(self, B, dev, layout):
        d, rng = self.d, self.rng
        es = rng.choice(self.pool, B)
        ts = np.array([rng.integers(CT.DIAG_FRAMES - 1, d.lengths[e] - 1) for e in es])      # t in 31..T-2
        anchor = np.stack([d.ep_latents(e, CT.DIAG_FRAMES - 1, CT.DIAG_FRAMES) for e in es])[:, 0]
        win = np.stack([d.ep_latents(e, t - self.t_w + 1, t + 1) for e, t in zip(es, ts)])
        acts = np.stack([d.ep_actions(e)[t - self.t_w + 1:t] for e, t in zip(es, ts)])
        tgt = np.array([d.ep_actions(e)[t] for e, t in zip(es, ts)], np.float32)
        f = lambda x: to_dev(x, dev)
        ctx = layout.pack(f(anchor).float(), f(win).float(), f(acts), f(self.e_all[es]))
        return ctx, f(tgt), ts


def expert_flags(d: D.Data, work: str, pool) -> np.ndarray:
    an = json.load(open(os.path.join(work, "analysis.json")))
    return np.array([an["tail_up_by_id"][str(int(d.ids[e]))] >= an["r_thresh"] for e in pool], bool)


def train_policy(a):
    d = D.Data(a.work)
    dev = torch.device(a.device)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    st = torch.load(a.ckpt, map_location="cpu")
    layout, enc, _, pol = GR.new_modules(st["variant"])
    enc.load_state_dict(st["encoder"])
    enc = enc.to(dev).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    pol = pol.to(dev).train()
    act = GR.Act(pol, layout)
    base = {"train": "train", "expert": "train", "all": "all", "all-expert": "all"}[a.episodes]
    pool = d.episodes(base, s103_only=True)
    if a.episodes in ("expert", "all-expert"):                              # design 3.2 (b): base pool ∩ r_t >= r_thresh
        pool = pool[expert_flags(d, a.work, pool)]
    held, _ = d.heldout()
    e_all = encode_all(d, enc, dev, np.concatenate([pool, held]))
    sampler = PolSampler(d, pool, rng, e_all)
    held_s = PolSampler(d, held, np.random.default_rng(1), e_all)
    hb = held_s.sample(2048, dev, layout)
    opt = torch.optim.AdamW(pol.parameters(), lr=a.lr, weight_decay=a.wd)
    out = a.out or os.path.join(a.work, f"ckpt_policy_{a.episodes}_{st['variant']}.pt")
    log(f"policy: {len(pool)} episodes, {M.n_params(pol):,} params")
    t0 = time.time()
    for step in range(1, a.steps + 1):
        ctx, tgt, _ = sampler.sample(a.batch, dev, layout)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
            pred = act(ctx)
        loss = F.huber_loss(pred.float(), tgt, delta=HUBER_DELTA)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), a.clip)
        opt.step()
        if step % 100 == 0 or step == 200:
            log(f"pol step {step}/{a.steps} loss {loss.item():.5f} {eta(t0, step, a.steps)}")
        if step % a.eval_every == 0 or step == a.steps:
            pol.eval()
            with torch.no_grad():
                p = act(hb[0]).float()
            pol.train()
            err = (p - hb[1]).abs()
            early = torch.from_numpy(hb[2] < CT.DIAG_FRAMES - 1 + 20).to(dev)
            sat = hb[1].abs() > 0.9
            log(f"pol step {step} D1 MAE all {err.mean().item():.4f} first20 {err[early].mean().item():.4f} "
                f"later {err[~early].mean().item():.4f} saturated {err[sat].mean().item():.4f}")
            torch.save(dict(policy=pol.state_dict(), variant=st["variant"], step=step, dynamics_ckpt=a.ckpt,
                            args=vars(a)), out)
    log("saved", out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stem", "idm", "pseudo", "dynamics", "policy", "statehead", "statedyn", "ctrl-bc", "ctrl-cl", "statedyn-eval"])
    ap.add_argument("--work", default=D.WORK)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", default="train", choices=["train", "all", "expert", "all-expert"],
                    help="policy only: expert = train split ∩ stage-0 ③ expert pool (analysis.json r_thresh), "
                         "all-expert = all 2,000 ∩ expert pool (S5)")
    ap.add_argument("--variant", default="L", choices=list(M.VARIANTS))
    ap.add_argument("--stem", default=None, help="stem .pt (default: kit reference)")
    ap.add_argument("--ckpt", default=None, help="dynamics checkpoint (policy stage)")
    ap.add_argument("--idm", default=None, help="IDM checkpoint (pseudo stage)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--lr-min", type=float, default=None)
    ap.add_argument("--wd", type=float, default=None)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--lam-pix", type=float, default=1.0)
    ap.add_argument("--h-schedule", default=None, help="dynamics: 1:10000,4:25000,8:45000,16:80000; statedyn: 1:10000,4:20000,8:30000")
    ap.add_argument("--ckpt-head", default=None, help="StateHead checkpoint (ctrl-bc)")
    ap.add_argument("--ckpt-policy", default=None, help="D1 StatePolicy checkpoint (ctrl-cl)")
    ap.add_argument("--ckpt-dyn", default=None, help="StateDynamics C (ctrl-cl)")
    ap.add_argument("--ckpt-dyn2", default=None, help="StateDynamics C2, other seed, selection only (ctrl-cl)")
    ap.add_argument("--push-table", default=None, help="push_table.npz (ctrl-cl)")
    ap.add_argument("--width", type=int, default=None, help="statehead 96 | statedyn 256")
    ap.add_argument("--no-e", dest="use_e", action="store_false", help="zero the episode embedding e (statedyn ablation, controller)")
    ap.add_argument("--labelled-only", action="store_true", help="statedyn: true-action episodes only")
    ap.add_argument("--k-mad", type=float, default=6.0)
    ap.add_argument("--w-x", type=float, default=5.0)
    ap.add_argument("--w-v", type=float, default=1e-3)
    ap.add_argument("--w-a", type=float, default=0.01)
    ap.add_argument("--lam-bc", type=float, default=0.1)
    ap.add_argument("--bc-batch", type=int, default=256)
    ap.add_argument("--h-max", type=int, default=None, help="ctrl-cl: override min(64, H_ok)")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--no-bf16", dest="bf16", action="store_false")
    ap.add_argument("--k2", action="store_true", help="ctrl-cl: K2 guideline pushes, residual-block noise, K2 D2' selection")
    ap.add_argument("--ref-policy", nargs="*", default=[], help="ctrl-cl --k2: reference policies for paired CIs")
    ap.add_argument("--init", default=None, help="dynamics: start from this checkpoint, encoder frozen, core trained (A2')")
    ap.add_argument("--fall-frac", type=float, default=0.0, help="dynamics/statedyn: batch share from work/diag/falls.json")
    ap.add_argument("--fall-true-weight", type=float, default=1.0, help="weight of true-action fall windows")
    ap.add_argument("--window-pools", help="dynamics: split-audited close-fall and H7 segment pools JSON")
    ap.add_argument("--fall-true-frac", type=float, default=0.8, help="window-pools: exact true-action fraction of fall component")
    ap.add_argument("--rollout-horizons", type=int, nargs='+', default=[], help="dynamics: simultaneous self-fed prefix horizons")
    ap.add_argument("--rollout-weight", type=float, default=1.0, help="weight of additional mean prefix loss")
    ap.add_argument("--skip-ft-eval", action="store_true", help="skip legacy FTEval; evaluate exported final checkpoint separately")
    ap.add_argument('--replay-pools', help='dynamics: Loop 2 train-only fall/segment/hold/broad pools')
    ap.add_argument('--moving-context', action='store_true', help='dynamics: encode the 32 frames ending at sampled t')
    ap.add_argument('--anchor-ckpt', help='dynamics: quadratic core anchor checkpoint')
    ap.add_argument('--anchor-importance', help='dynamics: optional diagonal importance checkpoint')
    ap.add_argument('--anchor-weight', type=float, default=0.002)
    a = ap.parse_args(argv)
    defaults = dict(stem=dict(steps=30000, batch=64, lr=1e-3, lr_min=1e-4, wd=0.0),
                    idm=dict(steps=20000, batch=256, lr=3e-4, lr_min=3e-4, wd=1e-4),
                    pseudo=dict(steps=0, batch=0, lr=0, lr_min=0, wd=0),
                    dynamics=dict(steps=80000, batch=32, lr=3e-4, lr_min=3e-5, wd=0.01),
                    policy=dict(steps=30000, batch=256, lr=3e-4, lr_min=3e-4, wd=0.0),
                    statehead=dict(steps=20000, batch=256, lr=3e-4, lr_min=3e-5, wd=0.01, width=96),
                    statedyn=dict(steps=30000, batch=1024, lr=1e-3, lr_min=1e-4, wd=0.0, width=256,
                                  h_schedule="1:10000,4:20000,8:30000"),
                    ctrl_bc=dict(steps=10000, batch=1024, lr=3e-4, lr_min=3e-4, wd=0.0),
                    ctrl_cl=dict(steps=20000, batch=512, lr=1e-4, lr_min=1e-4, wd=0.0),
                    statedyn_eval=dict())[a.cmd.replace("-", "_")]
    for k, v in defaults.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.h_schedule is None:
        a.h_schedule = "1:10000,4:25000,8:45000,16:80000"
    if a.cmd == "stem" and a.out is None:
        a.out = os.path.join(a.work, "stem_retrained.pt")
    if a.cmd == "idm" and a.out is None:
        a.out = os.path.join(a.work, "ckpt_idm.pt")
    {"stem": train_stem, "idm": train_idm, "pseudo": run_pseudo, "dynamics": train_dynamics,
     "policy": train_policy, "statehead": train_statehead, "statedyn": train_statedyn, "ctrl-bc": train_ctrl_bc,
     "ctrl-cl": train_ctrl_cl, "statedyn-eval": statedyn_eval}[a.cmd](a)



# ============================================================================================
# v2 (design v2): state labels -> StateHead (B), StateDynamics (C, C'), Controller BC (D1), closed loop (D2)
# ============================================================================================

import states as S                                                     # noqa: E402

N_RUN = 5                      # u_t: |th1|, |th2| < 0.45 for >= 5 consecutive steps (rules)
UPRIGHT = S.UPRIGHT
CTRL_STEPS = 512


class StateTable:
    """All labelled states flattened by frame (design §2.1 units): s (N, 8), q (N, 3) [x, th1, th2], v (N, 3),
    valid (N,), run (N,) = consecutive valid entries from each frame; per-episode statics (n_ep, 3) [L1, L2, cart_w],
    kind, leg_flag.  nan (unlabelled frames) are zeroed; `valid` is the only mask to sample with."""

    def __init__(self, d: D.Data):
        N = len(d.frames)
        self.s = np.zeros((N, 8), np.float32)
        self.q = np.zeros((N, 3), np.float32)
        self.v = np.zeros((N, 3), np.float32)
        self.valid = np.zeros(N, bool)
        self.run = np.zeros(N, np.int64)
        self.statics = np.zeros((d.n_episodes, 3), np.float32)
        self.kind = np.asarray(d.states_ep["kind"])
        self.leg_flag = np.asarray(d.states_ep["leg_flag"]).astype(int)
        for e in range(d.n_episodes):
            if self.leg_flag[e]:
                continue
            st = d.ep_states(e)
            lo, hi = d.offsets[e], d.offsets[e + 1]
            ok = st["valid"] & np.isfinite(st["s"]).all(1)
            self.s[lo:hi] = np.nan_to_num(st["s"])
            self.q[lo:hi] = np.nan_to_num(np.stack([st["x"], st["th1"], st["th2"]], 1))
            self.v[lo:hi] = np.nan_to_num(st["v"])
            self.valid[lo:hi] = ok
            r = np.zeros(hi - lo, np.int64)
            for t in range(hi - lo - 1, -1, -1):
                r[t] = r[t + 1] + 1 if (ok[t] and t + 1 < hi - lo) else int(ok[t])
            self.run[lo:hi] = r
            self.statics[e] = (st["L1"], st["L2"], st["cart_w"])

    def s10(self, d: D.Data, idx, es):
        return np.concatenate([self.s[idx], self.statics[es][:, :2]], 1)

    def eligible(self, d: D.Data, e: int, H: int, t_min: int = 1):
        """t with valid[t..t+H] and t + H <= T - 1 (actions a_t..a_{t+H-1} exist)."""
        lo, T = d.offsets[e], d.lengths[e]
        ts = np.arange(t_min, T - H)
        return ts[self.run[lo + ts] >= H + 1]


def state_kind(th1, th2):
    """Start kind of a state (D2' grouping of random-frame starts): upright / hanging / mid by the angles alone."""
    th1, th2 = np.asarray(th1), np.asarray(th2)
    up = (np.abs(S.wrap(th1)) < UPRIGHT) & (np.abs(S.wrap(th2)) < UPRIGHT)
    hang = (np.abs(S.wrap(th1 - np.pi)) < S.HANG_TOL) & (np.abs(S.wrap(th2 - np.pi)) < S.HANG_TOL)
    return np.where(up, "upright", np.where(hang, "hanging", "mid"))


def ctx_batch(d: D.Data, e_all, es, ts, dev, layout):
    """Training ctx at (e, t) (design v1 §3.0): anchor g[31], window g[t-7..t], acts a[t-7..t-1], e.
    One fancy-index gather per tensor (the per-episode slice loop was CPU-bound on the shared server)."""
    es, ts = np.asarray(es), np.asarray(ts)
    lo = d.offsets[es]
    i_anchor = lo + CT.DIAG_FRAMES - 1
    i_win = (lo + ts)[:, None] + np.arange(-D.N_WINDOW + 1, 1)[None]
    acts = d.actions[(d.act_offsets[es] + ts)[:, None] + np.arange(-D.N_WINDOW + 1, 0)[None]]
    f = lambda x: to_dev(x, dev)
    if d.latents_t is not None:                                     # RAM copy: torch gather (2x the numpy fancy index)
        g = lambda i: d.latents_t.index_select(0, torch.from_numpy(i.ravel())).to(dev, non_blocking=True).float()
        anchor, win = g(i_anchor), g(i_win).reshape(len(es), D.N_WINDOW, C, G, G)
    else:
        anchor, win = f(d.latents[i_anchor]).float(), f(d.latents[i_win]).float()
    return layout.pack(anchor, win, f(acts), f(e_all[es]))


def act_at(d: D.Data, es, ts):
    return d.actions[d.act_offsets[np.asarray(es)] + np.asarray(ts)].astype(np.float32)


def load_encoder(ckpt, dev):
    st = torch.load(ckpt, map_location="cpu")
    layout, enc, _, _ = GR.new_modules(st["variant"])
    enc.load_state_dict(st["encoder"])
    enc = enc.to(dev).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return layout, enc, st["variant"]


def head_rmse(head, ctx, tgt10):
    """Per-component RMSE in raw units (angles: atan2 recovered, wrapped difference) -> (10,) numpy.
    Components 2/3 and 5/6 (sin/cos) carry the angle RMSE in their first slot and the sin/cos RMSE in the second."""
    with torch.no_grad():
        p = head(ctx).float()
    err = p - tgt10
    ang1 = torch.atan2(p[:, 2], p[:, 3]) - torch.atan2(tgt10[:, 2], tgt10[:, 3])
    ang2 = torch.atan2(p[:, 5], p[:, 6]) - torch.atan2(tgt10[:, 5], tgt10[:, 6])
    wrap = lambda a: torch.remainder(a + np.pi, 2 * np.pi) - np.pi
    rm = err.pow(2).mean(0).sqrt()
    rm[2], rm[5] = wrap(ang1).pow(2).mean().sqrt(), wrap(ang2).pow(2).mean().sqrt()
    rm[3], rm[6] = err[:, 2:4].pow(2).mean().sqrt(), err[:, 5:7].pow(2).mean().sqrt()
    return rm.cpu().numpy()


# -- B: state head --------------------------------------------------------------------------------


class StateSampler:
    """(e, t) with t >= 31 and valid_t (flag_t = flag_{t-1} = 0) -> ctx, target s10 (design §3.2 B)."""

    def __init__(self, d: D.Data, tab: StateTable, pool, rng, e_all, t_min=CT.DIAG_FRAMES - 1, t_max_off=1):
        self.d, self.tab, self.rng, self.e_all = d, tab, rng, e_all
        self.ts = {int(e): np.flatnonzero(tab.valid[d.offsets[e] + t_min:d.offsets[e + 1] - t_max_off + 1]) + t_min
                   for e in pool}
        self.pool = np.array([e for e in pool if len(self.ts[int(e)])], np.int64)

    def pick(self, B):
        es = self.rng.choice(self.pool, B)
        ts = np.array([self.ts[int(e)][self.rng.integers(len(self.ts[int(e)]))] for e in es])
        return es, ts

    def sample(self, B, dev, layout):
        es, ts = self.pick(B)
        ctx = ctx_batch(self.d, self.e_all, es, ts, dev, layout)
        idx = self.d.offsets[es] + ts
        return ctx, to_dev(self.tab.s10(self.d, idx, es), dev), es, ts


def train_statehead(a):
    d = D.Data(a.work)
    d.latents_to_ram()
    dev = torch.device(a.device)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    layout, enc, variant = load_encoder(a.ckpt, dev)
    tab = StateTable(d)
    pool = d.state_pool(a.episodes)
    lab, unl = d.heldout()
    held = np.concatenate([lab, unl])
    held = held[tab.leg_flag[held] == 0]
    e_all = encode_all(d, enc, dev, np.arange(d.n_episodes))
    head = M.StateHead(w=a.width).to(dev)
    sampler = StateSampler(d, tab, pool, rng, e_all)
    idx_pool = np.concatenate([d.offsets[e] + sampler.ts[int(e)] for e in sampler.pool])
    s10 = tab.s10(d, idx_pool, np.repeat(sampler.pool, [len(sampler.ts[int(e)]) for e in sampler.pool]))
    head.set_norm(s10.mean(0), s10.std(0))
    mu, sigma = head.mu.clone(), head.sigma.clone()
    held_s = StateSampler(d, tab, held, np.random.default_rng(1), e_all)
    hb = held_s.sample(4096, dev, layout)
    head.train()
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    out = a.out or os.path.join(a.work, f"ckpt_statehead_{a.episodes}_{variant}.pt")
    log(f"statehead: {len(sampler.pool)} episodes, {len(idx_pool)} frames, {M.n_params(head):,} params, width {a.width}; "
        f"mu {mu.cpu().numpy().round(3).tolist()} sigma {sigma.cpu().numpy().round(3).tolist()}")
    t0 = time.time()
    rmse = None
    for step in range(1, a.steps + 1):
        cosine_lr(opt, step, a.steps, a.lr, a.lr_min)
        ctx, tgt, _, _ = sampler.sample(a.batch, dev, layout)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
            z = head.z(*layout.unpack(ctx)[1:])
        loss = F.huber_loss(z.float(), (tgt - mu) / sigma, delta=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), a.clip)
        opt.step()
        if step % 100 == 0 or step == 200:
            log(f"head step {step}/{a.steps} loss {loss.item():.5f} lr {opt.param_groups[0]['lr']:.2e} {eta(t0, step, a.steps)}")
        if step % a.eval_every == 0 or step == a.steps:
            head.eval()
            rmse = head_rmse(lambda c: head(*layout.unpack(c)[1:]), hb[0], hb[1])
            head.train()
            log(f"head step {step} D4(heldout {len(held)}) RMSE x {rmse[0]:.4f} vx {rmse[1]:.3f} th1 {rmse[2]:.4f} th2 {rmse[5]:.4f} "
                f"w1 {rmse[4]:.3f} w2 {rmse[7]:.3f} L1 {rmse[8]:.4f} L2 {rmse[9]:.4f} (sincos {rmse[3]:.4f}/{rmse[6]:.4f})")
            torch.save(dict(head=head.state_dict(), width=a.width, variant=variant, step=step, dynamics_ckpt=a.ckpt,
                            rmse=rmse, args=vars(a)), out)
    log("saved", out)


# -- C: state dynamics -----------------------------------------------------------------------------


class TransitionSampler:
    """(e, t) with valid[t..t+H], t >= 1 -> q_t, v_t, actions a[t..t+H-1], targets s[t+1..t+H], statics, e."""

    def __init__(self, d: D.Data, tab: StateTable, pool, rng, e_all, fall=None, fall_frac=0.0):
        self.d, self.tab, self.pool, self.rng, self.e_all = d, tab, np.asarray(pool), rng, e_all
        self.cache = {}
        self.fall, self.fall_frac, self.fall_cache = fall, fall_frac, {}

    def eligible(self, H):
        if H not in self.cache:
            el = {int(e): self.tab.eligible(self.d, e, H) for e in self.pool}
            self.cache[H] = (el, np.array([e for e in self.pool if len(el[int(e)])], np.int64))
        return self.cache[H]

    def fall_eligible(self, H):
        """Per fall window: eligible t' (valid[t'..t'+H]) in [t, t + 32 - H]; windows without one are dropped."""
        if H not in self.fall_cache:
            fe, ft, p = self.fall
            el = []
            for e, t in zip(fe, ft):
                ts = np.arange(max(1, t), t + FALL_L - H + 1)
                ts = ts[ts <= self.d.lengths[e] - H - 1]
                el.append(ts[self.tab.run[self.d.offsets[e] + ts] >= H + 1])
            keep = np.array([len(x) > 0 for x in el])
            self.fall_cache[H] = (fe[keep], [x for x, k in zip(el, keep) if k], p[keep] / p[keep].sum())
        return self.fall_cache[H]

    def pick(self, B, H):
        el, pool = self.eligible(H)
        n_f = int(round(B * self.fall_frac)) if self.fall is not None else 0
        es = self.rng.choice(pool, B - n_f)
        ts = np.array([el[int(e)][self.rng.integers(len(el[int(e)]))] for e in es], np.int64)
        if n_f:
            fe, fts, p = self.fall_eligible(H)
            i = self.rng.choice(len(fe), n_f, p=p)
            es = np.concatenate([es, fe[i]])
            ts = np.concatenate([ts, [fts[k][self.rng.integers(len(fts[k]))] for k in i]]).astype(np.int64)
        return es, ts

    def batch(self, es, ts, H, dev):
        d, tab = self.d, self.tab
        idx = d.offsets[es] + ts
        steps = idx[:, None] + np.arange(1, H + 1)[None]
        acts = d.actions[(d.act_offsets[es] + ts)[:, None] + np.arange(H)[None]].astype(np.float32)
        f = lambda x: to_dev(x, dev)
        return dict(q=f(tab.q[idx]), v=f(tab.v[idx]), a=f(acts), tgt=f(tab.s[steps]), st=f(tab.statics[es]),
                    e=f(self.e_all[es]), es=es, ts=ts)

    def sample(self, B, H, dev):
        es, ts = self.pick(B, H)
        return self.batch(es, ts, H, dev)


def dyn_rollout(dyn, b, H, sigma):
    """H-step open-loop rollout under the data actions; Huber(δ=1) on the standardised 8 features per step."""
    q, v = b["q"], b["v"]
    loss, feats = 0.0, []
    for h in range(H):
        q, v = dyn(q, v, b["a"][:, h], b["st"], b["e"])
        f = dyn.features(q, v)
        feats.append(f)
        loss = loss + F.huber_loss((f - b["tgt"][:, h]) / sigma, torch.zeros_like(f), delta=1.0)
    return loss / H, torch.stack(feats, 1)


def feat_rmse(f, t):
    """RMSE of predicted vs target 8-features: angle (both links pooled, wrapped), angular velocity (pooled), x."""
    ang = torch.cat([torch.atan2(f[:, 2], f[:, 3]) - torch.atan2(t[:, 2], t[:, 3]),
                     torch.atan2(f[:, 5], f[:, 6]) - torch.atan2(t[:, 5], t[:, 6])])
    ang = torch.remainder(ang + np.pi, 2 * np.pi) - np.pi
    w = torch.cat([f[:, 4] - t[:, 4], f[:, 7] - t[:, 7]])
    return dict(ang=ang.pow(2).mean().sqrt().item(), w=w.pow(2).mean().sqrt().item(),
                x=(f[:, 0] - t[:, 0]).pow(2).mean().sqrt().item())


def dyn_eval(dyn, b, hs=(1, 8, 16, 32, 64)):
    """Rollout RMSE at horizons hs, stratified by the start state: 'all', 'upright'
    (both |th| < 0.45 at the start) and 'other'; plus the trivial 1-step baseline q' = q + v dt, v' = v
    (its w RMSE is the label-noise floor of the backward-difference velocities)."""
    with torch.no_grad():
        _, feats = dyn_rollout(dyn, b, max(hs), dyn.sigma)
        th = torch.remainder(b["q"][:, 1:] + np.pi, 2 * np.pi) - np.pi
        up = (th.abs() < UPRIGHT).all(1)
        triv = dyn.features(b["q"] + b["v"] * M.DT, b["v"])
    out = {"n_upright": int(up.sum().item()), "n": len(up)}
    for name, m in (("all", torch.ones_like(up)), ("upright", up), ("other", ~up)):
        out[name] = {h: feat_rmse(feats[m, h - 1], b["tgt"][m, h - 1]) for h in hs} if m.any() else {}
        out[f"trivial_{name}"] = feat_rmse(triv[m], b["tgt"][m, 0]) if m.any() else {}
    return out


def h_ok_from(ev, ang_tol=0.15, x_tol=0.1):
    """Largest horizon with angle RMSE < 0.15 rad and x RMSE < 0.1 D.  `ev` is one stratum's {h: rmse} table."""
    ok = [h for h, r in sorted(ev.items()) if r["ang"] < ang_tol and r["x"] < x_tol]
    return max(ok) if ok else 0


def fmt_dyn_eval(ev):
    def row(tab):
        return " ".join(f"h{h}: ang {r['ang']:.3f} w {r['w']:.2f} x {r['x']:.3f} |" for h, r in tab.items())
    tv = ev["trivial_all"]
    return (f"all(n{ev['n']}) {row(ev['all'])} H_ok {h_ok_from(ev['all'])} || upright(n{ev['n_upright']}) {row(ev['upright'])} "
            f"H_ok {h_ok_from(ev['upright'])} || other {row(ev['other'])} H_ok {h_ok_from(ev['other'])} || "
            f"trivial h1 all ang {tv['ang']:.3f} w {tv['w']:.2f} x {tv['x']:.3f}")


def held_rollout_batch(d, tab, held, e_all, dev, H=64, stride=8):
    es, ts = [], []
    for e in held:
        el = tab.eligible(d, e, H, t_min=CT.DIAG_FRAMES - 1)
        for t in el[::stride]:
            es.append(e), ts.append(t)
    es, ts = np.array(es), np.array(ts)
    return TransitionSampler(d, tab, held, None, e_all).batch(es, ts, H, dev)


def push_table(dyn, d, tab, pool, e_all, dev, k_mad=6.0):
    """Design C': 1-step velocity residuals of the learned dynamics on the labelled episodes; residual vectors with
    |r| > k·MAD in any component -> work/push_table*.npz (a robustness-test disturbance set, not the official push)."""
    es, ts = [], []
    for e in pool:
        el = tab.eligible(d, e, 1)
        es.append(np.full(len(el), e)), ts.append(el)
    es, ts = np.concatenate(es), np.concatenate(ts)
    b = TransitionSampler(d, tab, pool, None, e_all).batch(es, ts, 1, dev)
    with torch.no_grad():
        q1, v1 = dyn(b["q"], b["v"], b["a"][:, 0], b["st"], b["e"])
    r = (v1 - b["tgt"][:, 0][:, [1, 4, 7]]).cpu().numpy()
    med = np.median(r, 0)
    mad = np.median(np.abs(r - med), 0)
    spike = (np.abs(r - med) > k_mad * mad).any(1)
    per_ep = np.array([int(spike[es == e].sum()) for e in pool])
    return dict(push=r[spike].astype(np.float32), mad=mad.astype(np.float32), k_mad=k_mad, per_episode=per_ep,
                episodes=np.asarray(pool), n_transitions=len(r))


def train_statedyn(a):
    d = D.Data(a.work)
    dev = torch.device(a.device)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    layout, enc, variant = load_encoder(a.ckpt, dev)
    tab = StateTable(d)
    pool = d.state_pool(a.episodes, labelled_only=a.labelled_only)
    lab, _ = d.heldout()
    held = lab[tab.leg_flag[lab] == 0]
    e_all = encode_all(d, enc, dev, np.arange(d.n_episodes))
    dyn = M.StateDynamics(w=a.width, use_e=a.use_e).to(dev)
    idx = np.concatenate([np.flatnonzero(tab.valid[d.offsets[e]:d.offsets[e + 1]]) + d.offsets[e] for e in pool])
    s = tab.s[idx]
    mu, sigma = s.mean(0), s.std(0)
    mu[list(M.SINCOS)], sigma[list(M.SINCOS)] = 0.0, 1.0
    nxt = idx[tab.run[idx] >= 2]
    dv = tab.v[nxt + 1] - tab.v[nxt]
    dyn.mu.copy_(torch.from_numpy(mu)), dyn.sigma.copy_(torch.from_numpy(sigma))
    dyn.dv_scale.copy_(torch.from_numpy(dv.std(0)))
    fall = fall_windows(d, pool, a.fall_true_weight) if a.fall_frac > 0 else None
    sampler = TransitionSampler(d, tab, pool, rng, e_all, fall=fall, fall_frac=a.fall_frac)
    if fall is not None:
        log(f"fall windows {len(fall[0])} (true-action weight {a.fall_true_weight}, share of batch {a.fall_frac})")
    hb = held_rollout_batch(d, tab, held, e_all, dev)
    sched = h_schedule(a.h_schedule)
    suffix = ("" if a.seed == 0 else f"_s{a.seed}") + ("" if a.use_e else "_noe") + ("_lab" if a.labelled_only else "") \
        + ("_ft" if a.fall_frac > 0 else "")
    out = a.out or os.path.join(a.work, f"ckpt_statedyn_{a.episodes}{suffix}.pt")
    opt = torch.optim.AdamW(dyn.parameters(), lr=a.lr, weight_decay=a.wd)
    log(f"statedyn: {len(pool)} episodes, {len(idx)} valid frames, {M.n_params(dyn):,} params, use_e {a.use_e}, "
        f"heldout rollout starts {len(hb['es'])}; dv_scale {dyn.dv_scale.cpu().numpy().round(3).tolist()}")
    t0 = time.time()
    ev = None
    for step in range(1, a.steps + 1):
        H = h_at(sched, step)
        cosine_lr(opt, step, a.steps, a.lr, a.lr_min)
        b = sampler.sample(a.batch, H, dev)
        loss, _ = dyn_rollout(dyn, b, H, dyn.sigma)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(dyn.parameters(), a.clip)
        opt.step()
        if step % 100 == 0 or step == 200:
            log(f"dyn step {step}/{a.steps} H {H} loss {loss.item():.5f} gn {gn.item():.2f} lr {opt.param_groups[0]['lr']:.2e} {eta(t0, step, a.steps)}")
        if step % a.eval_every == 0 or step == a.steps:
            dyn.eval()
            ev = dyn_eval(dyn, hb)
            dyn.train()
            log(f"dyn step {step} heldout rollout RMSE {fmt_dyn_eval(ev)}")
            torch.save(dict(dynamics=dyn.state_dict(), width=a.width, use_e=a.use_e, step=step, seed=a.seed,
                            dynamics_ckpt=a.ckpt, eval=ev, h_ok=h_ok_from(ev["upright"]), h_ok_all=h_ok_from(ev["all"]),
                            args=vars(a)), out)
    dyn.eval()
    lab_pool = np.flatnonzero(d.labelled & (tab.leg_flag == 0))
    pt = push_table(dyn, d, tab, lab_pool, e_all, dev, a.k_mad)
    pt_path = os.path.join(a.work, f"push_table{suffix}.npz")
    np.savez(pt_path, **pt)
    n = pt["per_episode"]
    mag = np.linalg.norm(pt["push"], axis=1)
    log(f"push_table: {len(pt['push'])} spikes / {pt['n_transitions']} transitions on {len(lab_pool)} labelled episodes; "
        f"per-episode mean {n.mean():.2f} median {np.median(n):.0f} max {n.max()}; MAD {pt['mad'].round(3).tolist()}; "
        f"|push| p50/90/100 {np.percentile(mag, [50, 90, 100]).round(2).tolist() if len(mag) else []}; "
        f"comp std {pt['push'].std(0).round(2).tolist() if len(mag) else []} -> {pt_path}")
    log("saved", out)


def statedyn_eval(a):
    """Re-evaluate a finished StateDynamics checkpoint with the stratified report and rewrite its h_ok fields."""
    d = D.Data(a.work)
    dev = torch.device(a.device)
    layout, enc, _ = load_encoder(a.ckpt, dev)
    tab = StateTable(d)
    lab, _ = d.heldout()
    held = lab[tab.leg_flag[lab] == 0]
    e_all = encode_all(d, enc, dev, np.arange(d.n_episodes))
    hb = held_rollout_batch(d, tab, held, e_all, dev)
    dyn, st = load_dyn(a.ckpt_dyn, dev)
    ev = dyn_eval(dyn, hb)
    log(f"[statedyn-eval {os.path.basename(a.ckpt_dyn)} step {st['step']} width {st['width']} use_e {st['use_e']}] {fmt_dyn_eval(ev)}")
    st.update(eval=ev, h_ok=h_ok_from(ev["upright"]), h_ok_all=h_ok_from(ev["all"]))
    torch.save(st, a.ckpt_dyn)
    log(f"  h_ok (upright starts, used for D2) {st['h_ok']}, h_ok_all {st['h_ok_all']} -> rewritten into {a.ckpt_dyn}")


def load_dyn(path, dev):
    st = torch.load(path, map_location="cpu", weights_only=False)   # our own ckpt (numpy arrays inside)
    dyn = M.StateDynamics(w=st["width"], use_e=st["use_e"])
    dyn.load_state_dict(st["dynamics"])
    dyn = dyn.to(dev).eval()
    for p in dyn.parameters():
        p.requires_grad_(False)
    return dyn, st


# -- D1: controller BC ------------------------------------------------------------------------------


class BCSampler:
    """Design §3.2 D1: half label states + N(0, sigma) (t >= 1, valid_t, a_t exists), half frozen-head outputs on
    the real ctx (t in [31, T-2]).  Returns s10 (B, 10), e (B, 64), a_t (B,)."""

    def __init__(self, d: D.Data, tab: StateTable, pool, rng, e_all, head, layout, sigma, dev):
        self.d, self.tab, self.rng, self.e_all, self.head, self.layout, self.dev = d, tab, rng, e_all, head, layout, dev
        self.sigma = torch.as_tensor(sigma, dtype=torch.float32, device=dev)
        self.lab = StateSampler(d, tab, pool, rng, e_all, t_min=1, t_max_off=2)
        self.ctx = StateSampler(d, tab, pool, rng, e_all, t_min=CT.DIAG_FRAMES - 1, t_max_off=2)
        self.gen = torch.Generator(device=dev).manual_seed(int(rng.integers(1 << 31)))

    def label_half(self, n, noise=True):
        es, ts = self.lab.pick(n)
        idx = self.d.offsets[es] + ts
        s = to_dev(self.tab.s10(self.d, idx, es), self.dev)
        if noise:
            s = s + torch.randn(s.shape, generator=self.gen, device=self.dev) * self.sigma
        return s, to_dev(self.e_all[es], self.dev), to_dev(act_at(self.d, es, ts), self.dev)

    def head_half(self, n):
        es, ts = self.ctx.pick(n)
        ctx = ctx_batch(self.d, self.e_all, es, ts, self.dev, self.layout)
        with torch.no_grad():
            s = self.head(*self.layout.unpack(ctx)[1:]).float()
        return s, to_dev(self.e_all[es], self.dev), to_dev(act_at(self.d, es, ts), self.dev)

    def sample(self, B):
        parts = [self.label_half(B // 2), self.head_half(B - B // 2)]
        return tuple(torch.cat([p[i] for p in parts]) for i in range(3))


def load_head(path, dev):
    st = torch.load(path, map_location="cpu", weights_only=False)   # our own ckpt (numpy arrays inside)
    head = M.StateHead(w=st["width"])
    head.load_state_dict(st["head"])
    head = head.to(dev).eval()
    for p in head.parameters():
        p.requires_grad_(False)
    return head, st


def train_ctrl_bc(a):
    d = D.Data(a.work)
    d.latents_to_ram()
    dev = torch.device(a.device)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    layout, enc, variant = load_encoder(a.ckpt, dev)
    head, hs = load_head(a.ckpt_head, dev)
    tab = StateTable(d)
    pool = d.state_pool(a.episodes)
    lab, _ = d.heldout()
    held = lab[tab.leg_flag[lab] == 0]
    e_all = encode_all(d, enc, dev, np.arange(d.n_episodes))
    ctrl = M.Controller(use_e=a.use_e).to(dev).train()
    sigma = hs["rmse"].copy()
    sigma[[3, 6]] = sigma[[2, 5]] = hs["rmse"][[3, 6]]      # sin/cos noise = their own RMSE (angle RMSE sits in slot 2/5)
    sampler = BCSampler(d, tab, pool, rng, e_all, head, layout, sigma, dev)
    hsamp = BCSampler(d, tab, held, np.random.default_rng(1), e_all, head, layout, sigma, dev)
    hb_lab, hb_head = hsamp.label_half(2048, noise=False), hsamp.head_half(2048)
    opt = torch.optim.AdamW(ctrl.parameters(), lr=a.lr, weight_decay=a.wd)
    out = a.out or os.path.join(a.work, f"ckpt_ctrl_bc_{a.episodes}.pt")
    log(f"ctrl-bc: {len(pool)} episodes, {M.n_params(ctrl):,} params, use_e {a.use_e}, noise sigma {sigma.round(3).tolist()}")
    t0 = time.time()
    for step in range(1, a.steps + 1):
        s, e, tgt = sampler.sample(a.batch)
        loss = F.huber_loss(ctrl(s, e), tgt, delta=HUBER_DELTA)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ctrl.parameters(), a.clip)
        opt.step()
        if step % 100 == 0 or step == 200:
            log(f"bc step {step}/{a.steps} loss {loss.item():.5f} {eta(t0, step, a.steps)}")
        if step % a.eval_every == 0 or step == a.steps:
            ctrl.eval()
            with torch.no_grad():
                m_lab = (ctrl(hb_lab[0], hb_lab[1]) - hb_lab[2]).abs().mean().item()
                m_head = (ctrl(hb_head[0], hb_head[1]) - hb_head[2]).abs().mean().item()
            ctrl.train()
            log(f"bc step {step} heldout open-loop MAE label-state {m_lab:.4f} head-output {m_head:.4f}")
            pol = M.StatePolicy(head, ctrl)
            torch.save(dict(policy=pol.state_dict(), head_width=hs["width"], use_e=a.use_e, variant=variant, step=step,
                            head_ckpt=a.ckpt_head, dynamics_ckpt=a.ckpt, noise_sigma=sigma, rmse=hs["rmse"],
                            mae=dict(label=m_lab, head=m_head), args=vars(a)), out)
    log("saved", out)


def load_policy(path, dev):
    st = torch.load(path, map_location="cpu", weights_only=False)   # our own ckpt (numpy arrays inside)
    pol = M.StatePolicy(M.StateHead(w=st["head_width"]), M.Controller(use_e=st["use_e"]))
    pol.load_state_dict(st["policy"])
    return pol.to(dev), st


# -- D2: closed loop in the state simulator -----------------------------------------------------------


class StartSampler:
    """Design §3.2 D2 training starts: half t=31 states (kind-balanced), half random valid frames; each with its
    episode's statics and e."""

    def __init__(self, d: D.Data, tab: StateTable, pool, rng, e_all):
        self.d, self.tab, self.rng, self.e_all = d, tab, rng, e_all
        t31 = np.array([e for e in pool if tab.valid[d.offsets[e] + CT.DIAG_FRAMES - 1]], np.int64)
        self.by_kind = {k: t31[tab.kind[t31] == k] for k in S.KINDS}
        self.by_kind = {k: v for k, v in self.by_kind.items() if len(v)}
        self.any = {int(e): np.flatnonzero(tab.valid[d.offsets[e]:d.offsets[e + 1]]) for e in pool}
        self.pool = np.array([e for e in pool if len(self.any[int(e)])], np.int64)

    def pick(self, B):
        n31 = B // 2
        kinds = self.rng.choice(list(self.by_kind), n31)
        es31 = np.array([self.rng.choice(self.by_kind[k]) for k in kinds], np.int64)
        ts31 = np.full(n31, CT.DIAG_FRAMES - 1)
        es = self.rng.choice(self.pool, B - n31)
        ts = np.array([self.any[int(e)][self.rng.integers(len(self.any[int(e)]))] for e in es])
        return np.concatenate([es31, es]), np.concatenate([ts31, ts])

    def sample(self, B, dev):
        es, ts = self.pick(B)
        return start_batch(self.d, self.tab, self.e_all, es, ts, dev)


def start_batch(d, tab, e_all, es, ts, dev):
    idx = d.offsets[es] + ts
    f = lambda x: to_dev(x, dev)
    return dict(q=f(tab.q[idx]), v=f(tab.v[idx]), st=f(tab.statics[es]), e=f(e_all[es]), es=es, ts=ts)


def push_sampler(push, rng, dev):
    """push_table rows (or the fixed +-2 rad/s on w1 when the table is empty) -> (n, 3) tensors."""
    push = np.asarray(push, np.float32)

    def draw(n):
        if len(push) == 0:
            v = np.zeros((n, 3), np.float32)
            v[:, 1] = rng.choice([-2.0, 2.0], n)
        else:
            v = push[rng.integers(len(push), size=n)]
        return to_dev(v, dev)
    return draw


def closed_loop_rollout(ctrl, dyn, b, H, sigma, gen, push_vec=None, push_t=None, w=(5.0, 1e-3, 0.01), noise=None,
                        events=None):
    """H steps of ctrl -> dyn from the start batch b.  Controller input = true features + N(0, sigma) (DART
    variant), push added to the velocity at step push_t before that step's position integration.
    K2 (`--k2`): `noise` dict(up, all) of (B, H, 10) replaces the N(0, sigma) draw, zone-conditioned: the `up` stream
    while the current state is upright, else `all`.  `events` dict(start, k (B, E) long, vec (B, E, 3)) are guideline
    pushes: an event fires at `start` only if the last 5 states (at least 5 observed) were all upright and
    start + k <= H, then adds vec / k for k steps (total dv kept); events["applied"], events["boundary_skip"] are
    written back.
    Returns (J, q_traj (B, H, 3), a_traj (B, H))."""
    w_x, w_v, w_a = w
    q, v = b["q"], b["v"]
    sig = torch.as_tensor(sigma, dtype=torch.float32, device=q.device)
    J, qs, acts = 0.0, [], []
    if events is not None:
        up_hist = [is_upright(q)]
        applied = torch.zeros_like(events["start"], dtype=torch.bool)
    for h in range(H):
        s10 = torch.cat([dyn.features(q, v), b["st"][:, :2]], 1)
        if noise is not None:
            s10 = s10 + torch.where(is_upright(q)[:, None], noise["up"][:, h], noise["all"][:, h])
        else:
            s10 = s10 + torch.randn(s10.shape, generator=gen, device=q.device) * sig
        a = ctrl(s10, b["e"])
        push = None
        if push_vec is not None:
            push = torch.where((push_t == h)[:, None], push_vec, torch.zeros_like(push_vec))
        if events is not None:
            ok = torch.stack(up_hist[-5:]).all(0) if len(up_hist) >= 5 else torch.zeros_like(up_hist[0])
            fits = events["start"] + events["k"] <= H
            applied = applied | ((events["start"] == h) & ok[:, None] & fits)
            on = applied & (events["start"] <= h) & (h < events["start"] + events["k"])
            push = (on[..., None] * events["vec"] / events["k"][..., None]).sum(1)
        q, v = dyn(q, v, a, b["st"], b["e"], push)
        if events is not None:
            up_hist.append(is_upright(q))
        cost = (1 - torch.cos(q[:, 1])) + (1 - torch.cos(q[:, 2])) + w_x * F.relu(q[:, 0].abs() - 0.5) ** 2 \
            + w_v * (v[:, 1] ** 2 + v[:, 2] ** 2) + w_a * a ** 2
        J = J + cost.mean()
        qs.append(q), acts.append(a)
    if events is not None:
        events["applied"] = applied
        events["boundary_skip"] = int(((events["start"] < H) & (events["start"] + events["k"] > H)).sum())
    return J / H, torch.stack(qs, 1), torch.stack(acts, 1)


def is_upright(q):
    return (torch.remainder(q[:, 1:] + np.pi, 2 * np.pi) - np.pi).abs().lt(UPRIGHT).all(1)


# -- K2: guideline pushes, real head-residual blocks, paired D2' ----------


def k2_events(push, n, rng, dev, first, gap=None, steps=None, p_push=1.0, k_max=3):
    """Push events (B, E): first start uniform in `first` = (lo, hi) inclusive; with `gap` = (lo, hi), further starts
    every U[gap] steps while < steps.  Duration k ~ U{1..k_max}; vector = push_table row (zero with prob 1 - p_push)."""
    starts = [rng.integers(first[0], first[1] + 1, n)]
    if gap is not None:
        while True:
            nxt = starts[-1] + rng.integers(gap[0], gap[1] + 1, n)
            if (nxt >= steps).all():
                break
            starts.append(nxt)
    st = np.stack(starts, 1)
    if steps is not None:
        st = np.where(st >= steps, steps, st)                       # never fires
    vec = push[rng.integers(len(push), size=st.shape)] * (rng.random(st.shape) < p_push)[..., None]
    f = lambda x, t: torch.from_numpy(np.ascontiguousarray(x)).to(dev, t)
    return dict(start=f(st, torch.long), k=f(rng.integers(1, k_max + 1, st.shape), torch.long), vec=f(vec, torch.float32))


def head_residual_segments(d, tab, e_all, head, layout, dev, episodes):
    """Head residuals s10_hat - s10 on the heldout episodes as contiguous segments: "all" = runs of consecutive valid
    t >= 31 frames (cut at flags); "upright" = those runs cut further where the label leaves upright (both angles < 0.45)."""
    seg = {"upright": [], "all": []}
    for e in episodes:
        lo, T = d.offsets[e], d.lengths[e]
        ts = np.flatnonzero(tab.valid[lo + 31:lo + T]) + 31
        if len(ts) == 0:
            continue
        p = []
        for s0 in range(0, len(ts), 1024):
            ctx = ctx_batch(d, e_all, np.full(len(ts[s0:s0 + 1024]), e), ts[s0:s0 + 1024], dev, layout)
            with torch.no_grad():
                p.append(head(*layout.unpack(ctx)[1:]).float().cpu().numpy())
        r = (np.concatenate(p) - tab.s10(d, lo + ts, np.full(len(ts), e))).astype(np.float32)
        up = (np.abs(S.wrap(tab.q[lo + ts, 1:])) < UPRIGHT).all(1)
        for run in np.split(np.arange(len(ts)), np.flatnonzero(np.diff(ts) != 1) + 1):
            seg["all"].append(r[run])
            edges = np.flatnonzero(np.diff(np.r_[0, up[run].astype(np.int8), 0]))
            seg["upright"] += [r[run][a:b] for a, b in zip(edges[::2], edges[1::2])]
    return seg


def residual_stream(segs, n, H, rng, dev):
    """n streams of H residuals built from contiguous pieces: a segment drawn with probability proportional to its
    length, a uniform start inside it, read to the segment end; a new piece starts at every segment end."""
    p = np.array([len(x) for x in segs], np.float64)
    p /= p.sum()
    out = np.zeros((n, H, 10), np.float32)
    for i in range(n):
        h = 0
        while h < H:
            sg = segs[rng.choice(len(segs), p=p)]
            piece = sg[rng.integers(len(sg)):][:H - h]
            out[i, h:h + len(piece)] = piece
            h += len(piece)
    return torch.from_numpy(out).to(dev)


def residual_noise(segs, n, H, rng, dev):
    """Zone-conditioned noise for closed_loop_rollout: dict(up = upright-pool stream, all = all-pool stream)."""
    return dict(up=residual_stream(segs["upright"], n, H, rng, dev), all=residual_stream(segs["all"], n, H, rng, dev))


def d2p_k2(ctrl, dyn, sel, kinds, push, series, seeds=(0, 1, 2), steps=CTRL_STEPS, w=(5.0, 1e-3, 0.01)):
    """D2' under K2: every start, 512 steps, guideline pushes (first 100-140, then every 40-100, 1-3 steps) and real
    residual-block noise (zone-conditioned); seeds 0..2.  -> per-start u (n_start,) averaged over seeds, push
    scheduled / applied / skipped at the rollout boundary."""
    dev = sel["q"].device
    B = len(kinds)
    u, n_sched, n_app, n_skip = [], 0, 0, 0
    for sd in seeds:
        rng = np.random.default_rng(sd)
        ev = k2_events(push, B, rng, dev, (100, 140), (40, 100), steps)
        nz = residual_noise(series, B, steps, rng, dev)
        with torch.no_grad():
            _, qs, _ = closed_loop_rollout(ctrl, dyn, sel, steps, np.zeros(10, np.float32), None, w=w, noise=nz, events=ev)
        u.append(upright_runs(qs).mean(1) * 100)
        n_sched += int((ev["start"] < steps).sum())
        n_app += int(ev["applied"].sum())
        n_skip += ev["boundary_skip"]
    return np.mean(u, 0), n_sched, n_app, n_skip


def k2_summary(u, kinds, es):
    """Kind means, kind-balanced mean (selection metric) and per-episode means (for paired CIs)."""
    r = {k: float(u[kinds == k].mean()) for k in S.KINDS if (kinds == k).any()}
    r["balanced"] = float(np.mean([r[k] for k in S.KINDS if k in r]))
    r["all"] = float(u.mean())
    return r


def balanced_ci(u_new, u_ref, kinds, es, n_boot=2000, seed=0):
    """Kind-balanced mean difference (new - ref) with an episode bootstrap 95 % interval (episodes resampled with
    replacement, all their starts kept)."""
    eps = np.unique(es)
    idx = {e: np.flatnonzero(es == e) for e in eps}
    diff = k2_summary(u_new, kinds, es)["balanced"] - k2_summary(u_ref, kinds, es)["balanced"]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        sel = np.concatenate([idx[e] for e in rng.choice(eps, len(eps))])
        k = kinds[sel]
        if not all((k == kk).any() for kk in S.KINDS):
            continue
        bs.append(np.mean([(u_new[sel][k == kk] - u_ref[sel][k == kk]).mean() for kk in S.KINDS]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(diff=float(diff), lo=float(lo), hi=float(hi), n_ep=int(len(eps)))


def paired_ci(u_new, u_ref, es, mask):
    """Episode-paired difference (new - ref) over starts in mask: mean of per-episode mean differences, SE, 95 % CI."""
    eps = np.unique(es[mask])
    dif = np.array([(u_new - u_ref)[mask & (es == e)].mean() for e in eps])
    se = dif.std(ddof=1) / np.sqrt(len(dif)) if len(dif) > 1 else float("nan")
    return dict(diff=float(dif.mean()), se=float(se), lo=float(dif.mean() - 1.96 * se), hi=float(dif.mean() + 1.96 * se),
                n_ep=int(len(eps)))


def upright_runs(q_traj, run=N_RUN):
    """u_t (B, H): |wrap th1|, |wrap th2| < 0.45 inside a run of >= 5 consecutive steps (rules' definition)."""
    th = torch.remainder(q_traj[:, :, 1:] + np.pi, 2 * np.pi) - np.pi
    ok = (th.abs() < UPRIGHT).all(-1).cpu().numpy().astype(np.float32)
    return np.stack([SC.upright_proxy(row, 0.5, run) for row in ok])


def selection_set(d, tab, e_all, dev, seed=2, n_rand=50):
    """Design §5 D2': heldout 60 t=31 states (kind by episode label) + n_rand random valid frames per state kind
    (seed 2) from the same heldout episodes -> start batch + kind labels."""
    lab, unl = d.heldout()
    held = np.concatenate([lab, unl])
    held = held[tab.leg_flag[held] == 0]
    es = np.array([e for e in held if tab.valid[d.offsets[e] + CT.DIAG_FRAMES - 1]], np.int64)
    ts = np.full(len(es), CT.DIAG_FRAMES - 1)
    kinds = list(tab.kind[es])
    rng = np.random.default_rng(seed)
    idx_all = np.concatenate([np.flatnonzero(tab.valid[d.offsets[e]:d.offsets[e + 1]]) + d.offsets[e] for e in held])
    ep_of = np.concatenate([np.full(int(tab.valid[d.offsets[e]:d.offsets[e + 1]].sum()), e) for e in held])
    sk = state_kind(tab.q[idx_all, 1], tab.q[idx_all, 2])
    for k in S.KINDS:
        cand = np.flatnonzero(sk == k)
        pick = rng.choice(cand, min(n_rand, len(cand)), replace=False)
        es = np.concatenate([es, ep_of[pick]])
        ts = np.concatenate([ts, idx_all[pick] - d.offsets[ep_of[pick]]])
        kinds += [k] * len(pick)
    return start_batch(d, tab, e_all, es, ts, dev), np.array(kinds)


def d2p_eval(ctrl, dyn, sel, kinds, sigma, push, seed=0, steps=CTRL_STEPS, w=(5.0, 1e-3, 0.01)):
    """Closed-loop S_ctrl proxy in the state simulator: every start twice (no push / one push at a uniform step),
    512 steps; 100 x mean u_t per (kind, push) cell and per push-magnitude bin (0-50 / 50-90 / 90-100 %)."""
    dev = sel["q"].device
    B = len(kinds)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    b = {k: (torch.cat([v, v]) if torch.is_tensor(v) else np.concatenate([v, v])) for k, v in sel.items()}
    draw = push_sampler(push, rng, dev)
    pv = torch.cat([torch.zeros(B, 3, device=dev), draw(B)])
    pt = torch.from_numpy(np.concatenate([np.full(B, -1), rng.integers(0, steps, B)])).to(dev)
    with torch.no_grad():
        J, qs, acts = closed_loop_rollout(ctrl, dyn, b, steps, sigma, gen, pv, pt, w)
    u = upright_runs(qs).mean(1) * 100
    res = {"J": J.item(), "n": B}
    for k in S.KINDS:
        m = kinds == k
        if m.any():
            res[f"{k}_nopush"] = float(u[:B][m].mean())
            res[f"{k}_push"] = float(u[B:][m].mean())
            res[f"n_{k}"] = int(m.sum())
    res["all_nopush"], res["all_push"] = float(u[:B].mean()), float(u[B:].mean())
    res["mean"] = float(np.mean([res[f"{k}_{p}"] for k in S.KINDS for p in ("nopush", "push") if f"{k}_{p}" in res]))
    mag = pv[B:].norm(dim=1).cpu().numpy()
    if len(mag) and mag.max() > 0:
        q50, q90 = np.percentile(mag, [50, 90])
        bins = [("push_bin_0_50", mag <= q50), ("push_bin_50_90", (mag > q50) & (mag <= q90)), ("push_bin_90_100", mag > q90)]
        for name, m in bins:
            if m.any():
                res[name] = float(u[B:][m].mean())
    return res


def fmt_d2p(r):
    cells = " ".join(f"{k}:{r.get(f'{k}_nopush', float('nan')):.1f}/{r.get(f'{k}_push', float('nan')):.1f}(n{r.get(f'n_{k}', 0)})"
                     for k in S.KINDS)
    bins = " ".join(f"{b}:{r[b]:.1f}" for b in ("push_bin_0_50", "push_bin_50_90", "push_bin_90_100") if b in r)
    return f"mean {r['mean']:.1f} | nopush/push by kind {cells} | {bins} | J {r['J']:.3f}"


def train_ctrl_cl(a):
    d = D.Data(a.work)
    d.latents_to_ram()
    dev = torch.device(a.device)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    layout, enc, variant = load_encoder(a.ckpt, dev)
    pol, ps = load_policy(a.ckpt_policy, dev)
    head, ctrl = pol.head.eval(), pol.ctrl.train()
    for p in head.parameters():
        p.requires_grad_(False)
    dyn, ds = load_dyn(a.ckpt_dyn, dev)
    dyn2, _ = load_dyn(a.ckpt_dyn2, dev)
    tab = StateTable(d)
    pool = d.state_pool(a.episodes)
    e_all = encode_all(d, enc, dev, np.arange(d.n_episodes))
    sigma = ps["noise_sigma"]
    push = np.load(a.push_table)["push"]
    draw = push_sampler(push, rng, dev)
    starts = StartSampler(d, tab, pool, rng, e_all)
    bc = BCSampler(d, tab, pool, rng, e_all, head, layout, sigma, dev)
    sel, kinds = selection_set(d, tab, e_all, dev)
    if a.k2:
        lab, unl = d.heldout()
        held = np.concatenate([lab, unl])
        series = head_residual_segments(d, tab, e_all, head, layout, dev, held[tab.leg_flag[held] == 0])
        es_sel = np.asarray(sel["es"])
        ref = {"BC (init)": ctrl}
        for p in a.ref_policy:
            ref[os.path.basename(p)] = load_policy(p, dev)[0].ctrl.eval()
        ref_u = {}
        for k, c in ref.items():
            c.eval()
            u, ns, na, nk = d2p_k2(c, dyn2, sel, kinds, push, series)
            ref_u[k] = u
            log(f"ctrl-cl K2 D2'(C2) {k}: {k2_summary(u, kinds, es_sel)} push scheduled {ns} applied {na} boundary-skipped {nk}")
        ctrl.train()
        log(f"ctrl-cl K2: residual segments upright {len(series['upright'])} ({sum(map(len, series['upright']))} frames), "
            f"all {len(series['all'])} ({sum(map(len, series['all']))} frames); selection starts {len(kinds)} from {len(np.unique(es_sel))} episodes")
    h_ok = int(ds["h_ok"]) if a.h_max is None else a.h_max
    h_last = min(64, h_ok)
    sched = [(16, 5000), (32, 12000), (h_last, a.steps)] if h_last >= 32 else [(min(8, h_last), 8000), (h_last, a.steps)]
    w = (a.w_x, a.w_v, a.w_a)
    opt = torch.optim.AdamW(ctrl.parameters(), lr=a.lr, weight_decay=a.wd)
    out = a.out or os.path.join(a.work, f"ckpt_ctrl_cl_{a.episodes}.pt")
    base = d2p_eval(ctrl, dyn2, sel, kinds, sigma, push, seed=0, w=w)
    base_c = d2p_eval(ctrl, dyn, sel, kinds, sigma, push, seed=0, w=w)
    score0 = k2_summary(ref_u["BC (init)"], kinds, es_sel)["balanced"] if a.k2 else base["mean"]   # K2: selection metric
    log(f"ctrl-cl: {len(pool)} episodes, H schedule {sched} (H_ok {h_ok}), push table {len(push)} rows, selection set {len(kinds)} "
        f"({ {k: int((kinds == k).sum()) for k in S.KINDS} }), w {w}, lambda_bc {a.lam_bc}")
    log(f"ctrl-cl step 0 (D1 ckpt) legacy D2'(C2) {fmt_d2p(base)}")
    log(f"ctrl-cl step 0 (D1 ckpt) legacy D2'(C)  {fmt_d2p(base_c)}")
    log(f"ctrl-cl step 0 (D1 ckpt) selection score {score0:.2f}")
    best = dict(step=0, score=score0)
    torch.save(dict(policy=pol.state_dict(), head_width=ps["head_width"], use_e=ps["use_e"], variant=variant, step=0,
                    head_ckpt=ps["head_ckpt"], dynamics_ckpt=a.ckpt, dyn_ckpt=a.ckpt_dyn, dyn2_ckpt=a.ckpt_dyn2,
                    noise_sigma=sigma, rmse=ps["rmse"], d2p=base, d2p_c=base_c, args=vars(a)), out)
    hist = [dict(step=0, c2=base["mean"], c=base_c["mean"], up_c2=base.get("upright_nopush"), upp_c2=base.get("upright_push"),
                 score=score0)]
    t0 = time.time()
    for step in range(1, a.steps + 1):
        H = h_at(sched, step)
        b = starts.sample(a.batch, dev)
        n_push = a.batch
        if a.k2:
            ev = k2_events(push, n_push, rng, dev, (5, H - 3), p_push=0.5)
            nz = residual_noise(series, n_push, H, rng, dev)
            iid = torch.randn(nz["up"].shape, generator=gen, device=dev) * torch.as_tensor(sigma, dtype=torch.float32, device=dev)
            blk = torch.rand(n_push, 1, 1, generator=gen, device=dev) < 0.5
            nz = {k: torch.where(blk, v, iid) for k, v in nz.items()}
            J, qs, acts = closed_loop_rollout(ctrl, dyn, b, H, sigma, gen, w=w, noise=nz, events=ev)
            n_s, n_a = int((ev["vec"].abs().sum(-1) > 0).sum()), int((ev["applied"] & (ev["vec"].abs().sum(-1) > 0)).sum())
        else:
            pv = draw(n_push) * (torch.rand(n_push, 1, generator=gen, device=dev) < 0.5).float()
            pt = torch.randint(0, H, (n_push,), generator=gen, device=dev)
            J, qs, acts = closed_loop_rollout(ctrl, dyn, b, H, sigma, gen, pv, pt, w)
        s, e, tgt = bc.sample(a.bc_batch)
        l_bc = F.huber_loss(ctrl(s, e), tgt, delta=HUBER_DELTA)
        loss = J + a.lam_bc * l_bc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(ctrl.parameters(), a.clip)
        opt.step()
        if step % 100 == 0 or step == 200:
            u = upright_runs(qs.detach()).mean() * 100
            log(f"cl step {step}/{a.steps} H {H} J {J.item():.4f} bc {l_bc.item():.4f} u {u:.1f} gn {gn.item():.2f} {eta(t0, step, a.steps)}"
                + (f" push scheduled {n_s} applied {n_a}" if a.k2 else ""))
        if step % a.eval_every == 0 or step == a.steps:
            ctrl.eval()
            r2 = d2p_eval(ctrl, dyn2, sel, kinds, sigma, push, seed=0, w=w)
            r1 = d2p_eval(ctrl, dyn, sel, kinds, sigma, push, seed=0, w=w)
            score, k2 = r2["mean"], None
            if a.k2:
                u, ns, na, nk = d2p_k2(ctrl, dyn2, sel, kinds, push, series)
                ks = k2_summary(u, kinds, es_sel)
                up = kinds == "upright"
                cis = {f"{k}|{m}": paired_ci(u, ru, es_sel, mk) for k, ru in ref_u.items()
                       for m, mk in (("upright", up), ("all", np.ones_like(up)))}
                bal = {k: balanced_ci(u, ru, kinds, es_sel) for k, ru in ref_u.items()}
                log(f"cl step {step} K2 D2'(C2) {ks} push scheduled {ns} applied {na} boundary-skipped {nk}")
                for k, c in cis.items():
                    log(f"cl step {step} K2 paired (new - {k}): diff {c['diff']:+.2f} SE {c['se']:.2f} 95% CI [{c['lo']:+.2f}, {c['hi']:+.2f}] n_ep {c['n_ep']}")
                for k, c in bal.items():
                    log(f"cl step {step} K2 balanced (new - {k}): diff {c['diff']:+.2f} bootstrap 95% CI [{c['lo']:+.2f}, {c['hi']:+.2f}] n_ep {c['n_ep']}")
                score, k2 = ks["balanced"], dict(summary=ks, ci=cis, balanced_ci=bal, u=u)
            ctrl.train()
            log(f"cl step {step} legacy D2'(C2) {fmt_d2p(r2)}")
            log(f"cl step {step} legacy D2'(C)  {fmt_d2p(r1)}")
            hist.append(dict(step=step, c2=r2["mean"], c=r1["mean"], up_c2=r2.get("upright_nopush"), upp_c2=r2.get("upright_push"),
                             score=score))
            ck = dict(policy=pol.state_dict(), head_width=ps["head_width"], use_e=ps["use_e"], variant=variant, step=step,
                      head_ckpt=ps["head_ckpt"], dynamics_ckpt=a.ckpt, dyn_ckpt=a.ckpt_dyn, dyn2_ckpt=a.ckpt_dyn2,
                      noise_sigma=sigma, rmse=ps["rmse"], d2p=r2, d2p_c=r1, k2=k2, hist=hist, args=vars(a))
            torch.save(ck, out.replace(".pt", "_last.pt"))
            if score > best["score"]:
                best = dict(step=step, score=score)
                torch.save(ck, out)
                log(f"cl step {step} new best selection score {score:.2f} -> {out}")
    log(f"ctrl-cl done: best step {best['step']} selection score {best['score']:.2f} (step 0 {score0:.2f}); "
        f"C-ranked best step {max(hist, key=lambda h: h['c'])['step']}; history {[(h['step'], round(h['c2'], 1), round(h['c'], 1)) for h in hist]}")
    log("saved", out)


if __name__ == "__main__":
    main()
