"""memmap / index loading, split, backgrounds, latent precompute, stage-0 analysis.

    python src/data.py memmap|backgrounds|split|warm|latents|analysis [--work work]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(ROOT, "track3-kit")
WORK = os.path.join(ROOT, "work")
if KIT not in sys.path:
    sys.path.insert(0, KIT)

from wam import contract as CT                                        # noqa: E402
from wam import package as PK                                         # noqa: E402

C, G = CT.C_GRID, CT.GRID
N_WINDOW = 8
D_E = 64
S103_FIRST_ID = 400


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Data:
    """frames memmap + index (+ backgrounds, latents, pseudo actions, split when present).
    Actions are stored flat with T-1 per episode: the action index of frame `offsets[e]` is `offsets[e] - e`."""

    def __init__(self, work: str = WORK):
        self.work = work
        self.frames = np.load(os.path.join(work, "frames.npy"), mmap_mode="r")
        idx = np.load(os.path.join(work, "frames_index.npz"))
        self.offsets = idx["offsets"].astype(np.int64)
        self.actions_true = idx["actions"].astype(np.float32)
        self.labelled = idx["labelled"].astype(bool)
        self.ids = idx["episode_ids"].astype(np.int64)
        self.n_episodes = len(self.offsets) - 1
        self.lengths = np.diff(self.offsets)
        self.act_offsets = self.offsets - np.arange(self.n_episodes + 1)
        self.actions = self.actions_true
        p = os.path.join(work, "actions_pseudo.npy")
        if os.path.exists(p):
            self.actions_pseudo = np.load(p).astype(np.float32)
            self.actions = np.where(np.isnan(self.actions_true), self.actions_pseudo, self.actions_true)
        p = os.path.join(work, "backgrounds.npy")
        self.backgrounds = np.load(p, mmap_mode="r") if os.path.exists(p) else None
        p = os.path.join(work, "latents_f16.npy")
        self.latents = np.load(p, mmap_mode="r") if os.path.exists(p) else None
        p = os.path.join(work, "split.json")
        self.split = json.load(open(p)) if os.path.exists(p) else None
        p = os.path.join(work, "states.npy")
        self.states = np.load(p, mmap_mode="r") if os.path.exists(p) else None
        p = os.path.join(work, "states_episodes.npz")
        self.states_ep = dict(np.load(p)) if os.path.exists(p) else None
        self.latents_t = None

    def latents_to_ram(self):
        """Copy latents_f16.npy (34 GB) into process memory: the v2 ctx samplers read ~2,000 random 8-grid slices
        per step and memmap page faults make that 0.3-0.4 s per batch on the shared server."""
        import torch
        t0 = time.time()
        arr = np.empty(self.latents.shape, self.latents.dtype)
        step = 1 << 15
        for s in range(0, len(arr), step):
            arr[s:s + step] = self.latents[s:s + step]
        self.latents = arr
        self.latents_t = torch.from_numpy(arr)                     # zero-copy view for torch.index_select gathers
        log(f"latents in RAM: {arr.nbytes / 1e9:.1f} GB in {time.time() - t0:.0f} s")

    # -- per-episode views --------------------------------------------------------------
    def ep_actions(self, e: int, pseudo: bool = False) -> np.ndarray:
        lo = self.act_offsets[e]
        src = self.actions_pseudo if pseudo else self.actions
        return src[lo:lo + self.lengths[e] - 1]

    def ep_frames(self, e: int, lo: int = 0, hi: int | None = None) -> np.ndarray:
        s = self.offsets[e]
        hi = self.lengths[e] if hi is None else hi
        return np.asarray(self.frames[s + lo:s + hi])

    def ep_latents(self, e: int, lo: int = 0, hi: int | None = None) -> np.ndarray:
        s = self.offsets[e]
        hi = self.lengths[e] if hi is None else hi
        return np.asarray(self.latents[s + lo:s + hi])

    def ep_index(self, episode_id: int) -> int:
        return int(np.flatnonzero(self.ids == episode_id)[0])

    def ep_states(self, e: int) -> dict:
        """Labelled state of episode e in D units (design §2.1), positions Savitzky-Golay smoothed (`states.smooth`):
        x, th1, th2, flag, v (T, 3) backward differences of the smoothed positions,
        valid (T,), statics L1, L2, cart_w (D), kind, leg_flag and s (T, 8) = [x, vx, sin1, cos1, w1, sin2, cos2, w2]."""
        import states as S
        ep = self.states_ep
        st = np.asarray(self.states[self.offsets[e]:self.offsets[e + 1]], np.float64)
        Dpx, c = ep["D_px"][e], ep["c_rail"][e]
        x = (st[:, 0] - c) / Dpx
        flag = st[:, 3]
        x, th1, th2 = S.smooth(np.stack([x, st[:, 1], st[:, 2]], 1), flag).T
        v, valid = S.velocities(np.stack([x, th1, th2], 1), flag)
        s = np.stack([x, v[:, 0], np.sin(th1), np.cos(th1), v[:, 1], np.sin(th2), np.cos(th2), v[:, 2]], 1)
        return dict(x=x, th1=th1, th2=th2, flag=flag, v=v, valid=valid, s=s.astype(np.float32),
                    L1=float(ep["L1_px"][e] / Dpx), L2=float(ep["L2_px"][e] / Dpx), cart_w=float(ep["cart_w_px"][e] / Dpx),
                    kind=str(ep["kind"][e]), leg_flag=int(ep["leg_flag"][e]))

    def state_pool(self, which: str = "train", labelled_only: bool = False) -> np.ndarray:
        """`episodes(which)` minus leg_flag = 1 episodes (design §2.2 step 0')."""
        pool = self.episodes(which, labelled_only=labelled_only)
        return pool[self.states_ep["leg_flag"][pool] == 0]

    # -- episode pools ---------------------------------------------------------------------
    def heldout(self) -> tuple:
        lab = np.array([self.ep_index(i) for i in self.split["heldout_labelled"]], np.int64)
        unl = np.array([self.ep_index(i) for i in self.split["heldout_unlabelled"]], np.int64)
        return lab, unl

    def episodes(self, which: str = "train", s103_only: bool = False, labelled_only: bool = False) -> np.ndarray:
        pool = np.arange(self.n_episodes)
        if which == "train":
            lab, unl = self.heldout()
            pool = np.setdiff1d(pool, np.concatenate([lab, unl]))
        if s103_only:
            pool = pool[self.ids[pool] >= S103_FIRST_ID]
        if labelled_only:
            pool = pool[self.labelled[pool]]
        return pool


# -- stage 0 products ------------------------------------------------------------------------


def make_memmap(a):
    PK.to_memmap(os.path.join(KIT, "dataset"), os.path.join(a.work, "frames.npy"), log=log)


def make_backgrounds(a):
    """Per-episode temporal median of 64 evenly spaced frames -> uint8 (N_ep, R, R, 3)."""
    d = Data(a.work)
    bg = np.lib.format.open_memmap(os.path.join(a.work, "backgrounds.npy"), mode="w+", dtype=np.uint8,
                                   shape=(d.n_episodes, CT.RES, CT.RES, 3))
    for e in range(d.n_episodes):
        sel = np.linspace(0, d.lengths[e] - 1, 64).astype(np.int64)
        fr = np.stack([d.frames[d.offsets[e] + t] for t in sel])
        bg[e] = np.median(fr, axis=0).astype(np.uint8)
        if (e + 1) % 100 == 0:
            log(f"  backgrounds: {e + 1}/{d.n_episodes}")
    bg.flush()


def make_split(a):
    """Held-out: 20 labelled (4 from ids < 400, 16 from ids >= 400 -- part A/B are not identifiable by id)
    + 40 unlabelled.  Written as episode ids."""
    d = Data(a.work)
    rng = np.random.default_rng(a.seed)
    lab_old = d.ids[d.labelled & (d.ids < S103_FIRST_ID)]
    lab_new = d.ids[d.labelled & (d.ids >= S103_FIRST_ID)]
    unl = d.ids[~d.labelled]
    n_old = a.n_labelled * 40 // 200
    hl = np.concatenate([rng.choice(lab_old, n_old, replace=False),
                         rng.choice(lab_new, a.n_labelled - n_old, replace=False)])
    hu = rng.choice(unl, a.n_unlabelled, replace=False)
    out = dict(heldout_labelled=sorted(int(i) for i in hl), heldout_unlabelled=sorted(int(i) for i in hu), seed=a.seed)
    json.dump(out, open(os.path.join(a.work, "split.json"), "w"), indent=1)
    log("split:", out)


def warm(a):
    """Read the memmaps once, sequentially, so they sit in the page cache."""
    for name in a.files:
        arr = np.load(os.path.join(a.work, name), mmap_mode="r")
        t0 = time.time()
        n = 0
        step = max(1, (1 << 28) // int(np.prod(arr.shape[1:]) * arr.dtype.itemsize))
        for s in range(0, len(arr), step):
            n += np.array(arr[s:s + step]).nbytes
        log(f"warmed {name}: {n / 1e9:.1f} GB in {time.time() - t0:.0f} s")


def make_latents(a):
    """Selected stem encoder over every frame -> work/latents_f16.npy (N_frames, C, g, g) float16."""
    import torch
    import model as M
    d = Data(a.work)
    dev = torch.device(a.device)
    stem = M.load_stem(a.stem).to(dev).eval()
    out = np.lib.format.open_memmap(os.path.join(a.work, "latents_f16.npy"), mode="w+", dtype=np.float16,
                                    shape=(len(d.frames), C, G, G))
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(d.frames), a.batch):
            x = torch.from_numpy(np.array(d.frames[s:s + a.batch])).to(dev).permute(0, 3, 1, 2).float() / 255.0
            z = stem.encoder(x)
            out[s:s + a.batch] = z.half().cpu().numpy()
            if (s // a.batch) % 200 == 0:
                log(f"  latents: {s}/{len(d.frames)} ({time.time() - t0:.0f} s)")
    out.flush()
    bad = 0
    for s in range(0, len(out), 1 << 16):
        bad += int((~np.isfinite(out[s:s + (1 << 16)].astype(np.float32))).sum())
    log(f"latents done: shape {out.shape}, non-finite {bad}")


def analysis(a):
    """Stage-0 analysis -> work/analysis.json (heuristics; no family labels exist to validate against)."""
    import scoring as SC
    d = Data(a.work)
    lab = np.flatnonzero(d.labelled)
    first = np.stack([d.ep_actions(e)[:CT.DIAG_ACTIONS] for e in lab])          # (n_lab, 31)
    wave = np.median(first, axis=0)
    dev = np.abs(first - wave).max(axis=1)
    upright = dev > a.upright_thresh                                              # waveform mismatch
    wave = np.median(first[~upright], axis=0)
    dev = np.abs(first - wave).max(axis=1)
    upright = dev > a.upright_thresh
    old = lab[d.ids[lab] < S103_FIRST_ID]
    stats = {}
    for name, pool in (("old", old), ("new", lab[d.ids[lab] >= S103_FIRST_ID])):
        acts = np.concatenate([d.ep_actions(e) for e in pool])
        stats[name] = dict(n=int(len(pool)), mean=float(acts.mean()), std=float(acts.std()),
                           sat_frac=float((np.abs(acts) > 0.9).mean()),
                           upright_frac=float(upright[np.isin(lab, pool)].mean()))
    # ③ "pendulum above the rail" ratio r_t (scoring.rail_ratio) averaged over the last 100 frames (every 5th)
    tail, rails = [], []
    for e in range(d.n_episodes):
        bg = np.asarray(d.backgrounds[e])
        rail = SC.rail_row(bg)
        sel = np.arange(d.lengths[e] - 100, d.lengths[e], 5)
        tail.append(float(np.mean([SC.rail_ratio(SC.object_mask(d.frames[d.offsets[e] + t], bg), rail) for t in sel])))
        rails.append(rail)
        if (e + 1) % 200 == 0:
            log(f"  analysis tail: {e + 1}/{d.n_episodes}")
    tail = np.array(tail)
    hist, edges = np.histogram(tail, bins=20, range=(0.0, 1.0))
    r_thresh = otsu(tail)
    out = dict(waveform=wave.tolist(), upright_thresh=a.upright_thresh,
               upright_labelled_ids=[int(d.ids[e]) for e in lab[upright]], n_upright=int(upright.sum()),
               action_stats=stats, tail_up_hist=hist.tolist(), tail_up_edges=edges.tolist(), r_thresh=r_thresh,
               n_above_thresh=int((tail > r_thresh).sum()),
               tail_up_by_id={int(d.ids[e]): tail[e] for e in range(d.n_episodes)},
               rail_row_by_id={int(d.ids[e]): rails[e] for e in range(d.n_episodes)})
    json.dump(out, open(os.path.join(a.work, "analysis.json"), "w"))
    log(f"analysis: upright-start labelled {int(upright.sum())}/{len(lab)}; stats {stats}; tail r_t hist {hist.tolist()}; "
        f"Otsu r_thresh {r_thresh:.3f}, episodes above {int((tail > r_thresh).sum())}")


def make_states(a):
    """Stage A: colour-geometry labels for every frame -> work/states.npy, work/states_episodes.npz,
    then the §5 A ①-⑤ statistics and overlay PNGs."""
    import states as S
    d = Data(a.work)
    states, ep = S.label_all(d, a.workers, log)
    np.save(os.path.join(a.work, "states.npy"), states)
    np.savez(os.path.join(a.work, "states_episodes.npz"), **ep)
    d = Data(a.work)
    states_report(d, a)


def states_report(d: Data, a):
    import states as S
    ep = d.states_ep
    flag = np.asarray(d.states[:, 3])
    n_fr = d.lengths.astype(np.float64)
    rng = np.random.default_rng(1)
    sel = np.sort(rng.choice(d.n_episodes, 100, replace=False))
    for name, pool in (("A① 100 episodes (seed 1)", sel), ("all 2000", np.arange(d.n_episodes))):
        fr = np.concatenate([np.arange(d.offsets[e], d.offsets[e + 1]) for e in pool])
        log(f"[states {name}] frames {int(n_fr[pool].sum())} ok {ep['n_ok'][pool].sum() / n_fr[pool].sum():.4f} "
            f"dot {ep['n_dot'][pool].sum() / max(1, ep['n_ok'][pool].sum()):.4f} flag {flag[fr].mean():.4f} "
            f"(fold {int(ep['n_fold'][pool].sum())} L2dev {int(ep['n_l2dev'][pool].sum())} spike {int(ep['n_spike'][pool].sum())}) "
            f"ms/frame {np.nanmean(ep['ms'][pool]):.2f}")
    lf = np.flatnonzero(ep["leg_flag"] != 0)
    log(f"[states legs] leg_flag=1 episodes {len(lf)}: ids {[int(d.ids[e]) for e in lf]}")
    kinds = ep["kind"]
    log("[states kind]", {k: int((kinds == k).sum()) for k in S.KINDS})
    an = json.load(open(os.path.join(a.work, "analysis.json")))
    up = [d.ep_index(i) for i in an["upright_labelled_ids"]]
    n_pass, mx = 0, []
    for e in up:
        st = np.asarray(d.states[d.offsets[e]:d.offsets[e] + 32])
        m = np.nanmax(np.abs(st[:, 1:3]))
        mx.append(m)
        n_pass += int(np.all(np.abs(st[:, 1:3]) < S.UPRIGHT))
    log(f"[states A② upright] analysis.json upright 64: pass {n_pass}/{len(up)} (t=0..31 |th|<0.45), max|th| {np.max(mx):.3f}; "
        f"kind==upright on these {int((kinds[up] == 'upright').sum())}; kind upright total {int((kinds == 'upright').sum())}")
    hang = np.flatnonzero(kinds == "hanging")
    h_ok = sum(int(np.all(np.abs(S.wrap(np.asarray(d.states[d.offsets[e]:d.offsets[e] + 3, 1:3]) - np.pi)) < S.HANG_TOL))
               for e in hang)
    log(f"[states A② hanging] kind hanging {len(hang)}: t=0..2 |wrap(th-pi)|<0.3 pass {h_ok}")
    good = np.flatnonzero((ep["leg_flag"] == 0) & np.isfinite(ep["L1_px"]))
    r = ep["D_px"][good] / ep["cart_w_px"][good]
    l1 = ep["L1_px"][good] / ep["D_px"][good]
    l2 = ep["L2_px"][good] / ep["D_px"][good]
    p = lambda v: np.percentile(v, [5, 50, 95])
    log(f"[states A③ units] n {len(good)} D/cart_w p5/50/95 {p(r).round(2).tolist()} ratio p95/p5 {p(r)[2] / p(r)[0]:.2f} "
        f"min/max {r.min():.2f}/{r.max():.2f}; L1/D p5/50/95 {p(l1).round(3).tolist()} min/max {l1.min():.3f}/{l1.max():.3f}; "
        f"L2/D p5/50/95 {p(l2).round(3).tolist()}; D_px min/max {ep['D_px'][good].min():.1f}/{ep['D_px'][good].max():.1f}; "
        f"L1_px/cart_w min/max {(ep['L1_px'][good] / ep['cart_w_px'][good]).min():.2f}/{(ep['L1_px'][good] / ep['cart_w_px'][good]).max():.2f}")
    for k in S.KINDS:
        es = [e for e in good if kinds[e] == k]
        x0 = np.array([(d.states[d.offsets[e], 0] - ep["c_rail"][e]) / ep["D_px"][e] for e in es])
        x0 = x0[np.isfinite(x0)]
        log(f"[states A④ centre] kind {k} n {len(x0)} t=0 |x| median {np.median(np.abs(x0)):.3f} p95 {np.percentile(np.abs(x0), 95):.3f} "
            f"mean x {x0.mean():+.3f}")
    ids = a.overlay_ids
    if not ids:
        rng = np.random.default_rng(1)
        ids = []
        for k, n in (("upright", 3), ("mid", 2), ("hanging", 3)):
            es = np.flatnonzero(kinds == k)
            ids += [int(d.ids[e]) for e in rng.choice(es, min(n, len(es)), replace=False)]
    for i in ids:
        states_overlay(d, d.ep_index(i), os.path.join(a.work, f"states_overlay_{i}.png"))
    log(f"[states A⑤] overlays written for ids {ids}")


def states_overlay(d: Data, e: int, path: str, ts=(0, 31, 100, 200), scale: int = 3):
    """Tiles of frames t in ts with pivot (red), joint (green), tip (yellow), legs (cyan), c_rail (white) drawn."""
    from PIL import Image, ImageDraw
    import states as S
    ep = d.states_ep
    L1, L2, c, rail = ep["L1_px"][e], ep["L2_px"][e], ep["c_rail"][e], int(ep["rail_row"][e])
    R = CT.RES * scale
    canvas = Image.new("RGB", (R * len(ts), R))
    for i, t in enumerate(ts):
        t = min(t, d.lengths[e] - 1)
        fr = d.ep_frames(e, t, t + 1)[0]
        im = Image.fromarray(fr).resize((R, R), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        st = np.asarray(d.states[d.offsets[e] + t])
        o = S.frame_pass1(fr)
        if o is not None:
            px, py = o["pivot"] * scale + scale / 2
            dr.ellipse([px - 4, py - 4, px + 4, py + 4], outline=(255, 0, 0), width=2)
            if np.isfinite(st[1]):
                jx, jy = px + L1 * scale * np.sin(st[1]), py - L1 * scale * np.cos(st[1])
                tx, ty = jx + L2 * scale * np.sin(st[2]), jy - L2 * scale * np.cos(st[2])
                dr.line([px, py, jx, jy], fill=(255, 0, 0), width=1)
                dr.line([jx, jy, tx, ty], fill=(255, 255, 0), width=1)
                dr.ellipse([jx - 4, jy - 4, jx + 4, jy + 4], outline=(0, 255, 0), width=2)
                dr.ellipse([tx - 4, ty - 4, tx + 4, ty + 4], outline=(255, 255, 0), width=2)
        for lx in (ep["leg_left"][e], ep["leg_right"][e]):
            if np.isfinite(lx):
                x = (lx + 0.5) * scale
                dr.line([x, rail * scale, x, R], fill=(0, 255, 255), width=1)
        if np.isfinite(c):
            x = (c + 0.5) * scale
            dr.line([x, 0, x, R], fill=(255, 255, 255), width=1)
        dr.text((4, 4), f"id {int(d.ids[e])} t {t} {ep['kind'][e]} flag {int(st[3])} th1 {st[1]:+.2f} th2 {st[2]:+.2f}",
                fill=(255, 255, 255))
        canvas.paste(im, (i * R, 0))
    canvas.save(path)


def otsu(x: np.ndarray, bins: int = 64) -> float:
    """Otsu's threshold (maximum between-class variance) on a 1-D sample in [0, 1]."""
    h, edges = np.histogram(x, bins=bins, range=(0.0, 1.0))
    c = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(h)[:-1]
    w1 = h.sum() - w0
    m0 = np.cumsum(h * c)[:-1] / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)[:-1]) / np.maximum(w1, 1)
    k = int(np.argmax(w0 * w1 * (m0 - m1) ** 2))
    return float(edges[k + 1])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["memmap", "backgrounds", "split", "warm", "latents", "analysis", "states"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--overlay-ids", type=int, nargs="*", default=None)
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-labelled", type=int, default=20)
    ap.add_argument("--n-unlabelled", type=int, default=40)
    ap.add_argument("--files", nargs="*", default=["frames.npy", "latents_f16.npy"])
    ap.add_argument("--stem", default=None, help="stem .pt (default kit reference)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--upright-thresh", type=float, default=0.05)
    a = ap.parse_args(argv)
    os.makedirs(a.work, exist_ok=True)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    {"memmap": make_memmap, "backgrounds": make_backgrounds, "split": make_split, "warm": warm,
     "latents": make_latents, "analysis": analysis, "states": make_states}[a.cmd](a)


if __name__ == "__main__":
    main()
