import numpy as np
import torch
import torch.nn.functional as F

import graphs as GR
import model as M
import train as TR
from wam import contract as CT

C, G = CT.C_GRID, CT.GRID


def test_layout_pack_unpack_roundtrip():
    lay = M.CtxLayout()
    assert lay.size == 110663
    B = 3
    an, win, ac, e = torch.randn(B, C, G, G), torch.randn(B, 8, C, G, G), torch.randn(B, 7), torch.randn(B, 64)
    ctx = lay.pack(an, win, ac, e)
    assert ctx.shape == (B, 110663)
    an2, win2, ac2, e2 = lay.unpack(ctx)
    assert torch.equal(an, an2) and torch.equal(win, win2) and torch.equal(ac, ac2) and torch.equal(e, e2)


def _episode(T=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    grids = torch.tanh(torch.randn(T, C, G, G, generator=g))
    acts = torch.rand(T - 1, generator=g) * 2 - 1
    return grids, acts


def test_training_ctx_matches_encode_graph_at_t31():
    torch.manual_seed(0)
    lay, enc, core, _ = GR.new_modules("L")
    grids, acts = _episode()
    graph = GR.Encode(enc, lay).eval()
    with torch.no_grad():
        ctx_graph = graph(grids[None, :32], acts[None, :31])
        e = enc(grids[None, :32], acts[None, :31])
        t = 31
        ctx_train = lay.pack(grids[None, 31], grids[None, t - 7:t + 1], acts[None, t - 7:t], e)
    assert (ctx_graph - ctx_train).abs().max().item() <= 1e-6


def test_training_alignment_t_gt_31():
    grids, acts = _episode()
    lay = M.CtxLayout()
    H, t = 4, 40
    seq = grids[t - 7:t + H + 1]                    # as DynSampler: g[t-7 .. t+H]
    a = acts[t - 7:t + H]                           # a[t-7 .. t+H-1]
    window, tgt = seq[:8], seq[8:]
    past, fut = a[:7], a[7:]
    assert torch.equal(past[-1], acts[t - 1]) and torch.equal(window[-1], grids[t])
    assert torch.equal(tgt[0], grids[t + 1]) and torch.equal(fut[0], acts[t])
    # after one update with (z, a_t) the ctx equals the direct pack at t+1
    e = torch.zeros(1, 64)
    ctx = lay.pack(grids[None, 31], window[None], past[None], e)
    ctx1 = GR.Update(lay)(ctx, grids[None, None, t + 1], acts[None, t:t + 1])
    direct = lay.pack(grids[None, 31], grids[None, t - 6:t + 2], acts[None, t - 6:t + 1], e)
    assert torch.equal(ctx1, direct)


def test_s3_gradient_reaches_episode_encoder_and_s4_freezes_it():
    torch.manual_seed(0)
    lay, enc, core, pol = GR.new_modules("S")
    pstep, upd = GR.PredictStep(core, lay), GR.Update(lay)
    grids, acts = _episode()
    t, H = 31, 2
    b = dict(diag=grids[None, :32], a_diag=acts[None, :31], window=grids[None, t - 7:t + 1], acts=acts[None, t - 7:t],
             fut=acts[None, t:t + H], tgt=grids[None, t + 1:t + 1 + H])
    loss, _, _, _ = TR.rollout_loss((enc, pstep, upd, lay), b, H, [], None, 0.0)
    loss.backward()
    for n, p in enc.named_parameters():
        assert p.grad is not None and p.grad.norm() > 0, n
    for p in enc.parameters():
        p.requires_grad_(False)
    assert all(not p.requires_grad for p in enc.parameters())
    ctx = lay.pack(grids[None, 31], grids[None, t - 7:t + 1], acts[None, t - 7:t], enc(b["diag"], b["a_diag"]))
    assert not ctx.requires_grad
    out = GR.Act(pol, lay)(ctx)
    assert out.shape == (1,) and out.abs().max() <= 1


def test_predict_step_output_range_and_update_semantics():
    lay, enc, core, _ = GR.new_modules("S")
    B = 2
    ctx = torch.randn(B, lay.size) * 3
    z = GR.PredictStep(core, lay)(None, None, None, torch.zeros(B, 1), ctx)
    assert z.shape == (B, 1, C, G, G) and z.min() >= -1 and z.max() <= 1
    an, win, ac, e = lay.unpack(ctx)
    ctx2 = GR.Update(lay)(ctx, z, torch.full((B, 1), 0.5))
    an2, win2, ac2, e2 = lay.unpack(ctx2)
    assert torch.equal(an, an2) and torch.equal(e, e2)
    assert torch.equal(win2[:, :-1], win[:, 1:]) and torch.equal(win2[:, -1], z[:, 0])
    assert torch.equal(ac2[:, :-1], ac[:, 1:]) and (ac2[:, -1] == 0.5).all()
    ctx3 = GR.Observe(lay)(ctx, z[:, 0], torch.full((B,), 0.5))
    assert torch.equal(ctx2, ctx3)
