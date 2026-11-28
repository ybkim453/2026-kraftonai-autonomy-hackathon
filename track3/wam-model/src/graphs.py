"""The five contract graphs as nn.Modules (wam/contract.py io_spec order) and `build` / `manifest`."""
from __future__ import annotations

import torch
import torch.nn as nn

import data as D
import model as M
from wam import contract as CT

K, N = 1, 1
T_CTX = CT.DIAG_FRAMES
NOTES = "stem initialised from the kit's reference weights and retrained on the kit dataset; K=1 N=1 deterministic"


def manifest(layout: M.CtxLayout, notes: str = NOTES, external_weights=()) -> CT.Manifest:
    return CT.Manifest(context_length=T_CTX, chunk_size=K, prediction_steps=N, ctx_shape=layout.shape,
                       notes=notes, external_weights=tuple(external_weights))


class Encode(nn.Module):
    def __init__(self, enc: M.EpisodeEncoder, layout: M.CtxLayout):
        super().__init__()
        self.enc, self.layout = enc, layout

    def forward(self, grids, actions):
        e = self.enc(grids, actions)
        t = self.layout.t_w
        return self.layout.pack(grids[:, -1], grids[:, -t:], actions[:, -(t - 1):], e)


class PredictStep(nn.Module):
    def __init__(self, core: M.DynamicsCore, layout: M.CtxLayout):
        super().__init__()
        self.core, self.layout = core, layout

    def forward(self, z, level, step, actions, ctx):
        anchor, window, acts, e = self.layout.unpack(ctx)
        a = torch.cat([acts, actions[:, :1]], dim=1)
        return self.core(anchor, window, a, e)[:, None]


class Update(nn.Module):
    def __init__(self, layout: M.CtxLayout):
        super().__init__()
        self.layout = layout

    def forward(self, ctx, z_final, actions):
        anchor, window, acts, e = self.layout.unpack(ctx)
        window = torch.cat([window[:, 1:], z_final[:, -1:]], dim=1)
        acts = torch.cat([acts[:, 1:], actions[:, -1:]], dim=1)
        return self.layout.pack(anchor, window, acts, e)


class Observe(nn.Module):
    def __init__(self, layout: M.CtxLayout):
        super().__init__()
        self.layout = layout

    def forward(self, ctx, grid, action_prev):
        anchor, window, acts, e = self.layout.unpack(ctx)
        window = torch.cat([window[:, 1:], grid[:, None]], dim=1)
        acts = torch.cat([acts[:, 1:], action_prev[:, None]], dim=1)
        return self.layout.pack(anchor, window, acts, e)


class Act(nn.Module):
    """ctx -> action through `StatePolicy` (StateHead -> Controller; design v2).  Any module with the
    (window, acts, e) -> (B,) signature fits, so the v1 `Policy` still works for comparison runs."""

    def __init__(self, pol: nn.Module, layout: M.CtxLayout):
        super().__init__()
        self.pol, self.layout = pol, layout

    def forward(self, ctx):
        anchor, window, acts, e = self.layout.unpack(ctx)
        return self.pol(window, acts, e)


def new_modules(variant: str = "L"):
    w, d = M.VARIANTS[variant]
    layout = M.CtxLayout()
    return layout, M.EpisodeEncoder(), M.DynamicsCore(w, d), M.StatePolicy()


def build(ckpt: str | None = None, ckpt_policy: str | None = None, stem_path: str | None = None,
          variant: str = "L") -> dict:
    stem = M.load_stem(stem_path)
    if ckpt is not None:
        st = torch.load(ckpt, map_location="cpu")
        variant = st["variant"]
    layout, enc, core, pol = new_modules(variant)
    if ckpt is not None:
        enc.load_state_dict(st["encoder"])
        core.load_state_dict(st["dynamics"])
    if ckpt_policy is not None:
        sp = torch.load(ckpt_policy, map_location="cpu", weights_only=False)
        if sp.get("kind") == "tiny":
            pol = M.TinyPolicy()
        elif sp.get("kind") == "distill":
            pol = M.StatePolicy(M.StateHead(w=sp["head_width"], c2=sp["head_c2"], hidden=sp["head_hidden"]),
                                M.SmallController(w=sp["ctrl_width"]))
        else:
            pol = M.StatePolicy(M.StateHead(w=sp["head_width"]), M.Controller(use_e=sp["use_e"]))   # width, use_e not in state_dict
        pol.load_state_dict(sp["policy"])
    graphs = {"encode": Encode(enc, layout), "predict_step": PredictStep(core, layout), "update": Update(layout),
              "observe": Observe(layout), "act": Act(pol, layout)}
    return dict(stem=stem, layout=layout, variant=variant, graphs={k: m.eval() for k, m in graphs.items()})
