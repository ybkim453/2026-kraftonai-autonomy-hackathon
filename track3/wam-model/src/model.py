"""EpisodeEncoder (e), DynamicsCore (predict_step), Policy (act), IDM (training only), CtxLayout."""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

import data as D
from wam import contract as CT
from wam import stem as ST

C, G = CT.C_GRID, CT.GRID
N_GRID = C * G * G
VARIANTS = {"L": (160, 4), "S": (128, 3)}       # predict_step width W, ResBlock count D


def load_stem(path: str | None = None) -> ST.Stem:
    path = path or os.path.join(D.KIT, "stem", "reference_stem.pt")
    ck = torch.load(path, map_location="cpu")
    stem = ST.Stem(ST.StemConfig(**ck["cfg"]))
    stem.load_state_dict(ck["state"])
    return stem.eval()


class CtxLayout:
    """ctx row = [anchor (C*g*g), window (T_w*C*g*g), acts (T_w-1), e (D_e)] float32."""

    def __init__(self, t_w: int = D.N_WINDOW, d_e: int = D.D_E):
        self.t_w, self.d_e = t_w, d_e
        self.o_window = N_GRID
        self.o_acts = self.o_window + t_w * N_GRID
        self.o_e = self.o_acts + (t_w - 1)
        self.size = self.o_e + d_e

    @property
    def shape(self):
        return (self.size,)

    def pack(self, anchor, window, acts, e):
        B = anchor.shape[0]
        return torch.cat([anchor.reshape(B, -1), window.reshape(B, -1), acts, e], dim=1)

    def unpack(self, ctx):
        B = ctx.shape[0]
        anchor = ctx[:, :self.o_window].reshape(B, C, G, G)
        window = ctx[:, self.o_window:self.o_acts].reshape(B, self.t_w, C, G, G)
        acts = ctx[:, self.o_acts:self.o_e]
        e = ctx[:, self.o_e:]
        return anchor, window, acts, e


class ResBlock(nn.Module):
    """GN(8) -> SiLU -> 3x3 conv, twice, residual (the stem's block shape, wam/stem.py)."""

    def __init__(self, c: int, groups: int = 8):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(groups, c), nn.GroupNorm(groups, c)
        self.c1 = nn.Conv2d(c, c, 3, 1, 1)
        self.c2 = nn.Conv2d(c, c, 3, 1, 1)

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return x + h


def _bcast(v, g: int = G):
    """(B, n) -> (B, n, g, g)."""
    return v[:, :, None, None].expand(-1, -1, g, g)


class EpisodeEncoder(nn.Module):
    """grids (B, 32, C, g, g), actions (B, 31) -> e (B, D_e) from the 31 transitions."""

    def __init__(self, d_e: int = D.D_E, w: int = 64):
        super().__init__()
        self.c_in = nn.Conv2d(2 * C + 1, w, 1)
        self.c1 = nn.Conv2d(w, w, 3, 2, 1)
        self.c2 = nn.Conv2d(w, w, 3, 2, 1)
        self.t1 = nn.Conv1d(w, w, 5, 1, 2)
        self.t2 = nn.Conv1d(w, w, 5, 1, 2)
        self.m1 = nn.Linear(w, w)
        self.m2 = nn.Linear(w, d_e)
        self.w = w

    def forward(self, grids, actions):
        B, T = grids.shape[:2]
        a = actions[:, :, None, None, None].expand(-1, -1, 1, G, G)
        x = torch.cat([grids[:, :-1], grids[:, 1:], a], dim=2)                 # (B, 31, 97, g, g)
        x = x.reshape(B * (T - 1), 2 * C + 1, G, G)
        x = F.silu(self.c_in(x))
        x = F.silu(self.c1(x))
        x = F.silu(self.c2(x))
        x = x.mean(dim=(2, 3)).reshape(B, T - 1, self.w).transpose(1, 2)     # (B, w, 31)
        x = F.silu(self.t1(x))
        x = F.silu(self.t2(x))
        x = x.mean(dim=2)
        return self.m2(F.silu(self.m1(x)))


class DynamicsCore(nn.Module):
    """anchor, window (T_w grids), T_w actions (T_w-1 past + 1 next), e -> z_next = clip(z_last + delta)."""

    def __init__(self, width: int = 160, depth: int = 4, t_w: int = D.N_WINDOW, d_e: int = D.D_E, groups: int = 8):
        super().__init__()
        c_in = C + t_w * C + t_w + d_e
        self.c_in = nn.Conv2d(c_in, width, 1)
        self.blocks = nn.ModuleList([ResBlock(width, groups) for _ in range(depth)])
        self.n_out = nn.GroupNorm(groups, width)
        self.c_out = nn.Conv2d(width, C, 1)

    def forward(self, anchor, window, acts, e):
        B = anchor.shape[0]
        x = torch.cat([anchor, window.reshape(B, -1, G, G), _bcast(acts), _bcast(e)], dim=1)
        h = self.c_in(x)
        for b in self.blocks:
            h = b(h)
        delta = self.c_out(F.silu(self.n_out(h)))
        return torch.clamp(window[:, -1] + delta, -1.0, 1.0)


class Policy(nn.Module):
    """window, acts, e -> action (B,) in [-1, 1]."""

    def __init__(self, t_w: int = D.N_WINDOW, d_e: int = D.D_E, w: int = 96, groups: int = 8):
        super().__init__()
        self.c_in = nn.Conv2d(t_w * C + (t_w - 1) + d_e, w, 1)
        self.n1, self.c1 = nn.GroupNorm(groups, w), nn.Conv2d(w, w, 3, 2, 1)
        self.n2, self.c2 = nn.GroupNorm(groups, w), nn.Conv2d(w, 128, 3, 2, 1)
        self.m1 = nn.Linear(128 + d_e, 128)
        self.m2 = nn.Linear(128, 1)

    def forward(self, window, acts, e):
        B = window.shape[0]
        x = torch.cat([window.reshape(B, -1, G, G), _bcast(acts), _bcast(e)], dim=1)
        h = self.c_in(x)
        h = self.c1(F.silu(self.n1(h)))
        h = self.c2(F.silu(self.n2(h)))
        h = torch.cat([h.mean(dim=(2, 3)), e], dim=1)
        return torch.tanh(self.m2(F.silu(self.m1(h))))[:, 0]


N_STATE = 8          # s = [x, vx, sin th1, cos th1, w1, sin th2, cos th2, w2]  (D units, rad, rad/s)
N_HEAD = 10          # s + [L1, L2]
N_STATIC = 3         # L1, L2, cart_w (D)
SINCOS = (2, 3, 5, 6)
DT = 0.04


class StateHead(nn.Module):
    """window, acts, e -> s_hat (B, 10) = [x, vx, sin1, cos1, w1, sin2, cos2, w2, L1, L2] (design v2 §3.1).
    The net predicts z-scores; `mu`/`sigma` (persistent buffers, in the state_dict) de-standardise inside the graph.
    sin/cos rows keep mu = 0, sigma = 1."""

    def __init__(self, t_w: int = D.N_WINDOW, d_e: int = D.D_E, w: int = 96, groups: int = 8, c2: int = 128,
                 hidden: int = 256):
        super().__init__()
        self.c_in = nn.Conv2d(t_w * C + (t_w - 1) + d_e, w, 1)
        self.n1, self.c1 = nn.GroupNorm(groups, w), nn.Conv2d(w, w, 3, 2, 1)
        self.n2, self.c2 = nn.GroupNorm(groups, w), nn.Conv2d(w, c2, 3, 2, 1)
        self.m1 = nn.Linear(c2 + d_e, hidden)
        self.m2 = nn.Linear(hidden, N_HEAD)
        self.register_buffer("mu", torch.zeros(N_HEAD))
        self.register_buffer("sigma", torch.ones(N_HEAD))

    def set_norm(self, mu, sigma):
        mu, sigma = torch.as_tensor(mu).float().clone(), torch.as_tensor(sigma).float().clone()
        mu[list(SINCOS)] = 0.0
        sigma[list(SINCOS)] = 1.0
        self.mu.copy_(mu)
        self.sigma.copy_(sigma)

    def z(self, window, acts, e):
        B = window.shape[0]
        x = torch.cat([window.reshape(B, -1, G, G), _bcast(acts), _bcast(e)], dim=1)
        h = self.c_in(x)
        h = self.c1(F.silu(self.n1(h)))
        h = self.c2(F.silu(self.n2(h)))
        h = torch.cat([h.mean(dim=(2, 3)), e], dim=1)
        return self.m2(F.silu(self.m1(h)))

    def forward(self, window, acts, e):
        return self.z(window, acts, e) * self.sigma + self.mu


class Controller(nn.Module):
    """s_hat (B, 10), e (B, 64) -> a (B,) in [-1, 1].  `use_e=False` zeroes e (same graph, design `--no-e`)."""

    def __init__(self, d_e: int = D.D_E, w: int = 256, use_e: bool = True):
        super().__init__()
        self.m1 = nn.Linear(N_HEAD + d_e, w)
        self.m2 = nn.Linear(w, w)
        self.m3 = nn.Linear(w, 1)
        self.use_e = use_e

    def forward(self, s, e):
        if not self.use_e:
            e = torch.zeros_like(e)
        h = F.silu(self.m1(torch.cat([s, e], dim=1)))
        h = F.silu(self.m2(h))
        return torch.tanh(self.m3(h))[:, 0]


class SmallController(nn.Module):
    """s_hat (B, 10) -> a (B,) in [-1, 1]; e is ignored (the distillation teacher runs with use_e=False)."""

    def __init__(self, w: int = 64):
        super().__init__()
        self.m1 = nn.Linear(N_HEAD, w)
        self.m2 = nn.Linear(w, w)
        self.m3 = nn.Linear(w, 1)

    def forward(self, s, e):
        h = F.silu(self.m1(s))
        h = F.silu(self.m2(h))
        return torch.tanh(self.m3(h))[:, 0]


class StatePolicy(nn.Module):
    """window, acts, e -> a: StateHead then Controller (the act graph's module)."""

    def __init__(self, head: StateHead | None = None, ctrl: Controller | None = None):
        super().__init__()
        self.head = head or StateHead()
        self.ctrl = ctrl or Controller()

    def forward(self, window, acts, e):
        return self.ctrl(self.head(window, acts, e), e)


class TinyPolicy(nn.Module):
    """window, acts, e -> a = tanh(Linear([acts, spatial mean of window[:, -1]])) (B,): 7 + 48 inputs standardised by
    the `mu`/`sigma` buffers (in the state_dict), 56 parameters."""

    def __init__(self, t_w: int = D.N_WINDOW):
        super().__init__()
        n = t_w - 1 + C
        self.lin = nn.Linear(n, 1)
        self.register_buffer("mu", torch.zeros(n))
        self.register_buffer("sigma", torch.ones(n))

    def features(self, window, acts):
        return torch.cat([acts, window[:, -1].mean(dim=(2, 3))], dim=1)

    def forward(self, window, acts, e):
        return torch.tanh(self.lin((self.features(window, acts) - self.mu) / self.sigma))[:, 0]


class StateDynamics(nn.Module):
    """Training-only state simulator: (q, v, a, statics, e) -> (q', v') with v' = v + dv (+ push), q' = q + v' DT.
    q = (x, th1, th2) continuous (th unwrapped), v = (vx, w1, w2).  MLP 76 -> 256 x 3 -> 3 on standardised inputs
    (`mu`/`sigma` over the 8 state features, `dv_scale` on the output)."""

    def __init__(self, d_e: int = D.D_E, w: int = 256, use_e: bool = True):
        super().__init__()
        self.m1 = nn.Linear(N_STATE + 1 + N_STATIC + d_e, w)
        self.m2 = nn.Linear(w, w)
        self.m3 = nn.Linear(w, w)
        self.m4 = nn.Linear(w, 3)
        self.use_e = use_e
        self.register_buffer("mu", torch.zeros(N_STATE))
        self.register_buffer("sigma", torch.ones(N_STATE))
        self.register_buffer("dv_scale", torch.ones(3))

    @staticmethod
    def features(q, v):
        return torch.stack([q[:, 0], v[:, 0], torch.sin(q[:, 1]), torch.cos(q[:, 1]), v[:, 1],
                            torch.sin(q[:, 2]), torch.cos(q[:, 2]), v[:, 2]], dim=1)

    def dv(self, q, v, a, statics, e):
        if not self.use_e:
            e = torch.zeros_like(e)
        s = (self.features(q, v) - self.mu) / self.sigma
        h = F.silu(self.m1(torch.cat([s, a[:, None], statics, e], dim=1)))
        h = F.silu(self.m2(h))
        h = F.silu(self.m3(h))
        return self.m4(h) * self.dv_scale

    def forward(self, q, v, a, statics, e, push=None):
        v1 = v + self.dv(q, v, a, statics, e)
        if push is not None:
            v1 = v1 + push
        return q + v1 * DT, v1


class IDM(nn.Module):
    """Inverse dynamics (training only): latents g[t-2..t+2] (B, 5, C, g, g) -> a_t (B,)."""

    def __init__(self, w: int = 128, depth: int = 3, groups: int = 8):
        super().__init__()
        self.c_in = nn.Conv2d(5 * C, w, 1)
        self.blocks = nn.ModuleList([ResBlock(w, groups) for _ in range(depth)])
        self.m1 = nn.Linear(w, w)
        self.m2 = nn.Linear(w, 1)

    def forward(self, g5):
        B = g5.shape[0]
        h = self.c_in(g5.reshape(B, -1, G, G))
        for b in self.blocks:
            h = b(h)
        h = h.mean(dim=(2, 3))
        return self.m2(F.silu(self.m1(h)))[:, 0]


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
