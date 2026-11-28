"""PhysSim structure — energy conservation, upright / hanging eigenvalue signs, input sign, rail stop."""
import math

import numpy as np
import torch

import physsim as P

ST = torch.tensor([[0.5, 0.55, 0.4]], dtype=torch.float64)
NO_DAMP = dict(d0=1e-12, d1=1e-12, d2=1e-12)


def test_energy_rate_zero_without_damping():
    """dE/dt = dE/dq . w + dE/dw . q'' of the continuous field (autograd), a = 0, no damping."""
    m = P.PhysSim(init=NO_DAMP).double()
    p = {k: v.detach() for k, v in m.params().items()}
    g = torch.Generator().manual_seed(0)
    st = ST.repeat(16, 1)
    q = (torch.rand(16, 3, generator=g, dtype=torch.float64) * 6 - 3).requires_grad_()
    w = (torch.randn(16, 3, generator=g, dtype=torch.float64) * 5).requires_grad_()
    gq, gw = torch.autograd.grad(m.energy(q, w, st, p).sum(), (q, w))
    acc = m.accel(q, w, torch.zeros(16, dtype=torch.float64), st, p)
    assert ((gq * w).sum(1) + (gw * acc).sum(1)).abs().max().item() < 1e-8


def test_energy_drift_small_amplitude():
    """Integrator drift over 3000 steps from hanging + (0.1, -0.05) rad, relative to V(upright) - V(hanging)."""
    m = P.PhysSim(x_stop=1e9, init=NO_DAMP).double()
    p = {k: v.detach() for k, v in m.params().items()}
    q = torch.tensor([[0.0, math.pi + 0.1, math.pi - 0.05]], dtype=torch.float64)
    w = torch.zeros(1, 3, dtype=torch.float64)
    a = torch.zeros(1, dtype=torch.float64)
    _, h = m.terms(q, ST, p)
    dV = (2 * p["g"] * (h["h2"] + h["h3"])).item()
    with torch.no_grad():
        E0 = m.energy(q, w, ST, p).item()
        Es = []
        for _ in range(3000):
            q, w = m.integrate(q, w, a, ST, m.substeps, P.DT / m.substeps, p)
            Es.append(m.energy(q, w, ST, p).item())
    assert np.max(np.abs(np.array(Es) - E0)) / dV < 0.01


def test_upright_unstable_hanging_stable():
    m = P.PhysSim().double()
    with torch.no_grad():
        up = P.eigs(m.linearize(torch.zeros(1, 3, dtype=torch.float64), ST)[0])
        hang = P.eigs(m.linearize(torch.tensor([[0.0, math.pi, math.pi]], dtype=torch.float64), ST)[0])
    assert up.real.max() > 1.0
    assert hang.real.max() < 1e-6


def test_input_sign():
    m = P.PhysSim().double()
    z = torch.zeros(1, 3, dtype=torch.float64)
    a = torch.ones(1, dtype=torch.float64)
    with torch.no_grad():
        acc = m.accel(z, z, a, ST)[0]
        _, v1 = m(z, z, a, ST)
    assert acc[0] > 0 and acc[1] < 0
    assert v1[0, 0] > 0 and v1[0, 1] < 0


def test_rail_stop_saturates_and_reverses():
    m = P.PhysSim(x_stop=0.68).double()
    q = torch.tensor([[0.66, math.pi, math.pi]], dtype=torch.float64)
    w = torch.tensor([[2.0, 0.0, 0.0]], dtype=torch.float64)
    a = torch.zeros(1, dtype=torch.float64)
    with torch.no_grad():
        q1, w1 = m.integrate(q, w, a, ST, 4, P.DT / 4)
        q2, w2 = m.integrate(torch.tensor([[0.70, math.pi, math.pi]], dtype=torch.float64),
                             torch.tensor([[-1.0, 0.0, 0.0]], dtype=torch.float64), a, ST, 1, P.DT / 4)
    assert abs(q1[0, 0].item()) <= 0.68 + 1e-12 and w1[0, 0] < 0
    assert w2[0, 0] < 0 and q2[0, 0] < 0.70                      # inward motion is not reversed


def test_backward_difference_invariant():
    m = P.PhysSim().double()
    q = torch.tensor([[0.1, 0.3, -0.2]], dtype=torch.float64)
    v = torch.tensor([[0.2, 1.0, -0.5]], dtype=torch.float64)
    with torch.no_grad():
        q1, v1 = m(q, v, torch.tensor([0.5], dtype=torch.float64), ST)
    assert torch.allclose(q1, q + v1 * P.DT)
