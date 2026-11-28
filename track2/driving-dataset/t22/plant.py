"""The 2-1 simulator behind the harness interface, with optional coefficient randomisation."""
import importlib.util

import numpy as np
from usvsim.guide import ego

SIM21 = '../sim-calibration/submission/sim.py'


def _load_sim21():
    spec = importlib.util.spec_from_file_location('sim21', SIM21)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sim21 = _load_sim21()
NOMINAL = sim21.load_params()
PARAM_KEYS = sim21.PARAM_KEYS


def perturbed_params(rng, alpha, ranges=None, log=False):
    """Each coefficient x a factor, one draw per key in PARAM_KEYS order; c_vr and c_ur share one factor.
    Default: 1 + U(-alpha, alpha). With `ranges` ({key: [lo, hi]}, missing keys [1 - alpha, 1 + alpha]) or `log`:
    U(lo, hi), or exp(U(ln lo, ln hi)) when log."""
    f = {}
    for k in PARAM_KEYS:
        if k == 'c_ur':
            continue
        if ranges is None and not log:
            f[k] = 1.0 + rng.uniform(-alpha, alpha)
        else:
            lo, hi = (ranges or {}).get(k, (1.0 - alpha, 1.0 + alpha))
            f[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if log else float(rng.uniform(lo, hi))
    f['c_ur'] = f['c_vr']
    return {k: float(NOMINAL[k]) * f[k] for k in PARAM_KEYS}


def params_for(alpha, seed, ranges=None, log=False, plant_seed=0):
    """plant_seed 0: the stream [seed, 1] (generation and the v3 evaluation); S > 0: [seed, 1, S]."""
    if alpha > 0 or ranges is not None:
        key = [int(seed), 1] if plant_seed == 0 else [int(seed), 1, int(plant_seed)]
        return perturbed_params(np.random.default_rng(key), alpha, ranges, log)
    return {k: float(NOMINAL[k]) for k in PARAM_KEYS}


def make_factory(kind, alpha, seed, ranges=None, log=False, plant_seed=0):
    """(factory, params): params is the dict handed to Sim, None for the public plant."""
    if kind in ('s3', 's3r'):
        from . import s3plant
        return s3plant.make_factory(kind, alpha, seed, ranges, log, plant_seed)
    if kind == 'public':
        return ego.make_public_plant, None
    p = params_for(alpha, seed, ranges, log, plant_seed)
    return (lambda: ego.SimPlant(sim21.Sim(p))), p


def actual_wrench(vessel):
    """The wrench the plant is really applying: 2-1 Sim's lagged actuators (k_rev on reverse), or the
    public plant's command in force."""
    sim = getattr(vessel, '_sim', None)
    if sim is None:
        T, d, B = vessel.act
        return ego.thruster_map(T, d, B)
    T = sim.k_rev * sim.T_act if sim.T_act < 0 else sim.T_act
    return ego.thruster_map(T, sim.d_act, sim.B_act)
