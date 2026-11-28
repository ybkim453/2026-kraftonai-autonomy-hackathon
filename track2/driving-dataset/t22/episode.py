"""One episode: the kit's run_episode with the Driver, then the cut rules (warm-up front, termination back)."""
import numpy as np
from usvsim.guide import closedloop as C
from usvsim.guide.dataset import DECISION_S

from . import camera, plant, scenarios
from .expert import Driver, Expert, Gains

KEYS = ('rgb', 'ego_motion', 'actuator_state', 'd_target', 'action')


def build(spec, cfg, plant_kind=None, alpha=None, plant_seed=0, bodies=True):
    """alpha None: the generation plant -- spec.plant_kind with the config's alpha / factor ranges / log draw
    (plant_seed > 0: another plant from the same distribution). alpha given: the evaluation plant --
    `plant_kind` with the scalar alpha only (0 = nominal), plant_seed as for params_for."""
    ep = scenarios.episode(spec, cfg, bodies=bodies)
    if alpha is None:
        kind = spec.plant_kind
        a = 0.0 if kind == 'public' else cfg['plant_alpha']
        factory, p = plant.make_factory(kind, a, spec.seed, ranges=cfg['plant_factor_range'],
                                        log=cfg['plant_log_uniform'], plant_seed=plant_seed)
    else:
        kind = plant_kind or cfg['plant']
        a = alpha
        factory, p = plant.make_factory(kind, a, spec.seed, plant_seed=plant_seed)
    env = C.Env(factory, ep, plant_label=f'{kind}/a{a:g}', camera=camera.make(spec))
    env.plant_params = p
    return env


def driver(spec, cfg):
    return Driver(Expert(Gains(**cfg['gains'])), spec.warmup_steps, np.random.default_rng([spec.seed, 5]),
                  tuple(cfg['warmup_sigma']))


def run(spec, cfg):
    env = build(spec, cfg)
    drv = driver(spec, cfg)
    r = C.run_episode(env, drv, record=True)
    return cut(r, np.array(env.q), np.array(env.es), np.array(env.en), np.array(drv.visible), spec, cfg,
               plant_params=env.plant_params, n_bodies=len(env.bodies))


def cut(result, q, es, en, visible, spec, cfg, plant_params=None, n_bodies=None):
    rec = result['records']
    steps = int(result['steps'])
    assert len(q) == len(es) == len(visible) == steps == len(rec['action'])
    n_front = int(spec.warmup_steps)
    done = result['done']
    n_back = cfg['cut_collision'] if done.startswith('collision') else cfg['cut_lost'] if done == 'guide_lost' else 0
    unseen = ~np.asarray(visible, bool)
    n_unseen_front = int(np.argmin(unseen)) if not unseen.all() else int(len(unseen))
    meta = dict(index=spec.index, family=spec.family, start_kind=spec.start_kind, scene_kind=spec.scene_kind,
                block=spec.block, day=spec.day, severity=spec.severity, d_target=spec.d_target,
                d_schedule=[list(x) for x in spec.d_schedule], plant_alpha=spec.plant_alpha, done=done,
                steps=steps, n_front=n_front, n_back=int(n_back), seed=spec.seed,
                camera=result['camera'], plant=result['plant'], plant_kind=spec.plant_kind,
                plant_params=plant_params,
                plant_factors=None if plant_params is None else {k: plant_params[k] / float(plant.NOMINAL[k]) for k in plant_params if k in plant.NOMINAL},
                n_unseen_front=n_unseen_front, n_unseen=int(unseen.sum()), n_bodies=n_bodies)
    if steps <= n_front or n_front + n_back >= steps:
        return None, dict(meta, reason='cut_overlap')
    lo, hi = n_front, steps - n_back
    if hi - lo < cfg['min_len']:
        return None, dict(meta, reason='too_short')
    T = hi - lo
    step = np.arange(T, dtype=np.int32)
    out = {k: np.ascontiguousarray(rec[k][lo:hi]) for k in KEYS}
    out['step'] = step
    out['timestamp'] = (step * DECISION_S).astype(np.float32)
    out['reset'] = step == 0
    sl = slice(lo, hi)
    meta.update(n=T, expert_score=float(100.0 * q[sl].mean()), es_rms=float(np.sqrt((es[sl] ** 2).mean())),
                en_rms=float(np.sqrt((en[sl] ** 2).mean())), visible_frac=float(visible[sl].mean()),
                init_state=[float(x) for x in spec_init_state(spec, cfg)])
    return out, meta


def spec_init_state(spec, cfg):
    return scenarios.episode(spec, cfg, bodies=False).init_state
