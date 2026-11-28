"""One CONFIG dict for generation and evaluation; a JSON file overrides keys (nested dicts merge one level)."""
import copy
import json

CONFIG = dict(
    seed=0,
    budget=18000,
    workers=64,
    plant='sim21',
    plant_alpha=0.15,
    # v4: per-coefficient factor ranges {key: [lo, hi]} (None = the scalar alpha), log-uniform draw, kit public
    # plant mix-in probability
    plant_factor_range=None, plant_log_uniform=False, plant_public_frac=0.0,
    # guide profiles
    v_max=1.6, a_max=0.15, a_brake=(0.2, 0.6), r_min=12.0, r_max_arc=80.0,
    # blocks (design budget table): records = sum(n * horizon)
    blocks=dict(
        A=dict(family='mixed', horizon=180, n=40, starts=dict(nominal=28, lag=6, rest=6), d_changes=(1, 2)),
        B=dict(families=dict(straight=4, curve=6, scurve=6, sharp=8, accel=6, brake=8, lowspeed=4),
               horizon=120, starts=('nominal', 'nominal', 'nominal', 'lag', 'rest'), d_changes=(0, 1)),
        C=dict(weights=dict(straight=1, curve=1, scurve=1.5, sharp=1.5, accel=1, brake=1, lowspeed=1, mixed=1),
               n=76, horizon=60, starts=('offset', 'warmup'), d_changes=(0, 0)),
        D=dict(family='mixed', horizon=90, n=13, starts=('nominal',), d_changes=(2, 3)),
    ),
    d_min_change=2.0,
    # v4: share of episodes whose initial d_target is redrawn from `range`
    d_near=dict(frac=0.0, range=(8.0, 10.0)),
    # mixed: all seven manoeuvres only from this horizon on (block A), their lengths drawn from this fraction of
    # each range at the short end
    mixed_all_kinds_horizon=180, mixed_compact=0.25, mixed_max_redraw=200000,
    # scenes
    scene=dict(channel=0.45, bay=0.35, open=0.20),
    channel_halfwidth=(14.0, 40.0), channel_wobble=4.0, channel_wobble_m=20.0,
    bay_margin=(25.0, 60.0),
    bank_clear=8.0, obstacle_clear=5.5, obstacle_far=30.0, body_density=6.0, body_density_range=None,
    body_weights=dict(buoy=0.35, moored_vessel=0.30, moving_vessel=0.15, pier=0.10, dock=0.10),
    # camera
    clean_prob=0.15, severity=(0.4, 1.5), days=dict(sunny=0.25, overcast=0.25, fog=0.25, rain=0.25),
    # expert
    gains=dict(lookahead=8.0, k_psi=0.8, r_max=0.6, k_r=2.0, k_u=1.0, k_s=0.35, k_i=0.03, i_max=0.3,
               u_min=-0.6, u_max=1.9, lam=0.5, delta_step=0.35),
    # starts
    warmup_range=(4, 12), warmup_sigma=(0.3, 0.5, 0.4),
    offset_ranges=dict(lat=(1.0, 6.0), lon=(0.0, 6.0), heading_deg=(10.0, 40.0), speed=0.4, lag=(3.0, 8.0),
                       lag_speed=0.3, guide_box=26.0, guide_pad=2.0),
    # v4: guide-lost / frame-edge starts (metres behind the guide, heading, speed offset, slow lead-in speed)
    lost_ranges=dict(lag=(33.0, 34.5), heading_deg=(0.0, 10.0), speed=(0.5, 0.8), lead_v=(0.4, 0.6)),
    edge_ranges=dict(lag=(26.0, 31.0), lat=(0.0, 6.0), heading_deg=(0.0, 10.0), speed=(-0.2, 0.4), lead_v=(0.4, 0.8)),
    # cut rules
    min_len=20, cut_collision=4, cut_lost=6,
)


def load(path=None):
    cfg = copy.deepcopy(CONFIG)
    if path:
        over = json.load(open(path))
        for k, v in over.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg
