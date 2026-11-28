"""Scenario generation: guide profiles by family, water and bodies, start states, d_schedule, and the
dataset's episode specs from the block budget table."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull
from usvsim.guide import closedloop as C, path as P, raster as R, scenes as S   # noqa: I001  (puts usvnav on the path)
from usvsim.guide.samples import DT, rel_pose, wrap
from usvnav.geometry import Circle, Rect, rect_circle_distance, rect_rect_distance

FAMILIES = ('straight', 'curve', 'scurve', 'sharp', 'accel', 'brake', 'lowspeed', 'mixed')
SEGMENTS = ('straight', 'arc', 'scurve', 'sharp', 'accel', 'brake', 'lowspeed')
TAG_PROFILE, TAG_SCENE, TAG_START, TAG_DSCHED, TAG_SPEC, TAG_CAM = 1, 2, 3, 4, 6, 1001
TAG_DNEAR, TAG_PLANT, TAG_DENSITY = 7, 8, 9          # v4 draws on their own streams: the v3 streams are untouched
FRAME_HALF = 0.5 * R.span_m()                        # 32 m: closedloop.Env.guide_in_frame's bound
EDGE_MARGIN = 0.5


@dataclass
class EpisodeSpec:
    index: int
    seed: int
    family: str
    horizon: int
    d_target: float
    d_schedule: list
    start_kind: str
    scene_kind: str
    plant_alpha: float
    day: str
    severity: float
    warmup_steps: int
    block: str = ''
    plant_kind: str = 'sim21'
    body_density: float = None

    def rng(self, tag):
        return np.random.default_rng([int(self.seed), int(tag)])


# ------------------------------------------------------------------ guide profiles

def _ramp(v0, v1, a):
    n = max(int(np.ceil(abs(v1 - v0) / (a * DT))), 1)
    return np.linspace(v0, v1, n + 1)[1:]


def _hold(v, secs):
    return np.full(max(int(round(secs / DT)), 1), v)


def _u(rng, lo, hi, q=1.0, short='lo'):
    """U(lo, hi); with q < 1 only the q-fraction of the range at the short-manoeuvre end (`short`)."""
    if q == 1.0:
        return rng.uniform(lo, hi)
    if short == 'lo':
        return rng.uniform(lo, lo + q * (hi - lo))
    return rng.uniform(hi - q * (hi - lo), hi)


def _seg_straight(rng, v0, cfg, q=1.0):
    v1 = rng.uniform(0.4, cfg['v_max'])
    v = np.concatenate([_ramp(v0, v1, cfg['a_max']), _hold(v1, _u(rng, 10, 40, q))])
    return v, np.zeros_like(v)


def _seg_arc(rng, v0, cfg, R=None, ang=None, sign=None, r_lo=None, r_hi=None, q=1.0):
    R = _u(rng, r_lo or cfg['r_min'], r_hi or cfg['r_max_arc'], q) if R is None else R
    ang = np.deg2rad(_u(rng, 30, 180, q)) if ang is None else ang
    sign = rng.choice([-1.0, 1.0]) if sign is None else sign
    v1 = v0 if v0 >= 0.4 else rng.uniform(0.4, cfg['v_max'])
    lead = _ramp(v0, v1, cfg['a_max'])
    arc = _hold(v1, ang * R / v1)
    v = np.concatenate([lead, arc])
    r = np.concatenate([np.zeros_like(lead), np.full_like(arc, sign * v1 / R)])
    return v, r


def _seg_scurve(rng, v0, cfg, q=1.0):
    sign = rng.choice([-1.0, 1.0])
    R = _u(rng, cfg['r_min'], cfg['r_max_arc'], q)
    ang = np.deg2rad(_u(rng, 30, 180, q))
    v1, r1 = _seg_arc(rng, v0, cfg, R=R, ang=ang, sign=sign)
    mid = _hold(v1[-1], _u(rng, 2, 6, q))
    v2, r2 = _seg_arc(rng, v1[-1], cfg, R=R, ang=ang, sign=-sign)
    return np.concatenate([v1, mid, v2]), np.concatenate([r1, np.zeros_like(mid), r2])


def _seg_sharp(rng, v0, cfg, q=1.0):
    return _seg_arc(rng, v0, cfg, ang=np.deg2rad(_u(rng, 90, 150, q)), r_lo=cfg['r_min'], r_hi=20.0, q=q)


def _seg_accel(rng, v0, cfg, q=1.0):
    a = _u(rng, 0.05, cfg['a_max'], q, short='hi')
    v1 = cfg['v_max'] if v0 < 0.5 * (0.3 + cfg['v_max']) else 0.3
    v = np.concatenate([_ramp(v0, v1, a), _hold(v1, _u(rng, 3, 8, q))])
    return v, np.zeros_like(v)


def _seg_brake(rng, v0, cfg, q=1.0):
    parts = []
    if v0 < 0.6:
        v_up = rng.uniform(0.8, cfg['v_max'])
        parts += [_ramp(v0, v_up, cfg['a_max']), _hold(v_up, _u(rng, 3, 6, q))]
        v0 = v_up
    a_b = _u(rng, *cfg['a_brake'], q, short='hi')
    parts += [_ramp(v0, 0.0, a_b), _hold(0.0, _u(rng, 3, 12, q))]
    v1 = rng.uniform(0.6, cfg['v_max'])
    parts += [_ramp(0.0, v1, _u(rng, 0.05, cfg['a_max'], q, short='hi')), _hold(v1, _u(rng, 3, 8, q))]
    v = np.concatenate(parts)
    return v, np.zeros_like(v)


def _seg_lowspeed(rng, v0, cfg, q=1.0):
    v1 = _u(rng, 0.2, 0.6, q, short='hi')
    lead = np.concatenate([_ramp(v0, v1, cfg['a_max']), _hold(v1, _u(rng, 20, 40, q))])
    va, ra = _seg_arc(rng, v1, cfg, ang=np.deg2rad(_u(rng, 20, 60, q)), r_lo=30.0, r_hi=cfg['r_max_arc'], q=q)
    return np.concatenate([lead, va]), np.concatenate([np.zeros_like(lead), ra])


_SEG = dict(straight=_seg_straight, arc=_seg_arc, scurve=_seg_scurve, sharp=_seg_sharp,
            accel=_seg_accel, brake=_seg_brake, lowspeed=_seg_lowspeed)


def _family_plan(rng, family):
    """Which segment kinds a (non-mixed) family strings together; yields forever."""
    core = dict(straight='straight', curve='arc', scurve='scurve', sharp='sharp',
                accel='accel', brake='brake', lowspeed='lowspeed')[family]
    joined = family in ('curve', 'scurve', 'sharp', 'brake')
    while True:
        yield core
        if joined:
            yield 'join'


def _mixed(rng, v0, room, cfg, all_kinds):
    """Whole manoeuvres in random order until the next one does not fit `room` ticks (it is left out), none cut.
    all_kinds (H >= 180): lengths drawn toward the short end of each range (q = cfg['mixed_compact']), redrawn
    until at least four kinds fit including brake and scurve. Otherwise redrawn until at least two fit.
    Returns the segments' (v, r)."""
    q = cfg['mixed_compact'] if all_kinds else 1.0
    cap = cfg['mixed_max_redraw']
    for _ in range(cap):
        order = list(SEGMENTS)
        rng.shuffle(order)
        vs, rs, kinds, cur, used = [], [], [], v0, 0
        for kind in order:
            v, r = _SEG[kind](rng, cur, cfg, q=q)
            if used + len(v) > room:
                break
            vs.append(v)
            rs.append(r)
            kinds.append(kind)
            cur, used = float(v[-1]), used + len(v)
        if all_kinds and len(kinds) >= 4 and 'brake' in kinds and 'scurve' in kinds:
            return vs, rs
        if not all_kinds and len(kinds) >= 2:
            return vs, rs
    raise RuntimeError(f"mixed: no manoeuvre set fits room={room} ticks (all_kinds={all_kinds}) after {cap} redraws")


def guide_profile(rng, family, secs, cfg, rest=False, all_kinds=False, run_secs=None, slow=None):
    """(v, r) per tick for `secs` seconds: a lead-in (from rest or at speed), then the family's segments.
    mixed: whole manoeuvres (_mixed) ending within `run_secs` (the episode's run), the rest of the length at the
    last speed, straight. `slow` = (lo, hi): the lead-in speed is drawn from it (lost / edge starts)."""
    n = int(round(secs / DT))
    if rest:
        v0 = rng.uniform(0.5, cfg['v_max'])
        vs = [_hold(0.0, rng.uniform(2, 6)), _ramp(0.0, v0, rng.uniform(0.05, cfg['a_max']))]
    else:
        v0 = rng.uniform(*slow) if slow is not None else rng.uniform(0.4, cfg['v_max'])
        vs = [_hold(v0, rng.uniform(5, 10))]
    rs = [np.zeros_like(x) for x in vs]
    if family == 'mixed':
        used = sum(len(x) for x in vs)
        mv, mr = _mixed(rng, v0, int(round(run_secs / DT)) - used, cfg, all_kinds)
        vs, rs = vs + mv, rs + mr
        fill = n - sum(len(x) for x in vs)
        if fill > 0:
            vs.append(np.full(fill, vs[-1][-1]))
            rs.append(np.zeros(fill))
        return np.concatenate(vs), np.concatenate(rs)
    cur = v0
    for kind in _family_plan(rng, family):
        if sum(len(x) for x in vs) >= n:
            break
        if kind == 'join':
            v = _hold(cur, rng.uniform(3, 8))
            r = np.zeros_like(v)
        else:
            v, r = _SEG[kind](rng, cur, cfg)
        vs.append(v)
        rs.append(r)
        cur = float(v[-1])
    return np.concatenate(vs)[:n], np.concatenate(rs)[:n]


def guide_path(spec, cfg):
    rng = spec.rng(TAG_PROFILE)
    secs = (spec.horizon + spec.warmup_steps + 2) * C.PER * DT
    psi0 = rng.uniform(-np.pi, np.pi)
    slow = {'lost': cfg['lost_ranges']['lead_v'], 'edge': cfg['edge_ranges']['lead_v']}.get(spec.start_kind)
    v, r = guide_profile(rng, spec.family, secs, cfg, rest=(spec.start_kind == 'rest'),
                         all_kinds=spec.horizon >= cfg['mixed_all_kinds_horizon'],
                         run_secs=(spec.horizon + spec.warmup_steps) * C.PER * DT, slow=slow)
    return P.GuidePath.from_rates(v, r, (0.0, 0.0, psi0), family=spec.family)


# ------------------------------------------------------------------ geometry helpers

def _resample(pts, step=1.0):
    d = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(d)])
    grid = np.arange(0.0, s[-1], step)
    return np.stack([np.interp(grid, s, pts[:, 0]), np.interp(grid, s, pts[:, 1])], 1), grid


def _tangents(pts):
    t = np.diff(pts, axis=0)
    t = np.vstack([t, t[-1:]])
    nrm = np.hypot(t[:, 0], t[:, 1])
    ok = nrm > 1e-9
    idx = np.where(ok, np.arange(len(t)), -1)
    idx = np.maximum.accumulate(idx)
    first = np.argmax(ok)
    idx = np.where(idx < 0, first, idx)
    t = t[idx] / nrm[idx][:, None]
    return t


def _seg_point_dist(P, A, B):
    """Distances from points P (n,2) to segments A->B (m,2): (n, m)."""
    AB = B - A
    den = np.maximum((AB ** 2).sum(1), 1e-12)
    AP = P[:, None, :] - A[None, :, :]
    t = np.clip((AP * AB[None]).sum(2) / den[None], 0.0, 1.0)
    Q = A[None] + t[..., None] * AB[None]
    return np.hypot(*(P[:, None, :] - Q).transpose(2, 0, 1))


def dist_polyline_shape(pts, shape):
    """Minimum distance between the polyline `pts` (m,2) and a filled Circle/Rect (0 if they meet)."""
    A, B = pts[:-1], pts[1:]
    if isinstance(shape, Circle):
        d = _seg_point_dist(np.array([[shape.x, shape.y]]), A, B).min()
        return max(0.0, d - shape.r)
    c, s = np.cos(shape.heading), np.sin(shape.heading)
    Rm = np.array([[c, s], [-s, c]])
    la = (A - [shape.x, shape.y]) @ Rm.T
    lb = (B - [shape.x, shape.y]) @ Rm.T
    hl, hw = 0.5 * shape.length, 0.5 * shape.width
    inside = lambda q: (np.abs(q[:, 0]) <= hl) & (np.abs(q[:, 1]) <= hw)
    if inside(la).any() or inside(lb).any():
        return 0.0
    corners = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]])
    E1, E2 = corners, np.roll(corners, -1, axis=0)
    # segment-segment intersection (vectorised over segments x 4 edges)
    def cross(o, a, b):
        return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])
    p1, p2 = la[:, None, :], lb[:, None, :]
    q1, q2 = E1[None], E2[None]
    d1, d2 = cross(q1, q2, p1), cross(q1, q2, p2)
    d3, d4 = cross(p1, p2, q1), cross(p1, p2, q2)
    if (((d1 > 0) != (d2 > 0)) & ((d3 > 0) != (d4 > 0))).any():
        return 0.0
    d = min(_seg_point_dist(la, E1, E2).min(), _seg_point_dist(lb, E1, E2).min(),
            _seg_point_dist(E1, la, lb).min(), _seg_point_dist(E2, la, lb).min())
    return float(d)


def _shape_dist(a, b):
    if isinstance(a, Rect) and isinstance(b, Rect):
        return rect_rect_distance(a, b)
    if isinstance(a, Rect):
        return rect_circle_distance(a, b)
    if isinstance(b, Rect):
        return rect_circle_distance(b, a)
    return max(0.0, float(np.hypot(a.x - b.x, a.y - b.y)) - a.r - b.r)


# ------------------------------------------------------------------ scenes

def _centreline(path):
    x0, y0, p0 = path.poses[0]
    back = np.stack([x0 - np.arange(60.0, 0.0, -1.0) * np.cos(p0), y0 - np.arange(60.0, 0.0, -1.0) * np.sin(p0)], 1)
    xe, ye, pe = path.poses[-1]
    fwd = np.stack([xe + np.arange(1.0, 21.0) * np.cos(pe), ye + np.arange(1.0, 21.0) * np.sin(pe)], 1)
    pts, _ = _resample(np.vstack([back, path.poses[:, :2], fwd]), 1.0)
    return pts


def _channel(rng, centre, cfg):
    w0 = rng.uniform(*cfg['channel_halfwidth'])
    s = np.arange(len(centre), dtype=float)
    knots = np.arange(0.0, s[-1] + cfg['channel_wobble_m'], cfg['channel_wobble_m'])
    wob = rng.uniform(-cfg['channel_wobble'], cfg['channel_wobble'], len(knots))
    half = w0 + np.interp(s, knots, wob)
    t = _tangents(centre)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    sides = []
    for sign in (1.0, -1.0):
        off = centre + sign * half[:, None] * nrm
        d = _seg_point_dist(off, centre[:-1], centre[1:]).min(1)
        sides.append(off[d >= half - 0.5])
    return np.vstack([sides[0], sides[1][::-1]])


def _bay(rng, centre, cfg):
    m = rng.uniform(*cfg['bay_margin'])
    ang = np.linspace(0, 2 * np.pi, 17)[:-1]
    ring = m * np.stack([np.cos(ang), np.sin(ang)], 1)
    cloud = (centre[::5, None, :] + ring[None]).reshape(-1, 2)
    hull = ConvexHull(cloud)
    return cloud[hull.vertices]


def _open(centre):
    lo, hi = centre.min(0) - 150.0, centre.max(0) + 150.0
    return np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])


def _body(rng, kind):
    for k, lo, hi, wlo, whi in S.BODY_KINDS:
        if k == kind:
            break
    if wlo is None:
        return rng.uniform(lo, hi), None
    return rng.uniform(lo, hi), rng.uniform(wlo, whi)


def scene(rng, path, kind, cfg, start_xy):
    centre = _centreline(path)
    if kind == 'channel':
        boundary = _channel(rng, centre, cfg)
    elif kind == 'bay':
        boundary = _bay(rng, centre, cfg)
    else:
        boundary = _open(centre)
    track = np.vstack([centre[20:], ])          # the band bodies keep clear of: 40 m behind the start onward
    t = _tangents(track)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    length = len(track)
    n_bodies = int(round(cfg['body_density'] * length / 100.0))
    kinds = list(cfg['body_weights'])
    w = np.array([cfg['body_weights'][k] for k in kinds], float)
    w /= w.sum()
    start = np.asarray(start_xy, float)[None]
    bodies = []
    for _ in range(n_bodies):
        kind_b = kinds[rng.choice(len(kinds), p=w)]
        for _try in range(30):
            size = _body(rng, kind_b)
            i = rng.integers(length)
            half = size[0] if size[1] is None else 0.5 * np.hypot(size[0], size[1])
            off = rng.choice([-1.0, 1.0]) * rng.uniform(cfg['obstacle_clear'] + half, cfg['obstacle_far'] + half)
            xy = track[i] + off * nrm[i]
            psi = rng.uniform(-np.pi, np.pi)
            name, shape = S.body(kind_b, xy[0], xy[1], psi, size[0] if size[1] is None else size)
            d = dist_polyline_shape(track, shape)
            if not (cfg['obstacle_clear'] <= d <= cfg['obstacle_far']):
                continue
            if dist_polyline_shape(np.vstack([start, start + 1e-3]), shape) < cfg['obstacle_clear']:
                continue
            if not C._in_polygon(shape.x, shape.y, boundary):
                continue
            if any(_shape_dist(shape, s2) < 1.0 for _, s2 in bodies):
                continue
            bodies.append((name, shape))
            break
    return bodies, boundary


# ------------------------------------------------------------------ start states

def start_state(rng, path, d, kind, cfg):
    x0, y0, p0 = path.poses[0]
    o = cfg['offset_ranges']
    state, act = P.nominal(path, None, d)
    if kind == 'lag':
        L = d + rng.uniform(*o['lag'])
        state = np.array([x0 - L * np.cos(p0), y0 - L * np.sin(p0), p0, max(path.v[0] - o['lag_speed'], 0.0), 0.0, 0.0])
    elif kind == 'rest':
        state[3] = 0.0
    elif kind == 'offset':
        while True:
            lat = rng.choice([-1.0, 1.0]) * rng.uniform(*o['lat'])
            lon = rng.choice([-1.0, 1.0]) * rng.uniform(*o['lon'])
            dpsi = rng.choice([-1.0, 1.0]) * np.deg2rad(rng.uniform(*o['heading_deg']))
            du = rng.uniform(-o['speed'], o['speed'])
            sx, sy, _ = path.slot(0, d)
            cand = np.array([sx + lon * np.cos(p0) - lat * np.sin(p0), sy + lon * np.sin(p0) + lat * np.cos(p0),
                             wrap(p0 + dpsi), max(path.v[0] + du, 0.0), 0.0, 0.0])
            f, p, _ = rel_pose(cand[:3], path.pose(0))
            if abs(f) <= o['guide_box'] and abs(p) <= o['guide_box'] \
                    and not C._hits(cand[0], cand[1], cand[2], path.body(0)[1], o['guide_pad']):
                state = cand
                break
    elif kind == 'lost':                # guide centre outside the frame at decision 0 (guide_in_frame false)
        o = cfg['lost_ranges']
        while True:
            L = rng.uniform(*o['lag'])
            dpsi = rng.choice([-1.0, 1.0]) * np.deg2rad(rng.uniform(*o['heading_deg']))
            du = rng.uniform(*o['speed'])
            cand = np.array([x0 - L * np.cos(p0), y0 - L * np.sin(p0), wrap(p0 + dpsi), path.v[0] + du, 0.0, 0.0])
            f, p, _ = rel_pose(cand[:3], path.pose(0))
            if abs(f) > FRAME_HALF or abs(p) > FRAME_HALF:
                state = cand
                break
    elif kind == 'edge':                # guide centre inside the frame with >= EDGE_MARGIN to its edge
        o = cfg['edge_ranges']
        while True:
            L = rng.uniform(*o['lag'])
            lat = rng.choice([-1.0, 1.0]) * rng.uniform(*o['lat'])
            dpsi = rng.choice([-1.0, 1.0]) * np.deg2rad(rng.uniform(*o['heading_deg']))
            du = rng.uniform(*o['speed'])
            cand = np.array([x0 - L * np.cos(p0) - lat * np.sin(p0), y0 - L * np.sin(p0) + lat * np.cos(p0),
                             wrap(p0 + dpsi), max(path.v[0] + du, 0.0), 0.0, 0.0])
            f, p, _ = rel_pose(cand[:3], path.pose(0))
            if abs(f) <= FRAME_HALF - EDGE_MARGIN and abs(p) <= FRAME_HALF - EDGE_MARGIN:
                state = cand
                break
    return state, act


# ------------------------------------------------------------------ d_schedule

def d_schedule(rng, d0, horizon, n_changes, cfg):
    out, prev = [], d0
    if n_changes == 0:
        return out
    while True:
        ks = np.sort(rng.integers(15, horizon - 15, n_changes))
        if n_changes == 1 or np.all(np.diff(ks) >= 10):
            break
    for k in ks:
        while True:
            d = rng.uniform(P.D_MIN, P.D_MAX)
            if abs(d - prev) >= cfg['d_min_change']:
                break
        out.append((int(k), float(d)))
        prev = d
    return out


# ------------------------------------------------------------------ specs

def _spec(cfg, index, seed, family, horizon, start_kind, d_changes, block, d_target=None):
    rng = np.random.default_rng([seed, TAG_SPEC])
    warm = int(rng.integers(cfg['warmup_range'][0], cfg['warmup_range'][1] + 1)) if start_kind == 'warmup' else 0
    d0 = float(rng.uniform(P.D_MIN, P.D_MAX)) if d_target is None else float(d_target)
    if d_target is None and cfg['d_near']['frac'] > 0:
        nr = np.random.default_rng([seed, TAG_DNEAR])
        if nr.uniform() < cfg['d_near']['frac']:
            d0 = float(nr.uniform(*cfg['d_near']['range']))
    nch = int(rng.integers(d_changes[0], d_changes[1] + 1))
    sched = d_schedule(np.random.default_rng([seed, TAG_DSCHED]), d0, horizon + warm, nch, cfg)
    names = list(cfg['scene'])
    pw = np.array([cfg['scene'][k] for k in names], float)
    scene_kind = names[rng.choice(len(names), p=pw / pw.sum())]
    crng = np.random.default_rng([seed, TAG_CAM])
    if crng.uniform() < cfg['clean_prob']:
        day, sev = 'clean', 0.0
    else:
        sev = float(crng.uniform(*cfg['severity']))
        dn = list(cfg['days'])
        dw = np.array([cfg['days'][k] for k in dn], float)
        day = dn[crng.choice(len(dn), p=dw / dw.sum())]
    plant_kind = cfg['plant']
    if cfg['plant_public_frac'] > 0 and np.random.default_rng([seed, TAG_PLANT]).uniform() < cfg['plant_public_frac']:
        plant_kind = 'public'
    density = None
    if cfg['body_density_range'] is not None:
        density = float(np.random.default_rng([seed, TAG_DENSITY]).uniform(*cfg['body_density_range']))
    return EpisodeSpec(index=index, seed=int(seed), family=family, horizon=int(horizon), d_target=d0, d_schedule=sched,
                       start_kind=start_kind, scene_kind=scene_kind, plant_alpha=float(cfg['plant_alpha']),
                       day=day, severity=sev, warmup_steps=warm, block=block, plant_kind=plant_kind, body_density=density)


def specs(cfg):
    out = []
    b = cfg['blocks']
    A = b['A']
    for s in [k for k, n in A['starts'].items() for _ in range(n)]:
        out.append((A['family'], A['horizon'], s, A['d_changes'], 'A'))
    B = b['B']
    i = 0                                                         # start kinds cycle across the whole block
    for fam, n in B['families'].items():
        for _ in range(n):
            out.append((fam, B['horizon'], B['starts'][i % len(B['starts'])], B['d_changes'], 'B'))
            i += 1
    Cb = b['C']
    w = Cb['weights']
    tot = sum(w.values())
    quota = {k: Cb['n'] * v / tot for k, v in w.items()}          # largest-remainder apportionment
    counts = {k: int(np.floor(q)) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - counts[k], reverse=True)[:Cb['n'] - sum(counts.values())]:
        counts[k] += 1
    i = 0
    for fam, n in counts.items():
        for _ in range(n):
            out.append((fam, Cb['horizon'], Cb['starts'][i % len(Cb['starts'])], Cb['d_changes'], 'C'))
            i += 1
    D = b['D']
    for i in range(D['n']):
        out.append((D['family'], D['horizon'], D['starts'][i % len(D['starts'])], D['d_changes'], 'D'))
    base = int(cfg['seed']) * 1_000_000
    return [_spec(cfg, i, base + i, *args) for i, args in enumerate(out)]


def eval_specs(cfg, base_seed, horizon=180):
    """8 families x d {8, 13, 18} x 2 draws, nominal start, d fixed (48) + 8 families x 2 offset starts (16)."""
    out = []
    for fam in FAMILIES:
        for d in (8.0, 13.0, 18.0):
            for _ in range(2):
                i = len(out)
                out.append(_spec(cfg, i, base_seed + i, fam, horizon, 'nominal', (0, 0), 'eval', d_target=d))
    for fam in FAMILIES:
        for _ in range(2):
            i = len(out)
            out.append(_spec(cfg, i, base_seed + i, fam, horizon, 'offset', (0, 0), 'eval'))
    return out


# ------------------------------------------------------------------ Episode

def episode(spec, cfg, bodies=True):
    path = guide_path(spec, cfg)
    state, act = start_state(spec.rng(TAG_START), path, spec.d_target, spec.start_kind, cfg)
    density = cfg['body_density'] if spec.body_density is None else spec.body_density
    scfg = dict(cfg, body_density=density if bodies else 0.0)
    bds, boundary = scene(spec.rng(TAG_SCENE), path, spec.scene_kind, scfg, state[:2])
    return C.Episode(path, bds, boundary=boundary, init_state=state, init_actuator=act,
                     d_target=spec.d_target, d_schedule=spec.d_schedule,
                     horizon=spec.horizon + spec.warmup_steps, seed=spec.seed,
                     family=spec.family, episode_id=spec.index)

