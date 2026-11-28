"""The reference-camera model: day x severity anchors (SHARED/camera_analysis.md section 1/4) interpolated by
severity, an episode coefficient on the deviation from identity, section 5 clipping, and per-frame effects keyed
on (seed, k)."""
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter

SEV = np.array([0.5, 1.0, 1.35])
# anchors at severity 0.5 / 1.0 / 1.35; a missing cell copies its neighbour (sunny 0.5, rain 0.5)
ANCHORS = {
    'sunny':    dict(g=(0.95, 0.95, 0.93), b=(3, 3, -2),   fog=(0, 0, 0),   noise=(4.6, 4.6, 4.6), flick=(0.08, 0.08, 0.14),
                     stripe=(17, 17, 23), glint=(19, 19, 11), streak=(0, 0, 0), tdisc=(0, 0, 0)),
    'overcast': dict(g=(0.79, 0.78, 0.65), b=(8, 0, 2),    fog=(0, 0, 0),   noise=(2.5, 2.9, 3.5), flick=(0.04, 0.15, 0.14),
                     stripe=(6, 10, 11), glint=(5, 5, 6), streak=(0, 0, 0), tdisc=(0, 0, 0)),
    'fog':      dict(g=(0.86, 0.57, 0.33), b=(21, 44, 46), fog=(5, 9, 11),  noise=(0.8, 3.9, 6.0), flick=(0.07, 0.07, 0.08),
                     stripe=(6, 7, 3), glint=(2, 0, 0), streak=(0, 0, 0), tdisc=(0, 0, 0)),
    'rain':     dict(g=(0.52, 0.52, 0.38), b=(10, 10, 16), fog=(0, 2, 3),   noise=(6.7, 6.7, 10.0), flick=(0.16, 0.16, 0.15),
                     stripe=(0, 0, 0), glint=(0, 0, 0), streak=(11.5, 11.5, 12.5), tdisc=(15, 15, 30)),
}
CLIP = dict(g=(0.25, 1.05), b=(-5, 60), fog=(0, 15), noise=(0, 12), flick=(0.03, 0.2), stripe=(0, 28),
            glint=(0, 30), streak=(0, 25), tdisc=(0, 30))
# stripe anchors and clip are in cam_stripes.py metric units (the §1/§4 'p2p' column); that metric reads
# STRIPE_METRIC x the true p2p of a sinusoid (mean over lambda 7-16 px, _workspace/checks/stripe_metric_scale.log)
STRIPE_METRIC = 5.1
_YY, _XX = np.mgrid[0:128, 0:128]
_RR = np.hypot(_YY - 63.5, _XX - 63.5)
_FOG_RAD = np.clip((_RR - 12.0) / (45.0 - 12.0), 0.0, 1.0)


def _interp(sev, vals):
    """Linear in severity through the three anchors, extrapolated linearly beyond them."""
    v = np.asarray(vals, float)
    if sev <= SEV[1]:
        return v[0] + (v[1] - v[0]) * (sev - SEV[0]) / (SEV[1] - SEV[0])
    return v[1] + (v[2] - v[1]) * (sev - SEV[1]) / (SEV[2] - SEV[1])


@dataclass
class CamParams:
    g: float
    b: np.ndarray
    fog: float
    noise: float
    flick_std: float
    flick_phi: float
    blur: float
    vig_v: float
    vig_p: float
    stripe_amp: float
    stripe_lambda: float
    stripe_angle: float
    glints: float
    discs: list = field(default_factory=list)
    bands: list = field(default_factory=list)
    streaks: np.ndarray = None
    tdiscs: np.ndarray = None


def sample(rng, day, severity):
    a = ANCHORS[day]
    c = rng.uniform(0.7, 1.3)
    def eff(name):
        lo, hi = CLIP[name]
        return float(np.clip(c * _interp(severity, a[name]), lo, hi))
    g = float(np.clip(1.0 + c * (_interp(severity, a['g']) - 1.0), *CLIP['g']))
    b = float(np.clip(c * _interp(severity, a['b']), *CLIP['b']))
    ratio = np.array([rng.uniform(0.82, 0.90), rng.uniform(0.94, 0.97), 1.0])
    p = CamParams(g=g, b=b * ratio, fog=eff('fog'), noise=eff('noise'), flick_std=eff('flick'),
                  flick_phi=rng.uniform(0.2, 0.85), blur=rng.uniform(0.3, 2.0),
                  vig_v=rng.uniform(0.0, 0.7), vig_p=rng.uniform(2.5, 4.5),
                  stripe_amp=0.5 * eff('stripe') / STRIPE_METRIC, stripe_lambda=rng.uniform(7.0, 16.0),
                  stripe_angle=rng.uniform(0, np.pi), glints=eff('glint'))
    for _ in range(rng.integers(0, 9)):
        p.discs.append((rng.uniform(4, 124), rng.uniform(4, 124), rng.uniform(2, 7),
                        rng.uniform(0.85, 1.1), rng.uniform(1.05, 1.2)))
    for _ in range(rng.integers(0, 3)):
        p.bands.append((rng.uniform(0, np.pi), rng.uniform(-60, 60), rng.uniform(15, 30), rng.uniform(0, 25)))
    n_streak = eff('streak')
    if n_streak > 0:
        life = rng.integers(1, 5, size=int(n_streak * 404 / 2.5) + 1)
        birth = rng.uniform(-4, 400, size=len(life))
        ang = np.deg2rad(rng.uniform(-20, 20))
        ln = rng.uniform(20, 160, len(life))                     # up to the whole frame (§2.8 length p90 105-116 px)
        p.streaks = np.stack([birth, life, rng.uniform(-64, 64, len(life)), np.full(len(life), ang),
                              rng.uniform(2.5, 5, len(life)), rng.uniform(20, 30, len(life)),
                              rng.uniform(-64, 64, len(life)) - 0.5 * ln, ln], 1)     # centred on the frame
    n_td = eff('tdisc')
    if n_td > 0:
        life = rng.integers(1, 3, size=int(n_td * 404 / 1.5) + 1)
        birth = rng.uniform(-2, 400, size=len(life))
        p.tdiscs = np.stack([birth, life, rng.uniform(2, 124, len(life)), rng.uniform(2, 124, len(life)),
                             rng.uniform(2, 5, len(life)), rng.uniform(0.85, 1.1, len(life)),
                             rng.uniform(1.05, 1.2, len(life))], 1)
    return p


def _flicker_gain(seed, k, p):
    e = np.random.default_rng([int(seed), 1003]).normal(size=k + 1)
    lg = e[0] * p.flick_std
    s = p.flick_std * np.sqrt(1.0 - p.flick_phi ** 2)
    for i in range(1, k + 1):
        lg = p.flick_phi * lg + s * e[i]
    return float(np.exp(lg))


def _disc(f, x, y, r, inner, rim):
    d = np.hypot(_YY - y, _XX - x)
    core = np.clip(r - d, 0.0, 1.0)
    ring = np.clip(1.0 - np.abs(d - r), 0.0, 1.0)
    fac = 1.0 + core * (inner - 1.0) + ring * (rim - 1.0)
    f *= fac[..., None]


def _line(f, ang, offset, width, bright, y0=None, x0=None, seg=None):
    c, s = np.cos(ang), np.sin(ang)
    dist = (_XX - 63.5) * c + (_YY - 63.5) * s - offset
    w = np.exp(-0.5 * (dist / (0.5 * width)) ** 2)
    if seg is not None:
        along = -(_XX - 63.5) * s + (_YY - 63.5) * c
        w = w * ((along >= seg[0]) & (along <= seg[0] + seg[1]))
    f += bright * w[..., None]


def apply(frame, ctx, p):
    f = frame.astype(np.float64)
    k, seed = ctx.k, ctx.seed
    rng = np.random.default_rng([int(seed), int(k), 1002])
    # colour transform, fog radial growth, vignette, blur
    f = f * p.g + p.b
    if p.fog > 0:
        f += (p.fog * _FOG_RAD)[..., None] * (p.b / max(p.b[2], 1e-9))
    f *= (1.0 - p.vig_v * (_RR / 90.0) ** p.vig_p)[..., None]
    f = gaussian_filter(f, (p.blur, p.blur, 0), mode='nearest')
    # overlays on the water: stripes, glints
    water = ctx.water
    if p.stripe_amp > 0:
        ph = rng.uniform(0, 2 * np.pi)
        pat = p.stripe_amp * np.sin(2 * np.pi * (_XX * np.cos(p.stripe_angle) + _YY * np.sin(p.stripe_angle)) / p.stripe_lambda + ph)
        f += (pat * water)[..., None]
    if p.glints > 0:
        n = rng.poisson(p.glints)
        ys, xs = np.nonzero(water)
        if n > 0 and len(ys) > 0:
            pick = rng.integers(len(ys), size=n)
            spot = np.zeros((128, 128))
            spot[ys[pick], xs[pick]] = rng.uniform(80, 110, n)
            spot = gaussian_filter(spot, rng.uniform(1.0, 1.5)) * (2 * np.pi * 1.5)
            f += spot[..., None]
    # image-anchored overlays: rain streaks, transient discs, static discs, light bands
    if p.streaks is not None:
        act = p.streaks[(p.streaks[:, 0] <= k) & (k < p.streaks[:, 0] + p.streaks[:, 1])]
        for birth, life, off, ang, width, bright, a0, ln in act:
            _line(f, ang, off, width, bright, seg=(a0, ln))
    if p.tdiscs is not None:
        act = p.tdiscs[(p.tdiscs[:, 0] <= k) & (k < p.tdiscs[:, 0] + p.tdiscs[:, 1])]
        for birth, life, x, y, r, inner, rim in act:
            _disc(f, x, y, r, inner, rim)
    for x, y, r, inner, rim in p.discs:
        _disc(f, x, y, r, inner, rim)
    for ang, off, width, bright in p.bands:
        _line(f, ang, off, width, bright)
    # flicker, noise
    f *= _flicker_gain(seed, k, p)
    if p.noise > 0:
        f += rng.normal(0.0, p.noise, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


def clean(frame, ctx):
    return frame


def make(spec):
    """The camera function for one episode: identity for severity 0, else `apply` with parameters drawn once
    from (seed, 1001)."""
    if spec.day == 'clean' or spec.severity <= 0:
        return clean
    p = sample(np.random.default_rng([int(spec.seed), 1001]), spec.day, spec.severity)

    def refcam(frame, ctx):
        return apply(frame, ctx, p)
    return refcam
