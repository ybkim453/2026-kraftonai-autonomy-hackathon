import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import sys, json, math, re, pathlib
import numpy as np
from usvnav import coursefile as cf
from usvnav.geometry import Rect, polygon_distance

X_START, X_GOAL = 74.7107, 325.2893
import os

BUOYS = tuple(int(v) for v in os.environ["GEN_BUOYS"].split(",")) if os.environ.get("GEN_BUOYS") else None


LANES = tuple(int(v) for v in os.environ["GEN_LANES"].split(",")) if os.environ.get("GEN_LANES") else None
VLANE = tuple(float(v) for v in os.environ["GEN_VLANE"].split(",")) if os.environ.get("GEN_VLANE") else None


CLUTTER = dict(islands=(6, 12), moored=(3, 7)) if LANES else {}


LANE_AT_WP = os.environ.get("GEN_LANE_AT_WP") == "1"
TIERS = {
    "easy":   dict(amp=(0, 10), W0=(80, 110), Wa=(0, 10), constr=0.0, buoys=(4, 14), islands=(0, 2), moored=(0, 3),
                   wall=0.0, pair=0.15, pair_gap=(6.0, 9.0), lanes=(0, 1), vlane=(0.5, 1.3), dock=0.2, pocket=0.0),
    "medium": dict(amp=(5, 22), W0=(60, 90), Wa=(5, 15), constr=0.25, buoys=(10, 25), islands=(2, 5), moored=(2, 5),
                   wall=0.4, pair=0.3, pair_gap=(5.0, 7.0), lanes=(1, 2), vlane=(0.8, 2.0), dock=0.3, pocket=0.0),
    "hard":   dict(amp=(15, 35), W0=(45, 75), Wa=(5, 15), constr=0.5, buoys=(15, 30), islands=(3, 7), moored=(3, 6),
                   wall=0.75, pair=0.5, pair_gap=(4.0, 5.0), lanes=(1, 3), vlane=(1.0, 2.5), dock=0.4, pocket=0.35),
}
ROUTES = ("along", "along", "zigzag", "outback", "outback", "bend")


def R(x):
    return round(float(x), 4)


class River:
    def __init__(self, rng, t):
        xs = np.arange(0.0, 400.01, 10.0)
        A1 = rng.uniform(*t["amp"]); P1 = rng.uniform(200, 500); f1 = rng.uniform(0, 2 * math.pi)
        A2 = rng.uniform(0, 0.3 * A1 + 2); P2 = rng.uniform(80, 160); f2 = rng.uniform(0, 2 * math.pi)
        c = 75 + A1 * np.sin(2 * math.pi * xs / P1 + f1) + A2 * np.sin(2 * math.pi * xs / P2 + f2)
        W0 = rng.uniform(*t["W0"]); Wa = rng.uniform(*t["Wa"])
        w = W0 + Wa * np.sin(2 * math.pi * xs / rng.uniform(150, 400) + rng.uniform(0, 2 * math.pi))
        if rng.random() < t["constr"]:
            xc, sg = rng.uniform(120, 300), rng.uniform(15, 35)
            w = w - rng.uniform(0.3, 0.55) * W0 * np.exp(-((xs - xc) / sg) ** 2)
        w = np.maximum(w, 30.0)
        yb, yt = c - w / 2, c + w / 2
        sh = np.minimum(0.0, 146.0 - yt.max()) + np.maximum(0.0, 4.0 - yb.min())
        yb, yt = np.clip(yb + sh, 3.0, 147.0), np.clip(yt + sh, 3.0, 147.0)
        bad = yt - yb < 30.0
        yb[bad], yt[bad] = (yb[bad] + yt[bad]) / 2 - 15, (yb[bad] + yt[bad]) / 2 + 15
        self.xs, self.yb, self.yt = xs, yb, yt
        self.berths = {"b": [], "t": []}

    def bot(self, x): return float(np.interp(x, self.xs, self.yb))
    def top(self, x): return float(np.interp(x, self.xs, self.yt))
    def mid(self, x): return 0.5 * (self.bot(x) + self.top(x))
    def at(self, x, f): return (x, self.bot(x) + f * (self.top(x) - self.bot(x)))

    def slope(self, side, x):
        f = self.bot if side == "b" else self.top
        return (f(x + 4) - f(x - 4)) / 8.0

    def add_berth(self, side, x):
        """A 6 m x 6+ m slip cut into one bank at x (back wall 6 m, NOTCH_WALL_M / NOTCH_SIDE_M)."""
        f = self.bot if side == "b" else self.top
        y1, y2 = f(x - 3), f(x + 3)
        if side == "b":
            back = min(y1, y2) - 6.0
            if back < 0.5: return None
        else:
            back = max(y1, y2) + 6.0
            if back > 149.5: return None
        for s, bx in self.berths[side]:
            if abs(bx - x) < 20: return None
        self.berths[side].append((back, x))
        mouth = min(y1, y2) if side == "b" else max(y1, y2)
        return dict(side=side, x=x, back=back, mouth=mouth)

    def boundary(self):
        def bank(side):
            ys = self.yb if side == "b" else self.yt
            pts = [(x, y) for x, y in zip(self.xs, ys)]
            for back, x in sorted(self.berths[side], key=lambda b: b[1]):
                f = self.bot if side == "b" else self.top
                pts = [p for p in pts if not (x - 3.5 <= p[0] <= x + 3.5)]
                notch = [(x - 3, f(x - 3)), (x - 3, back), (x + 3, back), (x + 3, f(x + 3))]
                k = next(i for i, p in enumerate(pts) if p[0] > x)
                pts = pts[:k] + notch + pts[k:]
            return pts
        b = bank("b")
        t = bank("t")[::-1]
        return [[R(x), R(y)] for x, y in b + t]


def ramp_speeds(pts, vc, n_slow_a, n_slow_b):
    """0.5 m/s for the first n_slow_a and last n_slow_b points (inside the berths), ramped to vc with
    max(a, b) * |b - a| / d <= 0.18 (A_MAX 0.2)."""
    n = len(pts)
    d = np.linalg.norm(np.diff(np.asarray(pts), axis=0), axis=1)
    up = np.full(n, vc)
    up[:n_slow_a] = 0.5
    for i in range(n_slow_a, n):
        up[i] = min(up[i], (up[i - 1] + math.sqrt(up[i - 1] ** 2 + 4 * 0.18 * d[i - 1])) / 2)
    dn = np.full(n, vc)
    if n_slow_b:
        dn[n - n_slow_b:] = 0.5
        for i in range(n - n_slow_b - 1, -1, -1):
            dn[i] = min(dn[i], (dn[i + 1] + math.sqrt(dn[i + 1] ** 2 + 4 * 0.18 * d[i])) / 2)
    return [R(v) for v in np.minimum(up, dn)]


def bezier(p0, p1, p2, p3, step=2.0):
    ts = np.linspace(0, 1, 400)
    P = ((1 - ts) ** 3)[:, None] * p0 + (3 * (1 - ts) ** 2 * ts)[:, None] * p1 + \
        (3 * (1 - ts) * ts ** 2)[:, None] * p2 + (ts ** 3)[:, None] * p3
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    k = np.interp(np.arange(0, s[-1], step), s, np.arange(len(P)))
    out = [P[int(round(i))] for i in k] + [P[-1]]
    return [tuple(map(float, p)) for p in out]


def vessels(rng, n, Lmax, Wmax):
    return [{"length_m": R(rng.uniform(3.0, Lmax)), "width_m": R(rng.uniform(1.2, Wmax))} for _ in range(n)]


def crossing_lane(rng, river, x, vc):
    """Berth in one bank to a berth in the other, smooth S-curve in between (L10, L11)."""
    xb, xt = x, x + (rng.uniform(-4, 4) if LANE_AT_WP else rng.uniform(-25, 25))
    if rng.random() < 0.5: a, b = ("b", xb), ("t", xt)
    else: a, b = ("t", xb), ("b", xt)
    if abs(river.slope(a[0], a[1])) > 0.3 or abs(river.slope(b[0], b[1])) > 0.3: return None
    ba = river.add_berth(*a)
    if ba is None: return None
    bb = river.add_berth(*b)
    if bb is None:
        river.berths[a[0]].pop(); return None
    sa = 1.0 if ba["side"] == "b" else -1.0
    sb = -sa
    p0 = np.array([ba["x"], ba["mouth"] + sa * 4.0]); p3 = np.array([bb["x"], bb["mouth"] + sb * 4.0])
    k = abs(p3[1] - p0[1]) * 0.4
    curve = bezier(p0, p0 + [0, sa * k], p3 + [0, sb * k], p3)
    pts = [(ba["x"], ba["back"]), (ba["x"], ba["mouth"])] + curve + [(bb["x"], bb["mouth"]), (bb["x"], bb["back"])]
    pts = [p for i, p in enumerate(pts) if i == 0 or math.dist(p, pts[i - 1]) > 0.8]
    sp = ramp_speeds(pts, vc, 2, 2)
    Wmax = rng.uniform(1.5, 4.0)
    return {"class": "moving_vessel", "closed": False, "route": [[R(x), R(y)] for x, y in pts], "speeds_mps": sp,
            "headway_s": 30.0, "offset_s": 0.0, "vessels": vessels(rng, int(rng.integers(1, 5)), 10.0, Wmax)}


def along_lane(rng, river, f, vc, reverse):
    xs = np.arange(0.0, 400.01, 4.0)
    pts = [river.at(x, f) for x in xs]
    if reverse: pts = pts[::-1]
    return {"class": "moving_vessel", "closed": False, "route": [[R(x), R(y)] for x, y in pts], "speeds_mps": [R(vc)] * len(pts),
            "headway_s": 40.0, "offset_s": 0.0, "vessels": vessels(rng, int(rng.integers(1, 4)), 12.0, rng.uniform(1.5, 4.0))}


def rect(cls, x, y, L, W, h):
    return {"class": cls, "primitive": "rect", "x": R(x), "y": R(y), "length_m": R(L), "width_m": R(W), "heading_rad": round(float(h), 6)}


def buoy(x, y):
    return {"class": "buoy", "primitive": "circle", "x": R(x), "y": R(y), "diameter_m": 0.6}


def leg_ok(a, b):
    d = math.dist(a, b)
    return 40.0 <= d <= 160.0


def route(rng, river, kind, nwp):
    """Waypoints for RULES §1-1 (across, out-and-back with the goal beside the start, U-turn legs) and §1-8."""
    for _ in range(200):
        xs0 = X_START if rng.random() < 0.8 else rng.uniform(15, 120)
        start = river.at(xs0, rng.uniform(0.25, 0.75))
        pts = [start]
        ok = True
        if kind in ("along", "bend"):
            xg = X_GOAL if rng.random() < 0.8 else rng.uniform(280, 385)
            n = nwp
            xk = np.linspace(xs0, xg, n + 1)[1:] + np.r_[rng.uniform(-8, 8, n - 1), 0.0]
            for i, x in enumerate(xk):
                f = (0.22 if i % 2 == 0 else 0.78) if kind == "bend" else rng.uniform(0.2, 0.8)
                pts.append(river.at(x, f))
        elif kind == "zigzag":
            x = xs0
            lo = rng.random() < 0.5
            for i in range(nwp):
                x = min(385.0, x + rng.uniform(15, 60))
                pts.append(river.at(x, 0.15 if lo else 0.85)); lo = not lo
        else:
            nout = max(1, nwp // 2)
            xfar = rng.uniform(220, 330)
            out = np.linspace(xs0, xfar, nout + 1)[1:]
            for x in out: pts.append(river.at(x, rng.uniform(0.2, 0.8)))
            back = np.linspace(xfar, xs0, nwp - nout + 1)[1:-1]
            for x in back: pts.append(river.at(x, rng.uniform(0.2, 0.8)))
            pts.append(start if rng.random() < 0.7 else (start[0] + rng.uniform(-12, 12), start[1] + rng.uniform(-8, 8)))
        for a, b in zip(pts, pts[1:]):
            if not leg_ok(a, b): ok = False; break
        if ok and 2 <= len(pts) - 1 <= 10:
            return pts
    return None


def generate(seed, tier, kind):
    rng = np.random.default_rng(seed)
    t = TIERS[tier]
    river = River(rng, t)
    nwp = int(rng.integers(2, 6)) if tier == "easy" else int(rng.integers(3, 8)) if tier == "medium" else int(rng.integers(4, 11))
    pts = route(rng, river, kind, nwp)
    if pts is None: return None
    start, wps = pts[0], pts[1:]
    h0 = math.atan2(wps[0][1] - start[1], wps[0][0] - start[0]) + rng.uniform(-0.5, 0.5)
    bodies = []
    wx = [p[0] for p in pts]


    lanes = []
    t = dict(t, **({"lanes": LANES} if LANES else {}), **({"vlane": VLANE} if VLANE else {}), **CLUTTER)
    nl = int(rng.integers(t["lanes"][0], t["lanes"][1] + 1))
    lane_x = []
    if nl and rng.random() < 0.75:
        for _ in range(nl * 6):
            if len(lanes) >= nl: break
            if LANE_AT_WP and len(wps) > 1:
                w = wps[int(rng.integers(0, len(wps) - 1))]
                x = w[0] + rng.choice([-1, 1]) * rng.uniform(3, 8)
            else:
                x = rng.uniform(max(min(wx) + 25, 20), min(max(wx) - 15, 370))
            if any(abs(x - q) < 45 for q in lane_x) or abs(x - start[0]) < 30: continue
            L = crossing_lane(rng, river, x, rng.uniform(*t["vlane"]))
            if L: lanes.append(L); lane_x.append(x)
    elif nl:
        fs = [0.3, 0.7][:nl] if nl > 1 else [rng.uniform(0.3, 0.7)]
        for f in fs:
            lanes.append(along_lane(rng, river, f, rng.uniform(*t["vlane"]), rng.random() < 0.5))

    def free_spot(x, y, r):
        if math.dist((x, y), start) < r + 10: return False
        return all(math.dist((x, y), w) > r + 9 for w in wps)


    walls_x = []
    if rng.random() < t["wall"]:
        legs = sorted(range(len(pts) - 1), key=lambda i: -abs(pts[i + 1][0] - pts[i][0]))
        for i in legs[:1 + (tier == "hard")]:
            a, b = pts[i], pts[i + 1]
            xw = 0.5 * (a[0] + b[0]) + rng.uniform(-6, 6)
            if any(abs(xw - q) < 20 for q in lane_x): continue
            yl = a[1] + (b[1] - a[1]) * (xw - a[0]) / (b[0] - a[0] + 1e-9)
            yl = min(max(yl, river.bot(xw) + 6), river.top(xw) - 6)
            gn = rng.uniform(4.0, 5.0) if tier == "hard" else rng.uniform(5.0, 8.0)
            gaps = [(yl + rng.uniform(-6, 6), gn)]
            if rng.random() < (0.7 if tier != "hard" else 0.55):
                side = 1 if yl - river.bot(xw) < river.top(xw) - yl else -1
                gaps.append((yl + side * rng.uniform(18, 30), rng.uniform(8, 16)))
            tilt = 0.0
            y, yend = river.bot(xw) - 3, river.top(xw) + 3
            gaps.sort()
            while y < yend:
                g = next((g for g in gaps if g[0] - g[1] / 2 <= y + 3 and y < g[0] + g[1] / 2), None)
                if g is not None:
                    y = g[0] + g[1] / 2; continue
                W = rng.uniform(4.0, 7.0)
                nxt = next((g[0] - g[1] / 2 for g in gaps if g[0] - g[1] / 2 > y), 1e9)
                W = min(W, max(4.0, nxt - y))
                L = rng.uniform(8.0, 18.0)
                yc = y + W / 2
                if nxt - y < 4.0:
                    yc = nxt - W / 2
                bodies.append(rect("pier", xw, yc, L, W, tilt if abs(yc - gaps[0][0]) < 12 else 0.0))
                y = yc + W / 2
            walls_x.append(xw)
            if rng.random() < t["pocket"]:
                yg, g = gaps[0]
                dx = 12.0 if b[0] > a[0] else -12.0
                bodies.append(rect("pier", xw + dx, yg, 8.0, 10.0, 0.0))
                bodies.append(rect("pier", xw + dx / 2, yg + g / 2 + 2.5, 8.0, 5.0, 0.0))
                bodies.append(rect("pier", xw + dx / 2, yg - g / 2 - 2.5, 8.0, 5.0, 0.0))


    if rng.random() < t["pair"]:
        i = int(rng.integers(0, len(pts) - 1))
        a, b = np.array(pts[i]), np.array(pts[i + 1])
        m = a + rng.uniform(0.35, 0.65) * (b - a)
        u = (b - a) / np.linalg.norm(b - a); n = np.array([-u[1], u[0]])
        h = math.atan2(u[1], u[0])
        g = rng.uniform(*t["pair_gap"]); L = rng.uniform(14, 30)
        for sgn in (1, -1):
            W = rng.uniform(3.5, 8.0)
            c = m + sgn * n * (g / 2 + W / 2) + rng.uniform(-3, 3) * u
            bodies.append(rect("moored_vessel", c[0], c[1], L, W, h))


    if rng.random() < t["dock"] and kind != "outback":
        gx, gy = wps[-1]
        side = "b" if gy - river.bot(gx) < river.top(gx) - gy else "t"
        bank_y = river.bot(gx) if side == "b" else river.top(gx)
        sg = -1.0 if side == "b" else 1.0
        W = rng.uniform(5, 15); L = rng.uniform(10, 30)
        face = gy + sg * rng.uniform(5.3, 6.5)
        if (bank_y - face) * sg > 1.0:
            bodies.append(rect("dock", gx + rng.uniform(-L / 3, L / 3), face + sg * W / 2, L, W, math.atan(river.slope(side, gx))))
            for k in range(int(rng.integers(0, 3))):
                bodies.append(buoy(gx + rng.uniform(-10, 10), gy + rng.uniform(-8, 8)))


    for _ in range(int(rng.integers(*t["moored"]) + 1)):
        x = rng.uniform(10, 390); side = "b" if rng.random() < 0.5 else "t"
        L, W = rng.uniform(10, 40), rng.uniform(3, 10)
        off = W / 2 + rng.uniform(0.0, 4.0)
        y = river.bot(x) + off if side == "b" else river.top(x) - off
        if free_spot(x, y, L / 2): bodies.append(rect("moored_vessel", x, y, L, W, math.atan(river.slope(side, x))))


    for _ in range(int(rng.integers(*t["islands"]) + 1)):
        x = rng.uniform(20, 380); y = river.bot(x) + rng.uniform(0.25, 0.75) * (river.top(x) - river.bot(x))
        if not free_spot(x, y, 12): continue
        for k in range(int(rng.integers(1, 4))):
            bodies.append(rect("pier", x + rng.uniform(-4, 4), y + rng.uniform(-5, 5), rng.uniform(8, 20), rng.uniform(4, 10), rng.uniform(-1.5, 1.5)))
        if rng.random() < 0.2:
            bodies.append(rect("moored_vessel", x + rng.uniform(-6, 6), y + rng.uniform(-8, 8), rng.uniform(10, 30), rng.uniform(3, 8), rng.uniform(-0.6, 0.6)))


    nb = BUOYS if BUOYS else t["buoys"]
    for _ in range(int(rng.integers(*nb) + 1)):
        x = rng.uniform(3, 397); y = river.bot(x) + rng.uniform(0.05, 0.95) * (river.top(x) - river.bot(x))
        if free_spot(x, y, 0.3) and all(math.dist((x, y), (b["x"], b["y"])) > 0.5 * b.get("length_m", 0) + 2.0 for b in bodies):
            bodies.append(buoy(x, y))

    d = {"format": "usvnav-course/2", "world": {"boundary": river.boundary()},
         "start": {"x": R(start[0]), "y": R(start[1]), "heading_rad": round(math.atan2(math.sin(h0), math.cos(h0)), 6)},
         "waypoints": [{"x": R(x), "y": R(y), "arrival_radius_m": 5.0 if i < len(wps) - 1 else 3.0} for i, (x, y) in enumerate(wps)],
         "bodies": bodies, "traffic": [], "lanes": lanes}
    for L in lanes:
        L["offset_s"] = R(-rng.uniform(0, L["headway_s"]))
    return repair(d, rng)


def repair(d, rng):
    """Drop bodies a rule names (keep-clear, L1, start), fix lane timing (L3/L4 headway, L8 offset);
    reject on anything else (connected, shoreline, L5, ...)."""
    for it in range(30):
        try:
            c = cf.from_dict(d)
        except Exception:
            return None
        probs = cf.validate(c, strict_sizes=True)
        if not probs:
            return d
        drop, again = set(), False
        for p in probs:
            m = p["message"]; r = p["rule"]
            bi = [int(k) for k in re.findall(r"bodies\[(\d+)\]", m)]
            li = [int(k) for k in re.findall(r"lanes\[(\d+)\]", m)]
            if r in ("keep-clear", "L1", "L4", "L9") and bi:
                drop.update(bi)
            elif r == "start" or r == "L1" and "shoreline" in m:
                return None
            elif r in ("L3", "L4") and li:
                d["lanes"][li[0]]["headway_s"] = R(d["lanes"][li[0]]["headway_s"] * 1.25); again = True
            elif r == "L8" and li:
                L = d["lanes"][li[0]]; L["offset_s"] = R(L["offset_s"] - 9.0 if L["offset_s"] - 9.0 > -L["headway_s"] else L["offset_s"] + L["headway_s"] - 9.0); again = True
            elif r == "L7" and li:
                d["lanes"].pop(li[0]); again = True; break
            else:
                return None
        if drop:
            d["bodies"] = [b for i, b in enumerate(d["bodies"]) if i not in drop]
        elif not again:
            return None
    return None


if __name__ == "__main__":

    out, n, master = resolve(sys.argv[1], HERE), int(sys.argv[2]), int(sys.argv[3])
    shard, nsh = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1)
    out.mkdir(parents=True, exist_ok=True)
    mix = ["easy"] * 3 + ["medium"] * 4 + ["hard"] * 3
    first = int(os.environ.get("GEN_FIRST", "0"))
    for i in range(first + shard, first + n, nsh):
        tier, kind = mix[i % len(mix)], ROUTES[(i * 7 + i // len(mix)) % len(ROUTES)]
        rng = np.random.default_rng([master, i])
        for attempt in range(400):
            seed = int(rng.integers(0, 2 ** 31))
            d = generate(seed, tier, kind)
            if d is not None:
                break
        else:
            print("FAILED", i, tier, kind); continue
        name = f"e{i:02d}-{tier[0]}-{kind}"
        (out / f"{name}.json").write_text(json.dumps(d, indent=1) + "\n")
        c = cf.load(out / f"{name}.json")
        assert not cf.validate(c, strict_sizes=True)
        cls = [b["class"] for b in d["bodies"]]
        info = dict(name=name, tier=tier, route=kind, gen_seed=seed, ep_seed=int(rng.integers(0, 2 ** 31)), attempts=attempt + 1,
                    n_wp=len(d["waypoints"]), lanes=len(d["lanes"]), vmax_lane=max([max(L["speeds_mps"]) for L in d["lanes"]], default=0),
                    n_buoy=cls.count("buoy"), n_pier=cls.count("pier"), n_moored=cls.count("moored_vessel"), n_dock=cls.count("dock"))
        (out / f"{name}.info.json").write_text(json.dumps(info) + "\n")
        print(json.dumps(info), flush=True)
