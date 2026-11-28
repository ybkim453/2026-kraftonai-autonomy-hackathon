import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import sys, json, math, heapq
import numpy as np
from usvnav import coursefile as cf
from usvnav.freespace import FreeSpace

SQ2 = math.sqrt(2.0)
NB = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, SQ2), (1, -1, SQ2), (-1, 1, SQ2), (-1, -1, SQ2)]


def disc(fs, p, r):
    i0, j0 = fs.cell_of(*p)
    k = int(math.floor(r / fs.cell))
    out = []
    for di in range(-k, k + 1):
        for dj in range(-k, k + 1):
            if (di * di + dj * dj) * fs.cell ** 2 <= r * r:
                i, j = i0 + di, j0 + dj
                if 0 <= i < fs.nx and 0 <= j < fs.ny:
                    out.append((i, j))
    return out


def shortest(fs, free, src, dst):
    """multi-source Dijkstra (8-neighbour) on free cells; returns (length_m, reached_cell)."""
    nx, ny = fs.nx, fs.ny
    dist = {}
    h = []
    for c in src:
        if free[c]:
            dist[c] = 0.0; h.append((0.0, c))
    heapq.heapify(h)
    tgt = set(c for c in dst if free[c])
    while h:
        d, (i, j) = heapq.heappop(h)
        if d > dist.get((i, j), 1e18): continue
        if (i, j) in tgt: return d * fs.cell, (i, j)
        for di, dj, w in NB:
            a, b = i + di, j + dj
            if 0 <= a < nx and 0 <= b < ny and free[a, b]:
                nd = d + w
                if nd < dist.get((a, b), 1e18):
                    dist[(a, b)] = nd; heapq.heappush(h, (nd, (a, b)))
    return None, None


def widest(fs, src, dst):
    """max-min centre clearance over 8-connected routes from any src cell to any dst cell."""
    C = fs.clearance
    best = {}
    h = []
    for c in src:
        v = float(C[c]); best[c] = v; h.append((-v, c))
    heapq.heapify(h)
    tgt = set(dst)
    while h:
        nv, (i, j) = heapq.heappop(h)
        v = -nv
        if v < best.get((i, j), -1e18): continue
        if (i, j) in tgt: return v
        for di, dj, _ in NB:
            a, b = i + di, j + dj
            if 0 <= a < fs.nx and 0 <= b < fs.ny:
                nvv = min(v, float(C[a, b]))
                if nvv > best.get((a, b), -1e18) and nvv > 0.0:
                    best[(a, b)] = nvv; heapq.heappush(h, (-nvv, (a, b)))
    return 0.0


def course_ref(path):
    c = cf.load(path)
    fs = FreeSpace(c)
    free = fs.clearance >= 1.2
    src = [fs.cell_of(*c.start[:2])]
    L = 0.0
    bottleneck = float(fs.clearance[src[0]])
    wsrc = list(src)
    for w, r in zip(c.waypoints, c.arrival_radii):
        dst = disc(fs, w, float(r))
        l, reached = shortest(fs, free, src, dst)
        if l is None:
            l, reached = math.dist(c.start[:2] if not L else w, w), fs.cell_of(*w)
        L += l
        src = [reached]

        bottleneck = min(bottleneck, widest(fs, wsrc, dst))
        wsrc = dst
    return {"L_star": round(L, 2), "T_star": round(L / 2.0 + 1.25, 2), "C_star": round(min(10.0, max(0.0, bottleneck - 1.0)), 3),
            "n_wp": int(c.n_waypoints), "lanes": len(c.lanes)}


if __name__ == "__main__":
    out = {}
    for p in sys.argv[2:]:
        key = relative(resolve(p, HERE), resolve(sys.argv[1], HERE).parent)
        out[key] = course_ref(resolve(p, HERE))
        print(key, out[key], flush=True)
    json.dump(out, open(resolve(sys.argv[1], HERE), "w"), indent=1)
