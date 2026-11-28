import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import sys, json, pathlib
import numpy as np
import gen_E, ref
from usvnav import coursefile as cf
out = resolve(sys.argv[1], HERE)
out.mkdir(parents=True, exist_ok=True)
mix = ["easy"] * 3 + ["medium"] * 4 + ["hard"] * 3
for i in map(int, sys.argv[2:]):
    tier, kind = mix[i % 10], gen_E.ROUTES[(i * 7 + i // 10) % 6]
    rng = np.random.default_rng([20261028, i, 1])
    while True:
        seed = int(rng.integers(0, 2 ** 31))
        d = gen_E.generate(seed, tier, kind)
        if d is None: continue
        name = f"e{i:02d}r-{tier[0]}-{kind}"
        p = out / f"{name}.json"
        p.write_text(json.dumps(d, indent=1) + "\n")
        r = ref.course_ref(str(p))
        if r["C_star"] >= 0.75 and not cf.validate(cf.load(p), strict_sizes=True):
            info = dict(name=name, tier=tier, route=kind, gen_seed=seed, ep_seed=int(rng.integers(0, 2 ** 31)), replaces=f"e{i:02d}")
            (out / f"{name}.info.json").write_text(json.dumps(info) + "\n")
            json.dump({p.name: r}, open(str(p) + ".ref", "w"))
            print(name, r, flush=True); break
        p.unlink()
