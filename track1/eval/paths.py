import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAV = ROOT.parent / "usv-navigator"


def resolve(value, base):
    return (Path(base) / os.path.expandvars(str(value))).resolve()


def output(suite):
    root = resolve(os.environ["USVNAV_EVAL_OUT"], ROOT)
    assert not root.is_relative_to(ROOT.parent), "Use an output directory outside track1"
    p = root / suite
    p.mkdir(parents=True, exist_ok=True)
    return p


def relative(path, base):
    return os.path.relpath(path, base)


def source_hashes(sub):
    import hashlib
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(sub).iterdir())
            if p.suffix in (".py", ".json")}


def episode_args(args, here):
    sub, cond, course, seed, out = args[:5]
    sub, course, out = (resolve(v, here) for v in (sub, course, out))
    assert not out.is_relative_to(ROOT.parent), "Use an output directory outside track1"
    out.parent.mkdir(parents=True, exist_ok=True)
    return str(sub), cond, str(course), int(seed), str(out)
