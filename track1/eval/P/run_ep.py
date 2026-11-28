import pathlib, sys, runpy
P = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent))
from paths import episode_args
sub, cond, course, seed, out = episode_args(sys.argv[1:], P)
sys.argv = [str(P.parent / "R" / "run_ep.py"), sub, cond, course, str(seed), out]
runpy.run_path(sys.argv[0], run_name="__main__")
