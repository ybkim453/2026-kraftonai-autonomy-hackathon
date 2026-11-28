import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import argparse, json, os, subprocess
parser = argparse.ArgumentParser()
parser.add_argument("versions", nargs="+")
parser.add_argument("--conditions", nargs="+", default=["1-1", "1-2", "1-3", "1-4"])
parser.add_argument("--courses", nargs="+")
args = parser.parse_args()
P = output("E")
(P / "raw").mkdir(exist_ok=True)
(P / "log").mkdir(exist_ok=True)
cs = json.loads((HERE / "manifest.json").read_text())
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1")
for c in cs:
    if args.courses and c["name"] not in args.courses:
        continue
    course = resolve(c["path"], P)
    for version in args.versions:
        sub = P / "var" / version if (P / "var" / version).is_dir() else NAV / version
        for cond in args.conditions:
            name = "" + f"{version}__{cond}__{c['name']}"
            out = P / "raw" / (name + ".json")
            with (P / "log" / (name + ".log")).open("w") as log:
                subprocess.run([sys.executable, str(HERE / "run_ep.py"), str(sub), cond,
                                str(course), str(c["seed"]), str(out)],
                               env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(name, flush=True)
