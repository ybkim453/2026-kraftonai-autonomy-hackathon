import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import argparse, json, hashlib, os, subprocess
parser = argparse.ArgumentParser()
parser.add_argument("--stage", choices=["primary", "secondary", "all"], default="primary")
parser.add_argument("--version")
parser.add_argument("--condition")
parser.add_argument("--course")
args = parser.parse_args()
P = output("P")
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
frozen = json.loads((P / "FROZEN.json").read_text())
assert sha(P / "FROZEN.json") == (P / "FROZEN.sha256").read_text().split()[0]
for name, digest in frozen["files"].items():
    assert sha(P / name) == digest, name
source_files={"build":HERE/"build.py","run":HERE/"run.py","report":HERE/"report.py","episode":HERE/"run_ep.py","R_episode":HERE.parent/"R/run_ep.py","R_analyze":HERE.parent/"R/analyze.py"}
for name, digest in frozen["code_hashes"].items():
    assert sha(source_files[name]) == digest, name
for name, digest in frozen["course_hashes"].items():
    assert sha(resolve(name, P)) == digest, name
versions = json.loads((P / "versions.json").read_text())
for version in versions["versions"]:
    assert source_hashes(NAV / version) == versions["hashes"][version], version
(P / "raw").mkdir(exist_ok=True)
(P / "log").mkdir(exist_ok=True)
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1")
stages = ["primary", "secondary"] if args.stage == "all" else [args.stage]
for stage in stages:
    for job in json.loads((P / (stage + "_jobs.json")).read_text()):
        if args.version and job["version"] != args.version:
            continue
        if args.condition and job["cond"] != args.condition:
            continue
        if args.course and job["course"] != args.course:
            continue
        out = resolve(job["out"], P)
        if out.exists():
            data = json.loads(out.read_text())
            assert data["seed"] == job["seed"]
            assert data["course_sha256"] == frozen["course_hashes"][job["path"]]
            assert data["files"] == versions["hashes"][job["version"]]
            continue
        with (P / "log" / (out.stem + ".log")).open("w") as log:
            subprocess.run([sys.executable, str(HERE / "run_ep.py"),
                            str(NAV / job["version"]), job["cond"],
                            str(resolve(job["path"], P)), str(job["seed"]), str(out)],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(out.name, flush=True)
