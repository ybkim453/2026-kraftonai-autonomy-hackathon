import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import json, hashlib
from usvnav import coursefile as cf
P = output("R")
frozen = json.loads((HERE / "R_frozen.json").read_text())
assert hashlib.sha256((HERE / "R_frozen.json").read_bytes()).hexdigest() == (HERE / "R_frozen.sha256").read_text().split()[0]
rows = []
for p in sorted((P / "courses").glob("*.json")):
    name = relative(p, P)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == frozen["files"][name], name
    if p.name.endswith(".info.json"):
        continue
    problems = cf.validate(cf.load(p), strict_sizes=True)
    rows.append(dict(course=p.stem, problems=problems))
    assert not problems, p.stem
assert rows, "Generate courses first"
(P / "R_validation.json").write_text(json.dumps(rows, indent=1))
print("validated", len(rows))
