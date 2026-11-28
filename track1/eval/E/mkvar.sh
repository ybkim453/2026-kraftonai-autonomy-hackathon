set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "${PYTHON:-python}" - "$here" "$1" "$2" <<'PYCODE'
import sys, pathlib, hashlib, shutil
here = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(here.parent))
from paths import NAV, output, resolve
base = NAV / "v5"
config = resolve(sys.argv[3], here)
digest = hashlib.sha256(b"".join((base / n).read_bytes() for n in ("agent.py", "mpc.py", "planner.py")) + config.read_bytes()).hexdigest()[:8]
tag = sys.argv[2] + "-" + digest
dest = output("E") / "var" / tag
if dest.exists():
    actual = hashlib.sha256(b"".join((dest / n).read_bytes() for n in ("agent.py", "mpc.py", "planner.py", "config.json"))).hexdigest()[:8]
    assert actual == digest
else:
    dest.mkdir(parents=True)
    for p in base.glob("*.py"):
        shutil.copyfile(p, dest / p.name)
    shutil.copyfile(base / "submission.json", dest / "submission.json")
    shutil.copyfile(config, dest / "config.json")
print(tag)
PYCODE
