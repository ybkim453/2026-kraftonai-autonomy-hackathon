import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import importlib, json, os, hashlib
import gen_E
from usvnav import coursefile as cf
P = output("E")
manifest = json.loads((HERE / "manifest.json").read_text())
selected = set(sys.argv[1:])
for c in manifest:
    if selected and c["name"] not in selected:
        continue
    if c["name"].startswith("practice"):
        p = resolve(c["path"], P)
    else:
        group = pathlib.Path(c["path"]).parts[0]
        settings = {"GEN_BUOYS": "24,40"} if group in ("E2", "E3", "E4") else {}
        if group in ("E3", "E4"):
            settings.update(GEN_LANES="2,3", GEN_VLANE="1.6,2.5")
        if group == "E4":
            settings["GEN_LANE_AT_WP"] = "1"
        for key in ("GEN_BUOYS", "GEN_LANES", "GEN_VLANE", "GEN_LANE_AT_WP"):
            os.environ.pop(key, None)
        os.environ.update(settings)
        importlib.reload(gen_E)
        info = c["generation"]
        data = gen_E.generate(info["gen_seed"], info["tier"], info["route"])
        assert data is not None, c["name"]
        p = resolve(c["path"], P)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=1) + "\n")
        p.with_suffix(".info.json").write_text(json.dumps(info) + "\n")
    assert hashlib.sha256(p.read_bytes()).hexdigest() == c["sha256"], c["name"]
    assert not cf.validate(cf.load(p), strict_sizes=True), c["name"]
    print(c["name"], c["seed"], flush=True)
