import hashlib
import json
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent.parent
PREREG_SHA='b7970bcdc91688469dc558f7b532f5bede6e970fbbe68c5664bd24395b7519e2'

def check():
    assert hashlib.sha256((OUT/'GATE_V13_PREREG.md').read_bytes()).hexdigest()==PREREG_SHA, 'prereg changed'
    reg=json.load(open(OUT/'REGISTRATION.json'))
    for name,digest in reg['sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, 'registered input changed: '+name
    return reg
