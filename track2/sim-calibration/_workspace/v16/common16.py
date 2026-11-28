import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'_workspace/v7'))
import fit as F
import gate7 as G
from usvsim.submission import load
from _workspace.v16.latent16 import SIGMA, VAR

SHA = 'abc02a7a130fd26722ad726213cc82c9b2df6026a8f949e532b9c8c065761d56'
SIM = ROOT/'submission_v10_s3/sim.py'
F.use_sim(str(SIM))
G.SIM = load(str(SIM), name='s3_v16')
P = json.loads((ROOT/'submission_v10_s3/params.json').read_text())['params']
NAMES = list(F.LSET.names)

def dump(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=1, allow_nan=False))

def prereg():
    assert hashlib.sha256((OUT/'GATE_V16_PREREG.md').read_bytes()).hexdigest() == SHA
    assert os.getpriority(os.PRIO_PROCESS, 0) == 19
    assert all(os.environ[k]=='1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE'))

def integrity():
    old = json.loads((OUT/'protected_before.json').read_text())
    changed = [p for p,h in old.items() if not (ROOT/p).is_file() or hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    dump('integrity.json', dict(files=len(old), changed=changed, pass_=not changed))
    assert not changed, changed

def report(status, items, extra=''):
    text = '# v16 후보1 실행 보고\n\nPREREG SHA256: `'+SHA+'` (변경 없음).\n\n최종 상태: '+status+'\n\n'
    text += '| 항목 | 판정 |\n|---|---|\n'
    text += ''.join('| '+k+' | '+str(v)+' |\n' for k,v in items.items())
    text += '\n'+extra+'\n\n계산: nice19, 합성 pool4; 실제 pool은 21:30 KST 이전4, 이후 최대12. BLAS 각1thread, tmux t21v16. submit.sh 실행 없음.\n'
    (OUT/'REPORT.md').write_text(text)
