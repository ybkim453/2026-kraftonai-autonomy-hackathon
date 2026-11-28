import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import pathlib,hashlib,json
p=output("R")
courses=sorted((p/'courses').glob('*.info.json'));assert len(courses)==80,len(courses)
m=[json.loads(x.read_text()) for x in courses];assert all(x['lanes']==1 for x in m if x['index']>=0 and x['family'] in ('crossing','headon','overtaking','berth','gaptraffic'))
files=sorted((p/'courses').glob('*.json'))
(p/'R_frozen.json').write_text(json.dumps(dict(master_seed=2026102902,files={str(x.relative_to(p)):hashlib.sha256(x.read_bytes()).hexdigest() for x in files},manifest=m),indent=1))
(p/'R_courses.json').write_text(json.dumps([dict(name=x['name'],path='courses/'+x['name']+'.json',seed=x['episode_seed'],reference=x['reference'],family=x['family']) for x in m],indent=1))
print('FROZEN',len(m),hashlib.sha256((p/'R_frozen.json').read_bytes()).hexdigest())
(p/'R_frozen.sha256').write_text(hashlib.sha256((p/'R_frozen.json').read_bytes()).hexdigest()+'  R_frozen.json\n')
