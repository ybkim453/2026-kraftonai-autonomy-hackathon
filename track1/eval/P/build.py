import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import pathlib,json,hashlib,copy,datetime,argparse
from usvnav import coursefile as cf
P=output("P")
(P/'courses').mkdir(exist_ok=True)
parser=argparse.ArgumentParser()
parser.add_argument('--bases',nargs='+')
parser.add_argument('--variants',nargs='+',type=int,default=[0,1,2,3])
args=parser.parse_args()
archives={'E':HERE.parent/'E'/'manifest.json','R':HERE.parent/'R'/'R_courses.json'}
def sha(b): return hashlib.sha256(b).hexdigest()
def dump(p,d): p.write_text(json.dumps(d,indent=1))
def key(n): return sha(('P3-select:'+n).encode())
def rand(s): return int(sha(s.encode())[:16],16)/2**64
courses=[]
for suite in ['E','R']:
 for c in json.loads(archives[suite].read_text()): courses.append(dict(c,suite=suite,path=c['path'] if c['path'].startswith('${USVNAV_KIT}') else relative(resolve(c['path'],output(suite)),P)))
es=sorted([c for c in courses if c['suite']=='E'],key=lambda c:key(c['name']))[:8]
rs=[]
for fam in sorted({c['family'] for c in courses if c['suite']=='R'}):rs.append(min((c for c in courses if c['suite']=='R' and c['family']==fam),key=lambda c:key(c['name'])))
selected=es+rs; names={c['name'] for c in selected}
raster={c['name'] for g in [es,rs] for c in sorted(g,key=lambda c:key(c['name']))[:4]}
versions=['v2','v3','v3b','v4','v4b','v5','v5c','v6']
vhash={v:source_hashes(NAV/v) for v in versions}
manifest=[]; rejects=[]
def generate(item):
 ci,c=item
 manifest=[];rejects=[]
 d=json.loads(resolve(c['path'],P).read_text()); basehash=sha(resolve(c['path'],P).read_bytes())
 problems=cf.validate(cf.from_dict(d),strict_sizes=True)
 assert not problems,(c['name'],problems)
 manifest.append(dict(c,base=c['name'],k=-1,sha256=basehash,selected=c['name'] in names,raster=c['name'] in raster))
 for k in args.variants:
  attempts=[]
  for contraction in range(14):
   z=copy.deepcopy(d); scale=2.**(-contraction) if contraction<13 else 0.
   factors=[]
   for li,lane in enumerate(z.get('lanes',[])):
    s=lane['speeds_mps']; target=[.85,1.15,.85,1.15][k]
    factor=max(min(.5,min(s))/min(s),min(2.5/max(s),target))
    f=1+(factor-1)*scale
    phase=[-1,-1,1,1][k]*(2+10*rand(f'P3-20261029:{c["name"]}:{k}:{li}'))*scale
    lane['speeds_mps']=[v*f for v in s];lane['offset_s']=lane.get('offset_s',0)+phase
    factors.append(dict(lane=li,factor=f,phase=phase))
   problems=cf.validate(cf.from_dict(z),strict_sizes=True)
   if not problems:break
   attempts.append(dict(contraction=contraction,problems=problems))
  assert not problems,(c['name'],k,problems)
  path=P/'courses'/f'{c["name"]}__p{k}.json';dump(path,z)
  seed=int(sha(f'P3-20261029:{c["name"]}:{k}:episode'.encode())[:8],16)&0x7fffffff
  manifest.append(dict(c,name=path.stem,path=relative(path,P),base=c['name'],k=k,seed=seed,sha256=sha(path.read_bytes()),base_sha256=basehash,selected=c['name'] in names,raster=c['name'] in raster,contraction=contraction,factors=factors,strict_problems=[]))
  if attempts:rejects.append(dict(base=c['name'],k=k,attempts=attempts))
 print(ci,c['name'],flush=True)
 return manifest,rejects
chosen=[c for c in courses if not args.bases or c['name'] in args.bases]
for item in enumerate(chosen):
 m,r=generate(item)
 manifest.extend(m);rejects.extend(r)
dump(P/'validation_rejections.json',rejects);dump(P/'manifest.json',manifest);dump(P/'versions.json',dict(versions=versions,hashes=vhash))
primary=[];secondary=[]
for c in sorted(manifest,key=lambda c:(c['k'],key(c['base']))):
 if not c['selected']:continue
 for cond,vs in [('1-1',['v3','v3b','v4','v4b','v5','v5c','v6']),('1-3',['v4','v5'])]+([('1-2',['v5','v6'])] if c['raster'] else []):
  for v in vs:primary.append(dict(version=v,cond=cond,course=c['name'],path=c['path'],seed=c['seed'],out=f'raw/P__{v}__{cond}__{c["name"]}.json'))
 for cond,vs in [('1-3',['v2','v3'])]+([('1-2',['v4']),('1-4',['v4','v5'])] if c['raster'] else []):
  for v in vs:secondary.append(dict(version=v,cond=cond,course=c['name'],path=c['path'],seed=c['seed'],out=f'raw/P__{v}__{cond}__{c["name"]}.json'))
dump(P/'primary_jobs.json',primary);dump(P/'secondary_jobs.json',secondary)
files=['manifest.json','versions.json','primary_jobs.json','secondary_jobs.json','validation_rejections.json']
frozen=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),selected=[c['name'] for c in selected],raster=sorted(raster),files={n:sha((P/n).read_bytes()) for n in files},course_hashes={c['path']:c['sha256'] for c in manifest},strict_validated=len(manifest),variants=sum(c['k']>=0 for c in manifest))
source_files={'build':HERE/'build.py','run':HERE/'run.py','report':HERE/'report.py','episode':HERE/'run_ep.py','R_episode':HERE.parent/'R/run_ep.py','R_analyze':HERE.parent/'R/analyze.py'}
frozen['code_hashes']={name:sha(path.read_bytes()) for name,path in source_files.items()}
frozen['partial_build']=bool(args.bases or args.variants!=[0,1,2,3])
dump(P/'FROZEN.json',frozen)
(P/'FROZEN.sha256').write_text(sha((P/'FROZEN.json').read_bytes())+'  FROZEN.json\n')
print('FROZEN',len(primary),len(secondary),frozen['selected'],flush=True)
