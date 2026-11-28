import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import pathlib,json,sys,math
P=output('P');sys.path.insert(0,str(HERE.parent/'R'))
from analyze import label
from usvnav import coursefile as cf
from usvnav.geometry import Rect,body_distance
cal=json.loads((P/'calibration.json').read_text());rows=[]
def record(d,event_tick):
 d=dict(d,course=str(resolve(d['course'],P/'raw')));tr=d['trace'];near=min(tr,key=lambda z:abs(z[0]-event_tick));tail=[r for r in tr if event_tick-50<=r[0]<=event_tick]
 result={k:d.get(k) for k in ['outcome','ticks','fuel','clearance','min_clear','pose','esc_used','extra_replans','sha']}
 result.update(label=label(d),trace_near_event=near,trace_last_5s_at_event=tail,history_near_event=[h for h in d.get('history',[]) if event_tick-50<=h['t']<=event_tick])
 if d['outcome']=='dynamic_collision':
  c=cf.load(d['course']);hull=Rect(*d['pose'][:2],3,2,d['pose'][2]);traffic=[(li,rect,vel) for li,l in enumerate(c.lanes) for rect,vel in l.moving_at(d['ticks']*.1)]
  if traffic:
   li,rect,vel=min(traffic,key=lambda z:body_distance(hull,z[1]));result['contact_vessel']=dict(lane=li,x=rect.x,y=rect.y,heading=rect.heading,length=rect.length,width=rect.width,velocity=list(vel),hull_distance=body_distance(hull,rect))
 return result
for r in cal['results'][:7]:
 for change in r['changes']:
  name=change['course'];a=json.loads((P/'raw'/f'P__{r["a"]}__{r["cond"]}__{name}.json').read_text());b=json.loads((P/'raw'/f'P__{r["b"]}__{r["cond"]}__{name}.json').read_text());t=b['ticks'] if b['outcome']!='goal' else a['ticks']
  rows.append(dict(item=r['id'],condition=r['cond'],course=name,event_tick=t,before=record(a,t),after=record(b,t)))
(P/'failure_diagnostics.json').write_text(json.dumps(rows,indent=1));print('paired diagnostic rows',len(rows))
