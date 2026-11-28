import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import output, resolve, relative, NAV, source_hashes, episode_args
HERE = pathlib.Path(__file__).resolve().parent
import sys, json, math, pathlib, hashlib, re
import numpy as np
from usvnav import coursefile as cf
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'E'))
from gen_E import River, rect, buoy, bezier, ramp_speeds, R
from ref import course_ref
ROOT = output("R")
FAMILIES = ['crossing', 'headon', 'overtaking', 'berth', 'gaptraffic', 'buoys', 'passage', 'benddock']
MASTER = 2026102902

def lane(points, speed, length, width, slow_a=0, slow_b=0):
    return dict(**{'class':'moving_vessel'}, closed=False, route=[[R(x),R(y)] for x,y in points],
                speeds_mps=ramp_speeds(points,speed,slow_a,slow_b), headway_s=50.0, offset_s=0.0,
                vessels=[{'length_m':length,'width_m':width}])

def make(fam, i, attempt):
    rng = np.random.default_rng([MASTER,FAMILIES.index(fam),i,attempt])
    rv = River(rng,dict(amp=(0,0),W0=(100,100),Wa=(0,0),constr=0))
    rv.yb[:] = 25; rv.yt[:] = 125
    bodies=[]; lanes=[]; target=None
    speed=[1.5,2.,2.5,2.5,2.][i%5]
    phase=[-6.,-2.,0.,2.,6.][i%5]
    sx=60.; sy=75.+rng.uniform(-3,3)
    pts=[(sx,sy),(155.,75.),(240.,75.),(330.,75.)]
    size=(float([6,10,16,20,12][i%5]),float([2,3,4,5,3][i%5]))
    if fam in ('crossing','gaptraffic','berth'): size=(size[0],min(size[1],4.0))
    gap=[4.,4.5,5.,6.,8.][i%5]
    if fam in ('crossing','gaptraffic'):
        x=155.+rng.uniform(-4,4)
        a=rv.add_berth('b',x); b=rv.add_berth('t',x)
        q=[(x,a['back']),(x,25),(x,38),(x,112),(x,125),(x,b['back'])]
        if i%2:q=q[::-1]
        lanes=[lane(q,speed,*size,2,2)]; target=(x,75.)
        pts[1]=(x+rng.uniform(-2,2),75.+rng.uniform(-3,3))
        if fam=='gaptraffic':

            for sign in (-1,1): bodies.append(rect('moored_vessel',x-22,75+sign*(gap/2+4),20,8,0))
    elif fam in ('headon','overtaking'):
        y=75.+rng.uniform(-2,2)
        sy=y+12.; pts=[(sx,sy),(155.,y+rng.uniform(-1,1)),(240.,y+rng.uniform(-2,2)),(330.,y+13.)]
        q=[(0.,y),(400.,y)]
        if fam=='headon':q=q[::-1]
        else:speed=[.5,1.,1.5,2.5,2.5][i%5]
        lanes=[lane(q,speed,*size)];target=(175.,y)

        for x,sign in [(130,-1),(205,1),(270,-1)]:
            bodies.append(rect('moored_vessel',x,y+sign*(size[1]/2+6),24,6,0))
    elif fam=='berth':
        xb=245.+rng.uniform(-8,8); a=rv.add_berth('b',xb)
        curve=bezier(np.array([155.,80.]),np.array([xb,80.]),np.array([xb,55.]),np.array([xb,34.]))
        q=[(0.,80.)]+curve+[(xb,25.),(xb,a['back'])]
        lanes=[lane(q,speed,*size,0,2)]
        if i>=5:
            lanes=[lane(q[::-1],speed,*size,2,0)]
        pts=[(60.,94.),(160.,80.+rng.uniform(-2,2)),(xb+3.,33.+rng.uniform(0,4)),(330.,80.)]
        target=(xb,40.)
        bodies.append(rect('dock',xb+22,27,20,8,0))
    elif fam=='buoys':
        pts=[(60.,75.),(140.,75.+rng.uniform(-15,15)),(230.,75.+rng.uniform(-15,15)),(325.,75.),(230.,105.),(140.,110.),(65.,95.)] if i>=5 else pts

        for a,b in zip(pts,pts[1:]):
            a=np.array(a);b=np.array(b);u=(b-a)/np.linalg.norm(b-a);n=np.array([-u[1],u[0]])
            for d in np.arange(16,np.linalg.norm(b-a)-10,6.):
                z=a+d*u+rng.uniform(-2.5,2.5)*n
                if all(math.dist(z,(o['x'],o['y']))>=4.7 for o in bodies): bodies.append(buoy(*z))
        for x in [110,185,275]:
            for y in [48,102]:bodies.append(rect('pier',x,y,10,6,rng.uniform(-.5,.5)))
    elif fam=='passage':

        tilt=[0.,.2,.4,.6,.8][i%5]
        for xc,yc,h in [(125,75,tilt),(220,75,-tilt)]:
            n=np.array([-math.sin(h),math.cos(h)])
            for sign in (-1,1):
                z=np.array([xc,yc])+sign*n*(gap/2+4)
                bodies.append(rect('moored_vessel',*z,30,8,h))
            if i>=5:bodies.append(rect('pier',xc+24,yc,8,8,0))
        pts=[(60.,75.),(170.,75.),(270.,75.),(330.,105.)]
        if i%2:pts += [(250.,110.),(155.,110.),(65.,95.)]
    elif fam=='benddock':

        xs=np.arange(0,400.1,5); mid=75+30*np.sin(2*np.pi*(xs-40)/240)
        rv.xs=xs;rv.yb=mid-14.;rv.yt=mid+14.
        pts=[rv.at(x,.5) for x in [45.,125.,205.,285.,350.]]
        gx,gy=pts[-1];bodies.append(rect('dock',gx,gy+10,14,8,0))
        for x in [90,170,250,310]:bodies.append(buoy(x,rv.mid(x)+rng.uniform(-2,2)))
    sy=pts[0][1]; sx=pts[0][0]
    h=math.atan2(pts[1][1]-sy,pts[1][0]-sx)+rng.uniform(-.15,.15)
    d=dict(format='usvnav-course/2',world={'boundary':rv.boundary()},start=dict(x=R(sx),y=R(sy),heading_rad=R(h)),
           waypoints=[dict(x=R(x),y=R(y),arrival_radius_m=5. if j<len(pts)-2 else 3.) for j,(x,y) in enumerate(pts[1:])],
           bodies=bodies,traffic=[],lanes=lanes)
    if lanes:
        c=cf.from_dict(d); ln=c.lanes[0]
        arcs=np.arange(0,ln.length+.01,.25)
        arc=min(arcs,key=lambda s:math.dist(ln.pose_at_arc(s)[:2],target))

        best=(1e9,0.); cum=0.
        for a,b in zip(pts,pts[1:]):
            a=np.array(a);b=np.array(b);u=b-a;f=float(np.clip(np.dot(np.array(target)-a,u)/np.dot(u,u),0,1));z=a+f*u
            err=math.dist(z,target)
            if err<best[0]:best=(err,cum+f*float(np.linalg.norm(u)))
            cum+=float(np.linalg.norm(u))
        t_ego=best[1]/2+1.25
        lanes[0]['offset_s']=R(t_ego+phase-ln.time_at_arc(arc))
        if fam=='overtaking': lanes[0]['headway_s']=max(50.,-lanes[0]['offset_s']+5.)
    removed=0; repairs=[]

    for it in range(40):
        c=cf.from_dict(d); probs=cf.validate(c,strict_sizes=True)
        if not probs:return d,dict(speed=speed,phase=phase,gap=gap,removed=removed,repairs=repairs)
        drops=set(); changed=False
        for p in probs:
            rule=p['rule'];msg=p['message'];bi=[int(k) for k in re.findall(r'bodies\[(\d+)\]',msg)]
            if rule in ('keep-clear','L1','L9','L4') and bi:drops.update(bi)
            elif rule in ('L3','L4') and lanes:
                lanes[0]['headway_s']=R(lanes[0]['headway_s']*1.3);changed=True
            elif rule=='L8' and lanes:

                lanes[0]['offset_s']=R(lanes[0]['offset_s']+10);changed=True
            else:return None,dict(problems=probs)
            repairs.append(rule)
        if drops:d['bodies']=[b for j,b in enumerate(d['bodies']) if j not in drops];removed+=len(drops);changed=True
        if not changed:break
    return None,dict(problems=probs)

if __name__=='__main__':
    (ROOT/'courses').mkdir(parents=True, exist_ok=True)
    indices=list(range(80)) if len(sys.argv)==1 else list(map(int,sys.argv[1:]))
    for k in indices:
        fam=FAMILIES[k//10];i=k%10;name=f'r{k:02d}-{fam}'
        p=ROOT/'courses'/f'{name}.json'; rejects=[]
        for attempt in range(100):
            d,meta=make(fam,i,attempt)
            if d is None:rejects.append(meta);continue
            p.write_text(json.dumps(d,indent=1)+'\n')
            rf=course_ref(str(p))
            if rf['C_star']<.95:
                rejects.append({'reference_bottleneck':rf});p.unlink();continue
            break
        else:raise RuntimeError((name,rejects[-1]))
        assert not cf.validate(cf.load(p),strict_sizes=True)
        info=dict(name=name,family=fam,index=i,attempt=attempt,episode_seed=MASTER+k*1009,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                  reference=rf,metadata=meta,rejections=rejects,bodies=len(d['bodies']),buoys=sum(b['class']=='buoy' for b in d['bodies']),lanes=len(d['lanes']))
        (ROOT/'courses'/f'{name}.info.json').write_text(json.dumps(info,indent=1)+'\n')
        print(name,attempt,len(d['bodies']),len(d['lanes']),rf,flush=True)
