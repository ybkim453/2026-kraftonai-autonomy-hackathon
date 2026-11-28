"""Protocol fixtures only; their scores are not calibration or policy performance."""
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from c2_validator import checks,run_environment,bounds_from_frames,score_runs,label_init,label_job
import data as D
import states as S


class TracePolicy:
    def __init__(self):
        self.n_act=0
        self.n_obs=0

    def encode_context(self,frames,actions):
        assert frames.shape==(1,32,128,128,3)
        assert actions.shape==(1,31)
        assert frames[0,-1,0,0,0]==31
        return np.array([[31]],np.float32)

    def act(self,ctx):
        assert ctx[0,0]==31+self.n_act
        self.n_act+=1
        return np.array([2],np.float32)

    def observe(self,ctx,frame,a):
        assert a[0]==1
        assert frame[0,0,0,0]==(32+self.n_obs)%256
        self.n_obs+=1
        return ctx+1


class TraceEnvironment:
    def reset(self,spec):
        self.n=0
        self.forces=[]

    def render(self):
        return np.full((1,128,128,3),self.n%256,np.uint8)

    def angles(self):
        # Scheduled step 120 must be skipped; step 140 must resume eligibility.
        t=self.n-32
        return np.full((1,2),.5 if 115<=t<125 else 0.)

    def diagnostic_action(self,k):
        assert k==self.n
        return np.array([.2],np.float32)

    def step(self,a,forces):
        if self.n<31:
            assert abs(a[0]-.2)<1e-6 and not forces
        else:
            assert a[0]==1
        self.forces.append(forces)
        self.n+=1


def main():
    p,e=TracePolicy(),TraceEnvironment()
    spec=dict(seed=3,noise_gray=0,pushes=[
        dict(step=100,duration=3,target='cart',fraction=1.,impulse=.12),
        dict(step=120,duration=1,target='link1',fraction=.7,impulse=.01),
        dict(step=140,duration=1,target='link2',fraction=.5,impulse=.004)])
    r=run_environment(p,e,spec)
    assert e.n==543 and p.n_act==512 and p.n_obs==512
    assert r['applied'][:,0].tolist()==[True,False,True]
    impulse=sum(float(f['force_N'][0])*.04 for row in e.forces for f in row)
    assert abs(impulse-.124)<1e-10
    assert r['scores'][0]==100*502/512
    report=checks()
    report.update(call_order='PASS',clipping_and_observed_previous_action='PASS',
                  diagnosis_not_scored='PASS',conditional_push_no_delay='PASS',impulse_units='PASS')
    d=D.Data();episode=d.ep_index(744)
    frames=d.ep_frames(episode,0,544)
    raw=S.label_episode(frames,np.asarray(d.backgrounds[episode]),int(d.states_ep['rail_row'][episode]))['states'][32:]
    known=(raw[:,3]==0)&np.isfinite(raw[:,:3]).all(1)
    up=(abs(S.wrap(raw[:,1:3]))<.45).all(1)
    cached=bounds_from_frames(frames,d,episode)
    assert cached['lower']==score_runs((known&up)[None])[0]
    assert cached['upper']==score_runs((~known|up)[None])[0]
    assert cached['unknown_fraction']==np.mean(~known)
    report['cached_labeler_equivalence']='PASS: 544 real frames, episode744'
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn'),initializer=label_init) as pool:
        parallel=list(pool.map(label_job,[(frames,episode)]*2))
    assert all(item==cached for item in parallel)
    report['parallel_labeler_equivalence']='PASS: independent processes match serial exactly'
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
