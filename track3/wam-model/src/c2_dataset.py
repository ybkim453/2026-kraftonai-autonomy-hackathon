"""Verify cached public labels/video alignment against the read-only kit files."""
import json
from pathlib import Path
import numpy as np
import data as D
from wam import package as PK


def main():
    d=D.Data();root=Path(D.KIT)/'dataset';rows=[]
    for e in np.flatnonzero(d.labelled):
        sid=int(d.ids[e]);side=np.load(root/f'ep_{sid:06d}.npz')
        same=np.array_equal(side['actions'],d.ep_actions(e))
        assert same and int(side['length'])==d.lengths[e]
        rows.append(dict(id=sid,actions_equal=same))
    films=[]
    for kind in ('upright','mid','hanging'):
        e=next(e for e in d.heldout()[0] if d.states_ep['kind'][e]==kind)
        sid=int(d.ids[e]);frames=PK.decode_video(str(root/f'ep_{sid:06d}.mp4'))
        same=np.array_equal(frames,d.ep_frames(e))
        assert same
        films.append(dict(id=sid,kind=kind,n_frames=len(frames),all_rgb_bytes_equal=same))
    result=dict(labelled_episodes=len(rows),all_actions_equal=all(r['actions_equal'] for r in rows),
                films=films,action_convention=json.load(open(root/'manifest.json'))['action_convention'])
    (Path(D.WORK)/'c2'/'dataset_check.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
