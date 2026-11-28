"""Loop 2 diagnosis; no candidate selection or changes to the frozen gates."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import sobel

import calib31 as C
import data as D
import scoring as SC
import states as S
from wam import contract as CT
from wam import runner as RN

OUT = Path('work/loop2_31')
MODELS = {'v5': 'submission_v5', 'A': 'cand_L1', 'B': str(OUT / 'stage_B')}
TARGETS = {}


def row(d, e, t=31):
    return dict(e=int(e), id=int(d.ids[e]), t=int(t), labelled=bool(d.labelled[e]),
                kind=str(d.states_ep['kind'][e]))


def run_start(mask, run=3):
    for i in range(len(mask) - run + 1):
        if mask[i:i + run].all():
            return i + 1
    return 33


def geometry(frames, bg, rail):
    lab = S.label_episode(frames, bg, rail)
    th = lab['states'][:, 1:3].astype(float)
    valid = np.isfinite(th).all(1)
    outside = valid & (np.abs(S.wrap(th)) >= C.UP).any(1)
    return th, valid, run_start(outside)


def target(d, w):
    key = (w['e'], w['t'])
    if key not in TARGETS:
        e, t = key
        gt, bg = d.ep_frames(e, t+1, t+33), np.asarray(d.backgrounds[e])
        TARGETS[key] = dict(gt=gt, bg=bg, masks=np.stack([SC.object_mask(f,bg) for f in gt]))
    return TARGETS[key]


def measured_score(pred, truth):
    pm = np.stack([SC.object_mask(f, truth['bg']) for f in pred])
    errors = [SC.frame_error(p, g) for p, g in zip(pm, truth['masks'])]
    s, t = SC.episode_score(errors)
    return dict(s_pred=s, T=t, errors=errors), pm


def score(d, wins, preds, bgs):
    return np.array([measured_score(p, target(d,w))[0]['s_pred'] for w,p in zip(wins,preds)])


def metrics(d, w, pred):
    e, t = w['e'], w['t']
    truth = target(d,w)
    bg, gt, gm = truth['bg'], truth['gt'], truth['masks']
    rail = int(d.states_ep['rail_row'][e])
    th, valid, fall = geometry(pred, bg, rail)
    if 'geometry' not in truth:
        truth['geometry'] = geometry(gt, bg, rail)
        gc = gt.astype(float) - gt.mean(-1, keepdims=True)
        ge = np.sqrt(sobel(gc, axis=1)**2 + sobel(gc, axis=2)**2).sum(-1)
        truth['edge_energy'] = float((ge * gm).sum() / max(1, gm.sum()))
    gth, gv, gf = truth['geometry']
    same = valid & gv
    s, pm = measured_score(pred,truth)
    chroma = pred.astype(float) - pred.mean(-1, keepdims=True)
    edge = np.sqrt(sobel(chroma, axis=1)**2 + sobel(chroma, axis=2)**2).sum(-1)
    energy = float((edge * pm).sum() / max(1, pm.sum()))
    genergy = truth['edge_energy']
    return dict(**s, fall_step=fall, gt_fall_step=gf, invalid=int((~valid).sum()),
                gt_invalid=int((~gv).sum()), false_fall=bool(gf == 33 and fall < 33),
                angle_mae=float(np.abs(S.wrap(th[same] - gth[same])).mean()) if same.any() else None,
                mask_ratio=float(pm.sum() / max(1, gm.sum())), edge_ratio=energy / max(1e-9, genergy),
                angles=th.tolist(), valid=valid.tolist())


def rollout(d, sub, wins, ctx_pseudo=False, future_pseudo=False, mode='original', anchor=False):
    out = []
    for lo in range(0, len(wins), 32):
        part = wins[lo:lo + 32]
        frames, ca, fa = [], [], []
        for w in part:
            e, t = w['e'], w['t']
            frames.append(d.ep_frames(e, t - 31, t + 1))
            ca.append(d.ep_actions(e, pseudo=ctx_pseudo)[t - 31:t])
            f = d.ep_actions(e, pseudo=future_pseudo)[t:t + 32].copy()
            if mode == 'zero':
                f *= 0
            elif mode in ('half', 'onehalf'):
                f *= .5 if mode == 'half' else 1.5
            elif mode in ('noise05', 'noise10'):
                f += np.random.default_rng(10000 + e * 1000 + t).normal(0, .05 if mode == 'noise05' else .1, 32)
            fa.append(f if mode == 'original' else np.clip(f, -1, 1))
        frames = np.stack(frames)
        ca, fa = np.asarray(ca, np.float32), np.asarray(fa, np.float32)
        if anchor:
            contexts = []
            for w in part:
                e, t = w['e'], w['t']
                acts = d.ep_actions(e, pseudo=ctx_pseudo).astype(np.float32)
                ctx = sub.encode_context(d.ep_frames(e, 0, 32)[None], acts[None, :31])
                if t > 31:
                    g = sub.visual_encode(d.ep_frames(e, 32, t + 1))
                    for h in range(32, t + 1):
                        ctx = sub.run('observe', ctx=ctx, grid=g[h - 32][None], action_prev=acts[h - 1:h])['ctx_next']
                contexts.append(ctx)
            pred, _ = sub.predict(np.concatenate(contexts), fa, CT.seed_bundle(0, 32, 1)[0])
        else:
            pred = RN.rollout_prediction(sub, frames, ca, fa, seed_base=0, n_seeds=1)[0]
        out.append(pred)
    return np.concatenate(out)


def diagnose():
    d = D.Data()
    lab, unl = d.heldout()
    opening = []
    for e in unl:
        w = row(d, e)
        f = C.features(d, e)
        reg = C.regime(f, big='sustained', pump_max=np.pi / 2)
        st = d.ep_states(e)
        th = np.stack([st['th1'], st['th2']], 1)
        up = (np.abs(S.wrap(th)) < C.UP).all(1)
        future_valid = st['valid'][32:64]
        motion = reg or ('upright_hold' if w['kind'] == 'upright' and future_valid.all() and up[32:64].all() else 'other')
        onsets = np.flatnonzero(~up[32:])
        w.update(regime=reg, motion=motion, features=f, gt_valid_frac=float(future_valid.mean()),
                 first_exit_after31=int(onsets[0]+1) if len(onsets) else None,
                 future_a_rms=f['a_rms'])
        opening.append(w)
    h7 = [w for w in C.load_windows('work/diag/calib31_windows_h7.json') if w['heldout'] and w['regime'] in C.REGIMES]
    fall = [w for w in h7 if w['regime'] == 'upright_fall']
    labelled = [row(d, e) for e in lab]
    later = [row(d, e, t) for t in (47, 63, 95) for e in unl]
    pseudo = np.stack([d.ep_actions(e, True)[:63] for e in unl])
    result = dict(opening=opening, held20=labelled, h7=h7, later=later, models={},
                  protocol=dict(batch=32, original_actions='raw, unclipped', perturbations='future only, clipped [-1,1]',
                                pseudo_context_outside=int((np.abs(pseudo[:,:31])>1).sum()),
                                pseudo_future_outside=int((np.abs(pseudo[:,31:])>1).sum()),
                                pseudo_min=float(pseudo.min()), pseudo_max=float(pseudo.max())))
    for name, path in MODELS.items():
        sub = RN.Submission(path, provider='cuda')
        p = rollout(d, sub, opening, True, True)
        np.save(OUT / f'diag_unl40_{name}.npy', p)
        data = dict(opening=[metrics(d, w, pp) for w, pp in zip(opening, p)])
        D.log('diagnosis', name, 'opening measured')
        data['perturb'] = {}
        for mode in ('zero', 'half', 'onehalf', 'noise05', 'noise10'):
            pp = rollout(d, sub, opening, True, True, mode=mode)
            data['perturb'][mode] = dict(scores=score(d, opening, pp, [d.backgrounds[w['e']] for w in opening]).tolist(),
                prediction_mae=np.abs(pp.astype(float)-p.astype(float)).mean((1,2,3,4)).tolist())
            D.log('diagnosis', name, mode, 'measured')
        data['held20_actions'] = {}
        for cp, fp in ((False, False), (True, False), (False, True), (True, True)):
            pp = rollout(d, sub, labelled, cp, fp)
            data['held20_actions'][f'ctx{int(cp)}_future{int(fp)}'] = [metrics(d, w, f) for w, f in zip(labelled, pp)]
            D.log('diagnosis', name, 'held20 action sources', cp, fp, 'measured')
        data['h7_auto'] = score(d, h7, rollout(d, sub, h7), [d.backgrounds[w['e']] for w in h7]).tolist()
        data['h7_pseudo'] = score(d, h7, rollout(d, sub, h7, True, True), [d.backgrounds[w['e']] for w in h7]).tolist()
        data['fall_anchor'] = score(d, fall, rollout(d, sub, fall, anchor=True), [d.backgrounds[w['e']] for w in fall]).tolist()
        D.log('diagnosis', name, 'H7 action/anchor controls measured')
        pp = rollout(d, sub, later, True, True)
        data['later'] = [metrics(d, w, f) for w, f in zip(later, pp)]
        result['models'][name] = data
        (OUT / 'diagnosis.json').write_text(json.dumps(result, indent=1))
        D.log('diagnosis', name, 'unl40', np.mean([x['s_pred'] for x in data['opening']]))
    errors = {}
    for name, es in [('held20', lab), ('labelled_train', d.episodes('train', labelled_only=True))]:
        errors[name] = {}
        for kind in ('all', 'upright', 'hanging', 'mid'):
            use = [e for e in es if kind == 'all' or d.states_ep['kind'][e] == kind]
            errors[name][kind] = {}
            for key, sl in [('context', slice(0,31)), ('future', slice(31,63))]:
                tr = np.concatenate([d.ep_actions(e)[sl] for e in use])
                ps = np.concatenate([d.ep_actions(e, True)[sl] for e in use])
                errors[name][kind][key] = dict(n=len(use), rmse=float(np.sqrt(np.mean((ps-tr)**2))),
                    mae=float(np.abs(ps-tr).mean()), true_rms=float(np.sqrt(np.mean(tr**2))),
                    pseudo_rms=float(np.sqrt(np.mean(ps**2))), bias=float(np.mean(ps-tr)))
    result['pseudo_action_errors'] = errors
    (OUT / 'diagnosis.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.parse_args()
    diagnose()
