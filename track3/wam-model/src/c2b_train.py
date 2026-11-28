"""Fixed two-config action-history training on labelled, real recorded trajectories."""
import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

import data as D
import model as M
from wam import runner as RN

OUT = Path(D.WORK) / 'c2b'
SEED = 1402
ROUNDS, UPDATES, BATCH = 12, 500, 64


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False))


def setup():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUT.mkdir(exist_ok=True)


def prepare():
    setup()
    d = D.Data()
    es = d.episodes('train', labelled_only=True)
    held = np.concatenate(d.heldout())
    assert not np.intersect1d(es, held).size
    assert len(es) == 180 and d.labelled[es].all()
    an = json.load(open(Path(D.WORK) / 'analysis.json'))
    lengths = d.lengths[es]
    offsets = np.r_[0, np.cumsum(lengths)]
    expert = np.array([an['tail_up_by_id'][str(int(d.ids[e]))] >= an['r_thresh'] for e in es])
    actions = np.zeros(int(offsets[-1]), np.float32)
    grids = np.lib.format.open_memmap(OUT / 'train_grids.npy', mode='w+', dtype=np.float16,
                                     shape=(int(offsets[-1]), M.C, M.G, M.G))
    emb = np.empty((len(es), D.D_E), np.float32)
    sub = RN.Submission(str(Path(D.ROOT) / 'submission_v5'), provider='cuda', threads=2)
    lay = M.CtxLayout()
    for i, e in enumerate(es):
        lo, hi = offsets[i:i+2]
        grids[lo:hi] = d.ep_latents(e)
        actual = d.actions_true[d.act_offsets[e]:d.act_offsets[e+1]]
        assert actual.shape == (lengths[i]-1,) and np.isfinite(actual).all()
        actions[lo:hi-1] = actual
        ctx = sub.encode_context(d.ep_frames(e, 0, 32)[None], actual[None, :31])
        emb[i] = ctx[0, lay.o_e:]
        if i % 20 == 0:
            D.log('prepare', i, '/', len(es))
    grids.flush()
    np.savez(OUT / 'train_data.npz', es=es, ids=d.ids[es], offsets=offsets, lengths=lengths,
             actions=actions, embeddings=emb, expert=expert)
    sources = [Path(D.WORK)/'split.json', Path(D.WORK)/'analysis.json',
               Path(D.WORK)/'ckpt_policy_expert_S.pt']
    protected = list((Path(D.ROOT)/'submission_v5').rglob('*.onnx'))
    protected += list((Path(D.ROOT)/'submission_v1').rglob('*.onnx'))
    protected += [Path(D.ROOT)/'submission_v5/manifest.json']
    report = dict(created_utc=stamp(), seed=SEED, train_ids=d.ids[es].tolist(),
                  heldout_ids=d.ids[held].tolist(), expert_ids=d.ids[es[expert]].tolist(),
                  no_heldout_overlap=True, finite_recorded_targets=int(np.sum(lengths-1)),
                  grids='existing selected-stem fp16 encodings of real recorded RGB',
                  embeddings='v5 actual ONNX encode_context on real RGB frames0..31 and recorded actions0..30',
                  source_sha256={str(p):sha(p) for p in sources},
                  protected_sha256={str(p):sha(p) for p in protected},
                  protocol_sha256=sha(Path(D.ROOT)/'work/c2b/protocol.md'))
    save_json(OUT/'data.json', report)
    D.log('prepared', len(es), 'episodes', int(offsets[-1]), 'frames', int(expert.sum()), 'expert')


class TrainData:
    def __init__(self):
        a = np.load(OUT/'train_data.npz')
        self.es, self.ids = a['es'], a['ids']
        self.offsets, self.lengths = a['offsets'], a['lengths']
        self.actions, self.emb, self.expert = a['actions'], a['embeddings'], a['expert']
        self.g = np.array(np.load(OUT/'train_grids.npy', mmap_mode='r'))
        self.et = torch.from_numpy(self.emb).cuda()

    @torch.no_grad()
    def replay(self, pol):
        """Snapshot self-history bank. No expert actions are fed back after t=31."""
        pol.eval()
        bank = self.actions.copy()
        mae, count = 0., 0
        for start in range(0, len(self.es), 16):
            rows = np.arange(start, min(start+16, len(self.es)))
            max_t = int(self.lengths[rows].max())
            g = torch.zeros((len(rows), max_t, M.C, M.G, M.G), dtype=torch.float16, device='cuda')
            for j, row in enumerate(rows):
                lo, hi = self.offsets[row:row+2]
                g[j, :hi-lo] = torch.from_numpy(self.g[lo:hi]).cuda()
            hist = torch.from_numpy(np.stack([self.actions[self.offsets[r]+24:self.offsets[r]+31] for r in rows])).cuda()
            preds = torch.zeros((len(rows), max_t), device='cuda')
            for t in range(31, max_t-1):
                p = pol(g[:, t-7:t+1].float(), hist, self.et[rows])
                assert torch.isfinite(p).all()
                preds[:, t] = p
                hist = torch.cat([hist[:, 1:], p[:, None]], 1)
            preds = preds.cpu().numpy()
            for j, row in enumerate(rows):
                lo, hi = self.offsets[row:row+2]
                bank[lo+31:hi-1] = preds[j, 31:hi-lo-1]
                mae += float(np.abs(bank[lo+31:hi-1]-self.actions[lo+31:hi-1]).sum())
                count += int(hi-lo-32)
            del g, preds
        pol.train()
        return bank, mae/count

    def sample(self, bank, rng):
        rows = np.r_[rng.choice(np.flatnonzero(self.expert), BATCH//2),
                     rng.integers(len(self.es), size=BATCH//2)]
        ts = np.array([rng.integers(31, self.lengths[r]-2) for r in rows])
        idx = self.offsets[rows]+ts
        win = torch.from_numpy(self.g[idx[:, None]+np.arange(-7, 2)]).cuda().float()
        hist = torch.from_numpy(bank[idx[:, None]+np.arange(-7, 0)]).cuda()
        y = torch.from_numpy(self.actions[idx[:, None]+np.arange(-1, 2)]).cuda()
        return win, hist, self.et[rows], y


def train(config):
    setup()
    assert config in ('A', 'B')
    out = OUT/config
    out.mkdir(exist_ok=True)
    assert not (out/'final.pt').exists(), 'Never overwrite a completed configuration'
    meta = json.load(open(OUT/'data.json'))
    ckpt = Path(D.WORK)/'ckpt_policy_expert_S.pt'
    assert sha(ckpt) == meta['source_sha256'][str(ckpt)]
    init = torch.load(ckpt, map_location='cpu', weights_only=False)
    assert init['args']['episodes'] == 'expert'
    pol = M.Policy().cuda()
    pol.load_state_dict(init['policy'])
    d = TrainData()
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-4, weight_decay=1e-4)
    rng = np.random.default_rng(SEED)
    report = dict(config=config, start_utc=stamp(), initialization_sha256=sha(ckpt),
                  parameters=sum(p.numel() for p in pol.parameters()), seed=SEED,
                  train_ids=d.ids.tolist(), rounds=[], history='own snapshot every500 steps, current first prediction for second step')
    steps = 0
    for rd in range(ROUNDS):
        t0 = time.time()
        bank, replay_mae = d.replay(pol)
        D.log(config, 'round', rd+1, 'replay train MAE', replay_mae, 'seconds', time.time()-t0)
        acc = np.zeros(3)
        for k in range(UPDATES):
            assert time.time() < datetime.datetime(2026, 10, 29, 10, 30, tzinfo=datetime.timezone.utc).timestamp(), 'Training deadline; incomplete config is ineligible'
            steps += 1
            lr = 1e-5+.5*(1e-4-1e-5)*(1+math.cos(math.pi*(steps-1)/(ROUNDS*UPDATES-1)))
            for pg in opt.param_groups:
                pg['lr'] = lr
            win, hist, emb, y = d.sample(bank, rng)
            if config == 'B':
                drop = torch.rand((BATCH, 1), device='cuda') < .15
                hist = torch.where(drop, 0., (hist+.03*torch.randn_like(hist)).clamp(-1, 1))
            p0 = pol(win[:, :8], hist, emb)
            h1 = torch.cat([hist[:, 1:], p0[:, None]], 1)
            p1 = pol(win[:, 1:], h1, emb)
            pred = torch.stack([p0, p1], 1)
            if config == 'B':
                w = 1+2*(torch.diff(y, dim=1).abs()/.25).clamp(max=1)
                action_loss = (w*(pred-y[:, 1:]).square()).sum()/w.sum()
                increment_loss = ((p1-p0)-(y[:, 2]-y[:, 1])).square().mean()
                loss = action_loss+.5*increment_loss
            else:
                action_loss = (pred-y[:, 1:]).square().mean()
                increment_loss = ((p1-p0)-(y[:, 2]-y[:, 1])).square().mean()
                loss = action_loss
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.)
            assert torch.isfinite(gn)
            opt.step()
            acc += [loss.item(), action_loss.item(), increment_loss.item()]
            if steps % 100 == 0:
                D.log(config, 'step', steps, 'loss/action/increment', (acc/(k+1)).tolist(), 'lr', lr,
                      'round_seconds', round(time.time()-t0, 1))
        report['rounds'].append(dict(round=rd+1, steps=steps, train_replay_mae=replay_mae,
                                     average_losses=(acc/UPDATES).tolist(), seconds=time.time()-t0))
        save_json(out/'training.json', report)
    report['end_utc'] = stamp()
    report['step'] = steps
    report['peak_gpu_allocated_bytes'] = torch.cuda.max_memory_allocated()
    state = {k:v.detach().cpu() for k,v in pol.state_dict().items()}
    torch.save(dict(policy=state, config=config, step=steps, report=report), out/'final.pt')
    report['checkpoint_sha256'] = sha(out/'final.pt')
    save_json(out/'training.json', report)
    D.log(config, 'complete', steps, report['end_utc'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prepare', 'A', 'B'])
    args = ap.parse_args()
    prepare() if args.cmd == 'prepare' else train(args.cmd)
