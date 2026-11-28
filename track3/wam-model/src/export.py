"""Export graphs -> submission dir, validate, compare torch vs ORT on real inputs.

    python src/export.py --stem work/stem_selected.pt --ckpt work/ckpt_dynamics_all_L.pt \
        --ckpt-policy work/ckpt_policy_all_L.pt --out submission/ [--work work] [--providers cpu cuda]
    python src/export.py --stem-only --stem work/stem_retrained.pt --out work/stem_export_retrained
    v2: ... --out submission_v2/ --copy-from submission_v1   (act.onnx re-exported, the other 6 copied byte-for-byte)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil

import numpy as np
import torch

import data as D
import graphs as GR
import model as M
from wam import contract as CT
from wam import export as EX
from wam import runner as RN
from wam import runtime as RT
from wam import validator as V

log = D.log
TOL = 1e-4


def no_tf32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def real_inputs(work: str, layout: M.CtxLayout, graphs: dict, stem, B: int = 2) -> dict:
    """Per-graph feeds (B rows) from held-out labelled episodes, through the torch stem and graphs."""
    d = D.Data(work)
    held = d.heldout()[0][:B]
    fr = np.stack([d.ep_frames(e, 0, CT.DIAG_FRAMES + 1) for e in held])             # (B, 33, R, R, 3)
    acts = np.stack([d.ep_actions(e)[:CT.DIAG_ACTIONS + 1] for e in held])
    x = torch.from_numpy(fr).permute(0, 1, 4, 2, 3).float() / 255.0
    with torch.no_grad():
        grids = stem.encoder(x.reshape(-1, 3, CT.RES, CT.RES)).reshape(B, -1, CT.C_GRID, CT.GRID, CT.GRID)
        ctx = graphs["encode"](grids[:, :CT.DIAG_FRAMES], torch.from_numpy(acts[:, :CT.DIAG_ACTIONS]))
        a_next = torch.from_numpy(acts[:, CT.DIAG_ACTIONS:]).float()
        z = graphs["predict_step"](None, None, None, a_next, ctx)
    f = lambda t: t.detach().float().contiguous()
    return {"visual_encode": dict(frame=f(x[:, 31])),
            "visual_decode": dict(z_final=f(z)),
            "encode": dict(grids=f(grids[:, :32]), actions=torch.from_numpy(acts[:, :31]).float()),
            "predict_step": dict(z=f(z), level=torch.zeros(B), step=torch.ones(B), actions=a_next, ctx=f(ctx)),
            "update": dict(ctx=f(ctx), z_final=f(z), actions=a_next),
            "observe": dict(ctx=f(ctx), grid=f(grids[:, 32]), action_prev=a_next[:, 0]),
            "act": dict(ctx=f(ctx))}


def torch_outputs(graphs: dict, stem, feeds: dict) -> dict:
    out = {}
    with torch.no_grad():
        out["visual_encode"] = stem.encoder(feeds["visual_encode"]["frame"])
        out["visual_decode"] = EX.DecodeG(stem.decoder)(feeds["visual_decode"]["z_final"])
        for name, mod in graphs.items():
            out[name] = mod(*feeds[name].values())
    return {k: v.numpy() for k, v in out.items()}


def compare(out_dir: str, ref: dict, feeds: dict, provider: str) -> dict:
    sub = RN.Submission(out_dir, provider=provider)
    res = {}
    for name in sub.manifest.graphs:
        got = list(sub.run(name, **{k: v.numpy() for k, v in feeds[name].items()}).values())[0]
        diff = float(np.abs(got - ref[name]).max())
        row = dict(max_abs_diff=diff)
        if name == "visual_decode":
            row["uint8_max_diff"] = int(np.abs(CT.quantize(got).astype(int) - CT.quantize(ref[name]).astype(int)).max())
        res[name] = row
    return res


def report(rep):
    print("OK" if rep.ok else "REJECTED")
    for e in rep.errors:
        print("  error:", e)
    for w in rep.warnings:
        print("  warning:", w)
    n = rep.numbers
    if "parameters" in n:
        print(f"  parameters: {n['parameters']['total_shared_once']:,} (shared tensors once) {n['parameters']['per_graph']}")
    for k, v in n.get("flops_per_call_b1", {}).items():
        print(f"  {k}: {v / 1e6:.1f} MFLOPs per call at B=1")
    if "timing_ms" in n:
        print("  timing p95 ms:", {k: round(v["p95_ms"], 2) for k, v in n["timing_ms"].items()})
    if "decode_probe_range" in n:
        print("  decode probe range:", n["decode_probe_range"])


def stem_only(a):
    """Export the two stem graphs, check_stem, torch<->ORT, decode-range probe (design 2.0)."""
    import onnx
    no_tf32()
    stem = M.load_stem(a.stem)
    EX.export_submission(a.out, stem)
    rep = V.Report()
    for name in CT.STEM_GRAPHS:
        V.check_stem(onnx.load(os.path.join(a.out, "graphs", f"{name}.onnx")), name, rep)
    print("check_stem", "OK" if rep.ok else "FAIL", rep.errors)
    ok = rep.ok
    d = D.Data(a.work)
    e = d.heldout()[0][0]
    fr = torch.from_numpy(d.ep_frames(e, 30, 32)).permute(0, 3, 1, 2).float() / 255.0
    with torch.no_grad():
        g = stem.encoder(fr)
        y = stem.decoder(g)
    for prov in a.providers:
        sub = RN.open_stem(a.out, provider=prov)
        g2 = sub.run("visual_encode", frame=fr.numpy())["grid"]
        y2 = sub.run("visual_decode", z_final=g2[:, None])["frames"][:, 0]
        probe = sub.run("visual_decode", z_final=CT.initial_latent(0, 1, 1))["frames"]
        d_enc, d_dec = float(np.abs(g2 - g.numpy()).max()), float(np.abs(y2 - y.numpy()).max())
        in_range = -0.05 <= float(probe.min()) and float(probe.max()) <= 1.05
        ok &= d_enc <= TOL and d_dec <= TOL and in_range
        print(f"  {prov}: encode max diff {d_enc:.2e}, decode max diff {d_dec:.2e}, "
              f"uint8 diff {np.abs(CT.quantize(y2).astype(int) - CT.quantize(y.numpy()).astype(int)).max()}, "
              f"probe range [{probe.min():.3f}, {probe.max():.3f}]")
    print("stem check", "PASS" if ok else "FAIL", f"(check_stem, torch vs ORT <= {TOL}, decode probe in [-0.05, 1.05])")
    return 0 if ok else 1


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def copy_graphs(out_dir, src_dir, keep=("act",)):
    """Design v2 §4 1-2: overwrite every graph not in `keep` (default act.onnx) with the file from `src_dir`; report
    sha256 equality and the manifest's shared fields."""
    bad = set(keep) - set(CT.GRAPHS)
    if bad:
        raise ValueError(f"--keep: unknown graph names {sorted(bad)} (graphs: {CT.GRAPHS})")
    ok = True
    for name in CT.GRAPHS:
        if name in keep:
            print(f"  kept freshly exported {name}.onnx sha256 {sha256(os.path.join(out_dir, 'graphs', f'{name}.onnx'))[:16]}...")
            continue
        src, dst = os.path.join(src_dir, "graphs", f"{name}.onnx"), os.path.join(out_dir, "graphs", f"{name}.onnx")
        shutil.copyfile(src, dst)
        same = sha256(src) == sha256(dst)
        ok &= same
        print(f"  copied {name}.onnx sha256 {sha256(dst)[:16]}... {'same' if same else 'DIFFERENT'}")
    m0 = json.load(open(os.path.join(src_dir, "manifest.json")))
    m1 = json.load(open(os.path.join(out_dir, "manifest.json")))
    keys = ("context_length", "chunk_size", "prediction_steps", "ctx", "latent_dtype")
    same = all(m0[k] == m1[k] for k in keys)
    ok &= same
    print(f"  manifest {keys} {'identical' if same else 'DIFFER'} to {src_dir}; notes: {m1['notes']!r}; external_weights {m1['external_weights']}")
    return ok


def act_static_checks(path):
    """Design v2 §4 6: opset_import = default domain 17 only, no Random*/Atan2 ops, inputs ['ctx'], no external data."""
    import onnx
    from onnx import external_data_helper as EDH
    m = onnx.load(path)
    ops = sorted({n.op_type for n in m.graph.node})
    opsets = [(o.domain, o.version) for o in m.opset_import]
    inputs = [i.name for i in m.graph.input]
    ext = [t.name for t in m.graph.initializer if EDH.uses_external_data(t)]
    bad_ops = [o for o in ops if o.startswith("Random") or o == "Atan2"]
    ok = all(d in ("", "ai.onnx") and v == 17 for d, v in opsets) and len(opsets) == 1 and not bad_ops and inputs == ["ctx"] and not ext
    print(f"  act static: opset_import {opsets}, inputs {inputs}, initializers {len(m.graph.initializer)} (external {len(ext)}), "
          f"ops {ops} -> {'PASS' if ok else 'FAIL'}")
    return ok


def act_ctx_set(work, b, stem):
    """Design v2 §4 6b: ctx rows from the heldout labelled episodes at t=31, t=200, a saturated-action step and an
    angle-boundary step (|th| closest to 0.45, from work/states.npy)."""
    import train as TR
    d = D.Data(work)
    held = d.heldout()[0]
    enc = b["graphs"]["encode"]
    lay = b["layout"]
    e_all = np.zeros((d.n_episodes, D.D_E), np.float32)
    rows, tags = [], []
    for e in held[:6]:
        acts = d.ep_actions(e)
        T = d.lengths[e]
        with torch.no_grad():
            g = torch.from_numpy(d.ep_latents(e, 0, CT.DIAG_FRAMES)).float()[None]
            ctx31 = enc(g, torch.from_numpy(acts[None, :CT.DIAG_ACTIONS]))
        e_all[e] = lay.unpack(ctx31)[3].numpy()[0]
        rows.append(ctx31), tags.append((int(d.ids[e]), "t31"))
        ts = {}
        if T > 201:
            ts["t200"] = 200
        sat = np.flatnonzero(np.abs(acts[CT.DIAG_FRAMES - 1:]) > 0.9)
        if len(sat):
            ts["sat"] = int(sat[0] + CT.DIAG_FRAMES - 1)
        st = np.asarray(d.states[d.offsets[e] + CT.DIAG_FRAMES - 1:d.offsets[e] + T - 1])
        dist = np.nanmin(np.abs(np.abs(st[:, 1:3]) - 0.45), axis=1)
        if np.isfinite(dist).any():
            ts["boundary"] = int(np.nanargmin(dist) + CT.DIAG_FRAMES - 1)
        for tag, t in ts.items():
            rows.append(TR.ctx_batch(d, e_all, np.array([e]), np.array([t]), torch.device("cpu"), lay))
            tags.append((int(d.ids[e]), tag))
    return torch.cat(rows), tags


def act_compare(out_dir, b, work, providers):
    """6b (B=1 rows and B=2 pairs) and 6c (mu/sigma buffers are live in the graph)."""
    ctx, tags = act_ctx_set(work, b, b["stem"])
    act = b["graphs"]["act"]
    with torch.no_grad():
        ref = act(ctx).numpy()
    ok = True
    for prov in providers:
        sub = RN.Submission(out_dir, provider=prov)
        one = np.concatenate([sub.run("act", ctx=ctx[i:i + 1].numpy())["action"] for i in range(len(ctx))])
        two = np.concatenate([sub.run("act", ctx=ctx[i:i + 2].numpy())["action"] for i in range(0, len(ctx) - 1, 2)])
        d1, d2 = float(np.abs(one - ref).max()), float(np.abs(two - ref[:len(two)]).max())
        ok &= d1 <= TOL and d2 <= TOL
        print(f"  act 6b ({prov}): {len(ctx)} ctx rows {sorted(set(t for _, t in tags))}: B=1 max diff {d1:.2e}, B=2 max diff {d2:.2e} "
              f"-> {'PASS' if d1 <= TOL and d2 <= TOL else 'FAIL'}; actions range [{ref.min():+.3f}, {ref.max():+.3f}]")
    head = act.pol.head
    nontrivial = bool((head.sigma != 1).any() or (head.mu != 0).any())
    import copy
    alt = copy.deepcopy(act)
    alt.pol.head.mu.zero_(), alt.pol.head.sigma.fill_(1.0)
    with torch.no_grad():
        diff = float(np.abs(alt(ctx).numpy() - ref).max())
    ok &= nontrivial and diff > 0
    print(f"  act 6c: mu/sigma buffers non-trivial {nontrivial} (mu {head.mu.numpy().round(3).tolist()}, sigma {head.sigma.numpy().round(3).tolist()}); "
          f"output with mu=0/sigma=1 differs by {diff:.3e} -> {'PASS' if nontrivial and diff > 0 else 'FAIL'}")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--copy-from", default=None, help="copy the 6 non-act graphs from this submission dir (design v2)")
    ap.add_argument("--keep", nargs="*", default=["act"], help="with --copy-from: graphs kept from this export (A2': predict_step)")
    ap.add_argument("--stem", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--ckpt-policy", default=None)
    ap.add_argument("--variant", default="L")
    ap.add_argument("--notes", default=GR.NOTES)
    ap.add_argument("--work", default=D.WORK)
    ap.add_argument("--providers", nargs="*", default=["cpu"])
    ap.add_argument("--stem-only", action="store_true")
    a = ap.parse_args(argv)
    if a.stem_only:
        return stem_only(a)
    no_tf32()
    b = GR.build(a.ckpt, a.ckpt_policy, a.stem, a.variant)
    m = EX.export_graph_set(a.out, b["stem"], b["graphs"], GR.manifest(b["layout"], notes=a.notes))
    print(f"exported {len(m.graphs)} graphs to {a.out} (ctx {m.ctx_bytes():,} bytes per row, variant {b['variant']})")
    ok = True
    if a.copy_from:
        print(f"copying graphs except {a.keep} from {a.copy_from}:")
        ok &= copy_graphs(a.out, a.copy_from, a.keep)
    for prov in a.providers:
        print(f"validator ({prov}):")
        rep = V.validate(a.out, provider=RT.resolve(prov)[0])
        report(rep)
        ok &= rep.ok
    feeds = real_inputs(a.work, b["layout"], b["graphs"], b["stem"])
    ref = torch_outputs(b["graphs"], b["stem"], feeds)
    for prov in a.providers:
        res = compare(a.out, ref, feeds, prov)
        worst = max(r["max_abs_diff"] for r in res.values())
        print(f"torch vs ORT ({prov}): {res}  -> {'PASS' if worst <= TOL else 'FAIL'} (tol {TOL})")
        ok &= worst <= TOL
    if isinstance(b["graphs"]["act"].pol, M.StatePolicy):
        print("act checks (design v2 §4 6, 6b, 6c):")
        ok &= act_static_checks(os.path.join(a.out, "graphs", "act.onnx"))
        ok &= act_compare(a.out, b, a.work, a.providers)
    print("export", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
