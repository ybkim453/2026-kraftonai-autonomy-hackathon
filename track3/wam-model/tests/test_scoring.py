import numpy as np

import scoring as SC
from wam import contract as CT

R = 32


def blank():
    return np.zeros((R, R), bool)


def single(r, c):
    m = blank()
    m[r, c] = True
    return m


def test_mask_colour_component_rule():
    bg = np.full((1, 3, 3), 100, np.uint8)
    fr = bg.copy()
    fr[0, 0] = (130, 130, 130)                     # equal offset: colour component 0 -> not object
    fr[0, 1] = (140, 100, 100)                     # (26.7, -13.3, -13.3), norm 32.7 -> object
    fr[0, 2] = (130, 100, 100)                     # norm 24.5 -> not object
    m = SC.object_mask(fr, bg)
    assert m.tolist() == [[False, True, False]]


def test_mask_torch_matches_numpy():
    import torch
    rng = np.random.default_rng(0)
    bg = rng.integers(0, 256, (2, 8, 8, 3)).astype(np.uint8)
    fr = np.clip(bg.astype(int) + rng.integers(-60, 60, bg.shape), 0, 255).astype(np.uint8)
    ref = np.stack([SC.object_mask(f, b) for f, b in zip(fr, bg)])
    t = SC.object_mask_torch(torch.from_numpy(fr).permute(0, 3, 1, 2).float() / 255.0,
                             torch.from_numpy(bg).permute(0, 3, 1, 2).float() / 255.0)
    assert np.array_equal(t.numpy().astype(bool), ref)


def test_diamond_dilation():
    gt = single(10, 10)
    assert SC.frame_error(single(10, 12), gt) == 0.0          # Manhattan 2 -> included
    assert SC.frame_error(single(11, 11), gt) == 0.0          # Manhattan 2 -> included
    assert SC.frame_error(single(12, 11), gt) == 1.0          # Manhattan 3 -> excluded
    assert SC.frame_error(single(10, 13), gt) == 1.0          # 3 px -> excluded
    assert SC.frame_error(single(0, 0), single(0, 1)) == 0.0  # edge pixel: dilation beyond the frame is fine


def test_precision_recall_direction():
    gt = blank()
    gt[5, 10:13] = True                            # M: 3-pixel line
    pred = single(5, 11)                           # F: one of them
    P, R = 1.0, 1.0 / 3.0
    assert abs(SC.frame_error(pred, gt) - (1 - 2 * P * R / (P + R))) < 1e-12
    pred = blank()
    pred[0:9, 10:13] = True                        # F thicker than M (rows 0..8): R = 1, P < 1
    P = (gt & SC.dilate(pred)).sum() / pred.sum()
    assert (pred & SC.dilate(gt)).sum() >= gt.sum()              # R capped at 1
    assert P < 1 and abs(SC.frame_error(pred, gt) - (1 - 2 * P / (P + 1))) < 1e-12


def test_empty_masks():
    assert SC.frame_error(blank(), single(3, 3)) == 1.0       # F empty: P = 1, R = 0
    assert SC.frame_error(single(3, 3), blank()) == 1.0       # M empty: R = 1 (assumption), P = 0
    assert SC.frame_error(blank(), blank()) == 0.0


def test_exact_quarter_error_not_a_failure():
    gt = blank()
    gt[0, 0:3] = True
    gt[25, 25] = True                              # 4 M pixels, 3 near F
    pred = blank()
    pred[0, 0:3] = True
    pred[20, 20] = True                            # 4 F pixels, 3 near M -> P = R = 0.75
    e = SC.frame_error(pred, gt)
    assert abs(e - 0.25) < 1e-12
    s, T = SC.episode_score([e] * 32)
    assert T == 32 and abs(s - 75.0) < 1e-9


def test_failure_index_rules():
    assert SC.failure_index(np.ones(32)) == 0                 # first three frames fail -> T = 0
    e = np.zeros(32)
    e[5:7] = 0.5
    assert SC.failure_index(e) == 32                           # two consecutive only
    e[5:8] = 0.5
    assert SC.failure_index(e) == 5                            # three consecutive -> start index
    e = np.zeros(32)
    e[31] = 1.0
    assert SC.failure_index(e) == 32                           # last frame only
    s, T = SC.episode_score(np.r_[np.zeros(5), np.ones(27)])
    assert T == 5 and abs(s - 100 * 5 / 32) < 1e-9


def test_quantize_roundtrip():
    x = np.random.default_rng(0).random((4, 4, 3)).astype(np.float32)
    q = CT.quantize(x)
    assert q.dtype == np.uint8
    assert np.array_equal(CT.quantize(q.astype(np.float32) / 255.0), q)


def test_upright_proxy_runs():
    assert SC.upright_proxy([1] * 5 + [0] * 5, 0.5).sum() == 5
    assert SC.upright_proxy([1] * 4 + [0] * 6, 0.5).sum() == 0
    assert SC.upright_proxy([0] + [1] * 7 + [0] * 2, 0.5).sum() == 7
    assert SC.upright_proxy([1] * 5 + [0] + [1] * 5, 0.5).sum() == 10
