import numpy as np
import pytest

import train as TR


def fake_idm(win):
    # win (n, 5, C, g, g); return the centre frame's stored value (frame index encoded in channel 0)
    return win[:, 2, 0, 0, 0].astype(np.float32)


@pytest.mark.parametrize("T", [5, 6, 7, 12])
def test_pseudo_boundary_indices(T):
    g = np.zeros((T, 48, 16, 16), np.float16)
    g[:, 0, 0, 0] = np.arange(T)                   # idm returns the centre index t
    a = TR.pseudo_episode(fake_idm, g)
    assert a.shape == (T - 1,) and np.isfinite(a).all()
    for t in range(2, T - 2):
        assert a[t] == t                           # direct IDM output at valid centres 2..T-3
    assert a[0] == a[1] == 2                       # indices 0, 1 copy index 2
    assert a[T - 2] == T - 3                       # index T-2 copies T-3
