import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
import fit as F

SIGMA = np.array([.02, .02, .00872665])
VAR = 'free_krev_s3'


def problem(rows, x0, F=F):
    free = F.VARIANTS[VAR]
    cmd, st = F.CMD[list(rows)], F.ST[list(rows)]
    W = np.array([(i, j) for i in range(len(rows)) for j in range(0, st.shape[1]-21, 10)])
    meas = np.stack([st[W[:, 0], W[:, 1]+1+k, 3:6] for k in range(20)], 1)
    n, nw = len(free), len(W)
    m = nw*60
    rr = np.repeat(np.arange(m), n+3)
    cc = np.concatenate([np.tile(np.arange(n), (m, 1)),
                         n+3*np.repeat(np.arange(nw), 60)[:, None]+np.arange(3)], 1).ravel()
    rr = np.concatenate([rr, m+np.arange(nw*3)])
    cc = np.concatenate([cc, n+np.arange(nw*3)])
    sp = csr_matrix((np.ones(len(rr), dtype=np.int8), (rr, cc)), shape=(m+nw*3, n+nw*3))

    def residual(x):
        p = F.expand(x[:n], free)
        delta = x[n:].reshape(nw, 3)
        latent = st.copy()
        latent[W[:, 0], W[:, 1], 3:6] += delta*SIGMA
        pred = F.windows(p, W, F.actuators(p, cmd), latent, 40)
        return np.concatenate([((pred-meas)/SIGMA).ravel(), delta.ravel()])

    assert x0 is not None
    return residual, np.concatenate([x0, np.zeros(nw*3)]), sp


def fit_latent(rows, x0, max_nfev, ftol, xtol, gtol, info, F=F):
    fun, start, sp = problem(list(rows), x0, F)
    n = len(F.VARIANTS[VAR])
    lower = np.concatenate([F.lb_of(VAR), np.full(len(start)-n, -np.inf)])
    res = least_squares(fun, start, bounds=(lower, np.inf), method='trf',
                        jac_sparsity=sp, x_scale='jac', max_nfev=max_nfev,
                        ftol=ftol, xtol=xtol, gtol=gtol)
    if info is not None:
        info.update(njev=int(res.njev), optimality=float(res.optimality),
                    latent_rms_sigma=float(np.sqrt(np.mean(res.x[n:]**2))),
                    data_sse=float(np.sum(res.fun[:-(len(start)-n)]**2)),
                    prior_sse=float(np.sum(res.x[n:]**2)))
    return F.expand(res.x[:n], F.VARIANTS[VAR]), 2*res.cost, res.nfev, res.status, None
