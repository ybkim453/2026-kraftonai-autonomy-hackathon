"""LAT16 window start velocity + heading; only psi,u,v,r residuals and priors."""
import numpy as np
from scipy.sparse import csr_matrix

def problem(rows,x0,F):
    free=F.VARIANTS['free_krev_v13_sc'];n=len(free)
    cmd,st=F.CMD[list(rows)],F.ST[list(rows)]
    W=np.array([(i,j) for i in range(len(rows)) for j in range(0,st.shape[1]-21,10)])
    nw=len(W);mw=80;m=nw*mw;nl=4*nw
    meas=np.stack([st[W[:,0],W[:,1]+1+k,2:6] for k in range(20)],1)
    cc=np.concatenate([np.tile(np.arange(n),(m,1)),n+4*np.repeat(np.arange(nw),mw)[:,None]+np.arange(4)],1).ravel()
    rr=np.repeat(np.arange(m),n+4)
    rr=np.r_[rr,m+np.arange(nl)];cc=np.r_[cc,n+np.arange(nl)]
    sp=csr_matrix((np.ones(len(rr),dtype=np.int8),(rr,cc)),shape=(m+nl,n+nl))
    sigma=np.array([.00872665,.02,.02,.00872665])
    def fun(x):
        p=F.expand(x[:n],free);delta=x[n:].reshape(nw,4)
        latent=st.copy();latent[W[:,0],W[:,1],2:6]+=delta*sigma
        # Reuse v13 integration verbatim; zero current, discard x/y channels.
        pred=F.windows(p,W,F.actuators(p,cmd),latent,40,'pose',np.zeros((len(rows),2)))[:,:,2:6]
        d=pred-meas;d[:,:,0]=np.arctan2(np.sin(d[:,:,0]),np.cos(d[:,:,0]))
        return np.r_[(d/sigma).ravel(),delta.ravel()]
    return fun,np.r_[x0,np.zeros(nl)],sp
