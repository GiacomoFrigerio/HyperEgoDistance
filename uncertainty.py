# Resample entire backgrounds when estimating uncertainty in average precision.

import numpy as np
from sklearn.metrics import average_precision_score


def bootstrap_ap(d,y,bg,same,rng,reps=1000):
    i,j=np.triu_indices(len(y),1)
    keep=(bg[i]==bg[j])==same
    i,j=i[keep],j[keep]
    s=d[i,j]
    order=np.argsort(-s,kind="stable")
    i,j,s=i[order],j[order],s[order]
    truth=y[i]!=y[j]
    ends=np.flatnonzero(np.r_[s[1:]!=s[:-1],True])
    ib,jb=bg[i],bg[j]
    n=int(bg.max())+1
    vals=[]
    def ap(weight):
        tp=np.cumsum(weight*truth)[ends]
        total=np.cumsum(weight)[ends]
        precision=np.divide(tp,total,out=np.zeros(len(tp)),where=total>0)
        return float(np.dot(np.diff(np.r_[0,tp])/tp[-1],precision))
    np.testing.assert_allclose(ap(np.ones(len(s))),average_precision_score(truth,s),atol=1e-12)
    for w in rng.multinomial(n,np.full(n,1/n),size=reps):
        weight=w[ib] if same else w[ib]*w[jb]
        if np.any(weight*truth):
            vals.append(ap(weight))
    return np.clip(np.quantile(vals,[.025,.975]),0.,1.)
