# Generate the backgrounds and module switches for the recovery experiment.

from collections import Counter
from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import average_precision_score

from analysis_core import PROJECTIONS, cdf_counts, projection, weighted_features
from control_core import TRADE_A, TRADE_B

M = 20
N = 7*M
COMMON = ((1,3,6),(2,4,6),(5,6))
METHODS = ("HEgo-hcp","HEgo-hp","WEgo-size","WEgo-count","Binary")


def module(j, state):
    return {tuple(7*j+v for v in e) for e in (TRADE_B if state else TRADE_A) + COMMON}


def make_background(rng, extra):
    order = rng.permutation(M)
    edges = {tuple(sorted((7*int(order[i])+6, 7*int(rng.choice(order[:i]))+6))) for i in range(1,M)}
    n0 = len(edges)
    while len(edges) < n0+extra:
        size = int(rng.choice([2,3],p=[.5,.5]))
        modules = rng.choice(M,size,replace=False)
        v = 7*modules+rng.integers(0,7,size)
        edges.add(tuple(sorted(map(int,v))))
    return edges


def graph(background, switched):
    return {"n":N,"edges":tuple(sorted(background.union(*(module(j,j in switched) for j in range(M)))))}


def pair_counts_by_size(g):
    return Counter((len(e),u,v) for e in g["edges"] for u,v in combinations(e,2))


def projected(g):
    mats={p:projection(g,p) for p in PROJECTIONS}
    sc={p:weighted_features(*matrix)[0] for p,matrix in mats.items()}
    A=mats["count_noloop"][0].astype(np.int64)
    A.data[:]=1
    binary=weighted_features(sparse.csr_matrix(A))[0]
    return mats, sc, binary


def distances(clouds, L=20):
    counts=np.stack([cdf_counts(v,L)[0] for v in clouds])
    return squareform(pdist(counts.astype(float),"euclidean"))/(len(clouds[0])*np.sqrt(counts.shape[1]-1))


def scores(D,y,bg):
    i,j=np.triu_indices(len(y),1)
    labels=y[i]!=y[j]
    within=bg[i]==bg[j]
    rows=[]
    for name,mask in (("within_background",within),("across_backgrounds",~within)):
        d=D[i[mask],j[mask]]
        c=labels[mask]
        rows.append(dict(task=name,n_pairs=len(c),prevalence=float(c.mean()),
                         AUPR=float(average_precision_score(c,d)),
                         same_median=float(np.median(d[~c])),different_median=float(np.median(d[c]))))
    return rows
