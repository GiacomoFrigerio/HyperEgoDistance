# Reference comparison methods and hypergraph generators from Cosimo Agostinelli.
# See the accompanying LICENSE and README for attribution and local changes.

import numpy as np
import networkx as nx
import xgi
from scipy.stats import kurtosis, skew
from scipy.cluster import hierarchy
from scipy.spatial import distance
from itertools import combinations


def feature_vec(H):

    deg_dict = H.nodes.degree.asdict()

    pd1_nneig = []

    pd2_hdeg = list(deg_dict.values())

    pd4_avg_hsize = []

    pd5_std_hsize = []

    pd6_neig_nneig = []

    pd7_neig_hdeg = H.nodes.average_neighbor_degree.aslist()

    pd9_ego_neig = []

    for i in H.nodes:

        neig_i = H.nodes.neighbors(i)
        pd1_nneig.append(len(neig_i))

        if len(neig_i) == 0:
            pd4_avg_hsize.append(0.0)
            pd5_std_hsize.append(0.0)
            pd6_neig_nneig.append(0.0)

            pd9_ego_neig.append(0.0)
        else:
            edge_neig_i = xgi.edge_neighborhood(H, i, include_self=True)
            hsizes = [len(j) for j in edge_neig_i]
            pd4_avg_hsize.append(np.mean(hsizes))
            pd5_std_hsize.append(np.std(hsizes))

            neig_nneig_i = [len(H.nodes.neighbors(j)) for j in neig_i]
            pd6_neig_nneig.append(np.mean(neig_nneig_i))

            neig_neig_i = set()
            for j in neig_i:
                neig_j = H.nodes.neighbors(j)
                neig_neig_i = neig_neig_i.union(neig_j)

            pd9_ego_neig.append(len(neig_neig_i - neig_i) - 1)

    features_distr_list = [
        pd1_nneig,
        pd2_hdeg,
        pd4_avg_hsize,
        pd5_std_hsize,
        pd6_neig_nneig,
        pd7_neig_hdeg,
        pd9_ego_neig,
    ]
    hgraph_fvec = []

    for f_distr in features_distr_list:

        hgraph_fvec += [
            np.median(f_distr),
            np.mean(f_distr),
            np.std(f_distr),
        ]

    return hgraph_fvec


def H_to_G_mapping(H):

    new_nodes = list(H.edges)
    new_edges = []
    sizes = H.edges.size.asdict()

    for id1, id2 in combinations(H.edges, 2):
        e1 = H.edges.members(id1)
        e2 = H.edges.members(id2)
        if len(e1.intersection(e2)) > 0:
            new_edges.append((id1, id2))

    G = nx.Graph()
    G.add_nodes_from(new_nodes)
    G.add_edges_from(new_edges)
    nx.set_node_attributes(G, sizes, name="size")

    return G


def hyperedge_portrait(H):

    G = H_to_G_mapping(H)
    N = G.number_of_nodes()
    sizes_dict = nx.get_node_attributes(G, "size")
    s_max = np.max(xgi.unique_edge_sizes(H))

    CC = [G.subgraph(c).copy() for c in nx.connected_components(G)]

    dist_dict = dict()
    lengths = set()
    for Gc in CC:
        for i in Gc.nodes:
            dist_dict[i] = nx.shortest_path_length(Gc, i)
            lengths |= set(dist_dict[i].values())

    dia = max(lengths)
    B = np.zeros((s_max - 1, s_max - 1, dia + 1, N), dtype=int)

    for Gc in CC:
        for i in Gc.nodes:
            m = sizes_dict[i] - 2
            dd_i = dist_dict[i]
            counter = np.zeros((s_max - 1, dia + 1), dtype=int)

            for j in Gc.nodes:
                counter[sizes_dict[j] - 2][dd_i[j]] += 1

            for n in range(s_max - 1):
                for l in range(dia + 1):
                    k = counter[n][l]
                    B[m][n][l][k] += 1

    return B


def pad_h_portraits(B1, B2):

    lastcol1 = max(np.nonzero(B1)[3])
    lastcol2 = max(np.nonzero(B2)[3])
    lastcol = max(lastcol1, lastcol2)
    B1 = B1[:, :, :, : lastcol + 1]
    B2 = B2[:, :, :, : lastcol + 1]

    for i in range(4):
        max_dim = max(B1.shape[i], B2.shape[i])

        dims = list(B1.shape)
        dims[i] = max_dim - dims[i]
        to_stack = np.zeros(dims, dtype=int)
        B1 = np.append(B1, to_stack, axis=i)

        dims = list(B2.shape)
        dims[i] = max_dim - dims[i]
        to_stack = np.zeros(dims, dtype=int)
        B2 = np.append(B2, to_stack, axis=i)

    return (B1, B2)


def hyper_portrait_divergence(B1, B2):

    if isinstance(B1, xgi.Hypergraph):
        B1 = hyperedge_portrait(B1)
        B2 = hyperedge_portrait(B2)

    B1, B2 = pad_h_portraits(B1, B2)
    P1 = np.ravel(B1)
    P2 = np.ravel(B2)
    JSD = distance.jensenshannon(P1, P2, base=2)

    return JSD * JSD


def DunnIndex(distances, n_clusters, method="single"):

    D = distance.squareform(distances)

    Z = hierarchy.linkage(np.array(distances), method=method)
    clst_assign = hierarchy.cut_tree(Z, n_clusters=n_clusters)
    idxs = dict()
    denoms = []
    nums = []

    for clst in range(n_clusters):
        idxs[clst] = [idx for idx in np.where(clst_assign == clst)[0]]

        if len(idxs[clst]) > 1:
            dists_in_c = [D[i, j] for i, j in combinations(idxs[clst], 2)]
            denoms.append(np.max(dists_in_c))

    for c1, c2 in combinations(range(n_clusters), 2):

        dists_out_c = [D[i, j] for i in idxs[c1] for j in idxs[c2]]
        nums.append(np.min(dists_out_c))

    DI = np.min(nums) / np.max(denoms)

    return DI
