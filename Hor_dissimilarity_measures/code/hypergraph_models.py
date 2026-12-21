# Reference comparison methods and hypergraph generators from Cosimo Agostinelli.
# See the accompanying LICENSE and README for attribution and local changes.

import numpy as np
import networkx as nx
import xgi


def stratified_er_hypergraph(N, ps, p_type="prob", seed=None):

    nodes = range(N)
    H = xgi.Hypergraph()
    H.add_nodes_from(nodes)
    m_max = len(ps)

    for s in range(m_max):
        H_s = xgi.uniform_erdos_renyi_hypergraph(
            N, s + 2, ps[s], p_type=p_type, seed=seed
        )
        edges = H_s.edges.members()
        H.add_edges_from(edges)

    return H


def powerlaw_degree_distribution(N, gamma, seed, cutoff=np.inf):

    np.random.seed(seed)
    xs = np.random.random(N)
    ks = []
    for x in xs:
        k = (1.0 - x) ** (1.0 / (1.0 - gamma))
        k_ = np.min([k, cutoff])
        if k_ < 1:
            k_ = 1
        ks.append(int(np.round(k_)))

    return sorted(ks)


def stratified_cm_hypergraph(order_deg_list, seed=None):

    H = xgi.Hypergraph()
    nodes = range(len(order_deg_list[0]))
    H.add_nodes_from(nodes)
    m_max = len(order_deg_list)

    for i in range(m_max):
        k = {n: deg for n, deg in enumerate(order_deg_list[i])}
        H_i = xgi.uniform_hypergraph_configuration_model(k, i + 2, seed=seed)
        edges = H_i.edges.members()
        H.add_edges_from(edges)

    return H


def stratified_ws_hypergraph(N, ps, seed=None):

    nodes = range(N)
    H = xgi.Hypergraph()
    H.add_nodes_from(nodes)
    m_max = len(ps)

    for s in range(m_max):
        H_s = xgi.watts_strogatz_hypergraph(N, s + 2, 2, 0, ps[s], seed=seed)
        edges = H_s.edges.members()
        H.add_edges_from(edges)

    return H
