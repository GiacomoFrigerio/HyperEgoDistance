# Build the hub construction for the projection-preserving switch.

from control_core import TRADE_A, TRADE_B

BACKGROUND = ((1, 3, 6), (2, 4, 6), (5, 6))
MODES = (TRADE_A, TRADE_B)


def record(k, switched):
    hub = 7*k
    edges = [tuple(v + 7*j for v in e) + (hub,)
             for j in range(k)
             for e in sorted(MODES[int(j < switched)] + BACKGROUND)]
    return {"n": hub+1, "edges": edges}
