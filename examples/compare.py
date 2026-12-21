# Compare two small hypergraphs and save their node features and signatures.
# Run this example from the repository root with python -m examples.compare.

from pathlib import Path
import numpy as np
import xgi
from hyperego import node_feature_table, hyper_ego_signature, signature_distance


def main():
    first = xgi.Hypergraph([[0, 1, 2], [1, 2, 3], [3, 4]])
    second = xgi.Hypergraph([[0, 1, 2], [2, 3, 4], [0, 4]])
    out = Path("outputs/example")
    out.mkdir(parents=True, exist_ok=True)
    signatures = []
    for name, graph in [("first", first), ("second", second)]:
        node_feature_table(graph).to_csv(out / f"{name}_features.csv", index=False)
        signature = hyper_ego_signature(graph, mode="hcp")
        np.save(out / f"{name}_hcp.npy", signature)
        signatures.append(signature)
    distance = signature_distance(*signatures)
    print(f"HyperEgo-HCP distance: {distance:.8f}")
    print(f"Saved features and signatures in {out}")


if __name__ == "__main__":
    main()
