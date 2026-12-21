# Generate small examples of the matched-resource and six-family hypergraphs.
# Save the edge lists and the actual edge counts so the resources can be inspected.

import json
from collections import Counter
from pathlib import Path
import pandas as pd
from matched_generators import generate_er_exact, generate_cm_exact, generate_ws_exact
from extension_v4_production.hoext.generators import build_corpus


def main():
    out = Path("outputs/families")
    out.mkdir(parents=True, exist_ok=True)
    graphs = []
    counts = {2: 100, 3: 40, 4: 20}
    for name, graph in [
        ("ER", generate_er_exact(100, counts, seed=123)),
        ("CM", generate_cm_exact(100, counts, seed=123)),
        ("WS", generate_ws_exact(100, counts, (0.2, 0.2, 0.2), seed=123)),
    ]:
        graphs.append((name, 100, graph.edges.members()))
    corpus = build_corpus(seed=123, n=100, m=150, n_real=1, level_mode="central")
    for graph in corpus:
        graphs.append((graph.meta["family"], graph.n, graph.edges))
    rows = []
    for name, n, edges in graphs:
        edges = [sorted(int(v) for v in edge) for edge in edges]
        (out / f"{name}.json").write_text(
            json.dumps({"n": n, "edges": edges}, indent=2) + "\n"
        )
        sizes = Counter(map(len, edges))
        rows.append(
            {
                "family": name,
                "n": n,
                "m": len(edges),
                **{f"m{size}": count for size, count in sizes.items()},
            }
        )
    pd.DataFrame(rows).fillna(0).to_csv(out / "resources.csv", index=False)
    print(pd.DataFrame(rows).fillna(0).to_string(index=False))


if __name__ == "__main__":
    main()
