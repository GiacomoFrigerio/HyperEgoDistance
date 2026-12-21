# Summarize the three-family benchmark scores as means and standard deviations over seeds.

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    frame = pd.read_csv(args.input)
    if frame.duplicated(["benchmark", "rep_seed", "method"]).any():
        raise ValueError("Expected one score per benchmark, seed and method")
    table = frame.groupby(["benchmark", "method"]).agg(
        AUPR=("AUPR", "mean"), AUPR_sd=("AUPR", "std"),
        ARI=("ARI", "mean"), ARI_sd=("ARI", "std"), n_seeds=("rep_seed", "nunique"))
    out = args.out or args.input.parent / "table1_three_family.csv"
    table.to_csv(out)
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
