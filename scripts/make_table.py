"""Render results/results.csv as a Markdown table.

Run after a sweep to regenerate the comparison table in the README:

    python scripts/make_table.py                 # print to stdout
    python scripts/make_table.py >> README.md    # or redirect

Rows are ordered baselines first, then the HGNN by descending test accuracy, so
the strongest construction rises to the top.
"""

from __future__ import annotations

import sys
import pandas as pd

STRATEGY_ORDER = ["none", "knn-graph", "categorical", "binned",
                  "kmeans", "knn", "combined"]


def main(path: str = "results/results.csv") -> None:
    df = pd.read_csv(path)
    # Keep the most recent run of each (model, strategy) pair.
    df = df.groupby(["model", "strategy"], as_index=False).last()
    df["order"] = df["strategy"].map(
        {s: i for i, s in enumerate(STRATEGY_ORDER)}).fillna(99)

    baselines = df[df.model != "hgnn"].sort_values("order")
    hgnn = df[df.model == "hgnn"].sort_values("test_acc", ascending=False)
    ordered = pd.concat([baselines, hgnn])

    def pct(x):
        return f"{x * 100:.2f}"

    print("| Model | Construction | Test acc | Test acc (±) | Test macro-F1 | Train acc |")
    print("|---|---|---|---:|---:|---:|---:|")
    for _, r in ordered.iterrows():
        print(f"| {r.model.upper()} | {r.strategy} | {pct(r.test_acc)} | "
              f"±{pct(r.test_acc_std)} | {pct(r.test_f1)} | {pct(r.train_acc)} |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/results.csv")
