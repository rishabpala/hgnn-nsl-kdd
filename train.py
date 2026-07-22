"""Train and evaluate a hypergraph network, or a baseline, on NSL-KDD.

The construction strategy is an ordinary command-line argument, and each
configuration is run over several fixed seeds so every number reported carries a
mean and standard deviation rather than resting on one lucky initialization.
Results append to a CSV, which is what lets the comparison table in the README
be regenerated rather than transcribed by hand.

Examples
--------
    python train.py --strategy knn --model hgnn --seeds 0 1 2
    python train.py --strategy combined --protocol merged
    python train.py --sweep --seeds 0 1 2      # every strategy and baseline
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

from src.baselines import GCN, MLP, knn_adjacency
from src.data import load_dataset
from src.hypergraph import build_strategy, to_torch_sparse, hypergraph_stats
from src.model import DeepHGNN

MODEL_REGISTRY = {"hgnn": DeepHGNN, "mlp": MLP, "gcn": GCN}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_operators(data, args):
    """Construct the propagation operator each split needs for the chosen model.

    The HGNN receives the incidence matrix produced by the fitted construction
    strategy, the GCN receives a normalized kNN adjacency, and the MLP receives
    nothing. The return value pairs the three operators with descriptive stats
    for the training hypergraph, which are empty for the two baselines since
    neither builds one.
    """
    if args.model == "mlp":
        return (None, None, None), {}
    if args.model == "gcn":
        k = args.knn_k
        ops = tuple(knn_adjacency(X.numpy(), k)
                    for X in (data.X_train, data.X_val, data.X_test))
        return ops, {}
    # Fit the strategy on the training records, then reuse it to build each split.
    strat = build_strategy(args.strategy, n_bins=args.n_bins,
                           n_clusters=args.n_clusters, k=args.knn_k)
    strat.fit(data.df_train, data.X_train.numpy())
    Hs = [strat.build(df, X.numpy()) for df, X in (
        (data.df_train, data.X_train), (data.df_val, data.X_val),
        (data.df_test, data.X_test))]
    stats = hypergraph_stats(Hs[0])
    ops = tuple(to_torch_sparse(H) for H in Hs)
    return ops, stats


def train_once(data, ops, args, seed, device):
    """Train one model to convergence on a single seed and return its metrics.

    Training is full-batch: at these sizes the whole split fits in memory, so
    each step is one forward and backward pass over the entire graph. We keep the
    parameters that minimize validation loss and stop once it has failed to
    improve for ``patience`` epochs, which guards against the late overfitting the
    train/test gap would otherwise invite."""
    set_seed(seed)
    op_tr, op_val, op_te = (o.to(device) if o is not None else None for o in ops)
    Xtr, ytr = data.X_train.to(device), data.y_train.to(device)
    Xval, yval = data.X_val.to(device), data.y_val.to(device)
    Xte, yte = data.X_test.to(device), data.y_test.to(device)

    model = MODEL_REGISTRY[args.model](
        in_features=data.num_features, hidden_features=args.hidden,
        out_features=data.num_classes, num_layers=args.layers,
        dropout=args.dropout,
    ).to(device)

    if args.class_weights:
        w = compute_class_weight("balanced", classes=np.arange(data.num_classes),
                                 y=data.y_train.numpy())
        weight = torch.tensor(w, dtype=torch.float32, device=device)
    else:
        weight = None
    criterion = nn.CrossEntropyLoss(weight=weight)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr,
                             weight_decay=args.weight_decay)

    best_val, best_state, patience = float("inf"), None, 0
    for _ in range(args.epochs):
        model.train()
        optim.zero_grad()
        loss = criterion(model(Xtr, op_tr), ytr)
        loss.backward()
        optim.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(Xval, op_val), yval).item()
        if val_loss < best_val - 1e-4:
            best_val, best_state, patience = val_loss, {
                k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        def evaluate(X, op, y):
            pred = model(X, op).argmax(1).cpu().numpy()
            yt = y.cpu().numpy()
            return (accuracy_score(yt, pred),
                    f1_score(yt, pred, average="macro", zero_division=0))
        tr_acc, tr_f1 = evaluate(Xtr, op_tr, ytr)
        te_acc, te_f1 = evaluate(Xte, op_te, yte)
    return dict(train_acc=tr_acc, train_f1=tr_f1, test_acc=te_acc, test_f1=te_f1)


def aggregate(runs: list[dict]) -> dict:
    keys = runs[0].keys()
    return {k: (float(np.mean([r[k] for r in runs])),
                float(np.std([r[k] for r in runs]))) for k in keys}


def append_csv(path: str, row: dict) -> None:
    exists = os.path.exists(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow(row)


def run_config(args, strategy, model_name, device):
    """Run one (strategy, model) config across all seeds and log the result."""
    a = argparse.Namespace(**vars(args))
    a.strategy, a.model = strategy, model_name
    data = load_dataset(args.data_dir, args.protocol, args.task, seed=args.seeds[0])

    ops, stats = build_operators(data, a)

    t0 = time.time()
    runs = [train_once(data, ops, a, s, device) for s in args.seeds]
    agg = aggregate(runs)
    secs = time.time() - t0

    print(f"\n=== {model_name.upper()} | strategy={strategy} | "
          f"protocol={args.protocol} | task={args.task} ===")
    if stats:
        print(f"  H(train): {stats['n_edges']} edges, "
              f"mean node deg {stats['mean_node_degree']:.1f}, "
              f"mean edge size {stats['mean_edge_size']:.1f}")
    for k in ["train_acc", "test_acc", "train_f1", "test_f1"]:
        m, s = agg[k]
        print(f"  {k:10s}: {m*100:6.2f}% ± {s*100:.2f}")

    append_csv(args.out, dict(
        model=model_name, strategy=strategy, protocol=args.protocol,
        task=args.task, seeds="|".join(map(str, args.seeds)),
        train_acc=round(agg["train_acc"][0], 4), train_acc_std=round(agg["train_acc"][1], 4),
        test_acc=round(agg["test_acc"][0], 4), test_acc_std=round(agg["test_acc"][1], 4),
        train_f1=round(agg["train_f1"][0], 4), test_f1=round(agg["test_f1"][0], 4),
        n_edges=stats.get("n_edges", 0), seconds=round(secs, 1),
    ))
    return agg


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strategy", default="knn",
                   help="categorical | binned | kmeans | knn | combined")
    p.add_argument("--model", default="hgnn", choices=list(MODEL_REGISTRY))
    p.add_argument("--protocol", default="official", choices=["official", "merged"])
    p.add_argument("--task", default="multiclass", choices=["multiclass", "binary"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.6)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--class-weights", action="store_true",
                   help="balance CE loss by class frequency (helps macro-F1)")
    p.add_argument("--n-bins", type=int, default=8)
    p.add_argument("--n-clusters", type=int, default=20)
    p.add_argument("--knn-k", type=int, default=15)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="results/results.csv")
    p.add_argument("--sweep", action="store_true",
                   help="run every strategy x {hgnn,gcn} plus the MLP control")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | seeds: {args.seeds}")

    if args.sweep:
        strategies = ["categorical", "binned", "kmeans", "knn", "combined"]
        # Baselines don't use the hypergraph, so run each once.
        run_config(args, "none", "mlp", device)        # structure-free control
        run_config(args, "knn-graph", "gcn", device)   # pairwise-graph baseline
        # The HGNN gets swept across every construction strategy.
        for strat in strategies:
            run_config(args, strat, "hgnn", device)
    else:
        run_config(args, args.strategy, args.model, device)
    print(f"\nResults appended to {args.out}")


if __name__ == "__main__":
    main()
