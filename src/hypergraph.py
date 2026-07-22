"""Hypergraph construction strategies.

Comparing these strategies is the object of the project, so each one is a small
self-contained class rather than a branch inside a single function. A hypergraph
is represented by its sparse incidence matrix ``H`` of shape ``(N, E)``, where
``H[v, e]`` is 1 when record ``v`` participates in hyperedge ``e``.

Strategies share a ``fit`` / ``build`` contract. Anything estimated from the
data (quantile boundaries, cluster centroids) is learned in ``fit`` on the
training records and reused when building the incidence matrix for the other
splits, which keeps test statistics out of the construction. The registry at the
bottom exposes every strategy by name so the training script can switch between
them from a single flag.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, lil_matrix
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]


def _incidence(hyperedges: list[np.ndarray], n_nodes: int) -> csr_matrix:
    """Assemble the (N, E) incidence matrix from a list of member-index arrays.

    Empty hyperedges are discarded so they do not become zero columns that the
    degree normalization would then have to guard against."""
    hyperedges = [e for e in hyperedges if len(e) > 0]
    H = lil_matrix((n_nodes, len(hyperedges)), dtype=np.float32)
    for e, nodes in enumerate(hyperedges):
        H[nodes, e] = 1.0
    return H.tocsr()


def _categorical_edges(df: pd.DataFrame) -> list[np.ndarray]:
    """Group records that share a protocol, service, or flag value, emitting one
    hyperedge per distinct value of each of those three columns."""
    edges = []
    for col in CATEGORICAL_COLS:
        arr = df[col].to_numpy()
        for val in pd.unique(arr):
            edges.append(np.flatnonzero(arr == val))
    return edges


class HypergraphStrategy(ABC):
    """Common interface for the construction strategies. ``fit`` estimates any
    parameters from the training records; ``build`` turns a split into an
    incidence matrix using whatever ``fit`` recorded. Strategies with nothing to
    estimate simply inherit the no-op ``fit``."""

    name: str = "base"

    def fit(self, df: pd.DataFrame, X: np.ndarray) -> "HypergraphStrategy":
        return self

    @abstractmethod
    def build(self, df: pd.DataFrame, X: np.ndarray) -> csr_matrix:
        ...


class Categorical(HypergraphStrategy):
    """The leanest construction: hyperedges come only from protocol_type,
    service, and flag. It encodes which records share a protocol-level identity
    and nothing more, which makes it a useful floor to measure the richer
    strategies against."""

    name = "categorical"

    def build(self, df, X):
        return _incidence(_categorical_edges(df), len(df))


class Binned(HypergraphStrategy):
    """Categorical edges augmented with quantile bins of the heavy-tailed
    numeric columns. The bin boundaries are taken from the training quantiles
    and reapplied with ``pd.cut`` to the other splits, so a "high src_bytes"
    hyperedge refers to the same byte range regardless of which split it is
    built on."""

    name = "binned"

    def __init__(self, n_bins: int = 8,
                 bin_cols=("src_bytes", "dst_bytes", "count", "dst_host_count")):
        self.n_bins = n_bins
        self.bin_cols = list(bin_cols)
        self.edges_: dict[str, np.ndarray] = {}

    def fit(self, df, X):
        self.edges_ = {}
        for col in self.bin_cols:
            _, boundaries = pd.qcut(df[col], q=self.n_bins, retbins=True,
                                    labels=False, duplicates="drop")
            boundaries[0], boundaries[-1] = -np.inf, np.inf
            self.edges_[col] = boundaries
        return self

    def _numeric_edges(self, df) -> list[np.ndarray]:
        edges = []
        for col, boundaries in self.edges_.items():
            codes = pd.cut(df[col], bins=boundaries, labels=False,
                           include_lowest=True).to_numpy()
            for b in np.unique(codes[~np.isnan(codes)]):
                edges.append(np.flatnonzero(codes == b))
        return edges

    def build(self, df, X):
        return _incidence(_categorical_edges(df) + self._numeric_edges(df),
                          len(df))


class KMeansHyper(Binned):
    """Binned edges plus one hyperedge per KMeans cluster in feature space. The
    centroids are fit on the training records and reused to assign the other
    splits, so each cluster hyperedge corresponds to a fixed region of feature
    space rather than being recomputed per split."""

    name = "kmeans"

    def __init__(self, n_clusters: int = 20, **binned_kwargs):
        super().__init__(**binned_kwargs)
        self.n_clusters = n_clusters
        self.km_: KMeans | None = None

    def fit(self, df, X):
        super().fit(df, X)
        self.km_ = KMeans(n_clusters=self.n_clusters, random_state=0, n_init=10)
        self.km_.fit(X)
        return self

    def build(self, df, X):
        labels = self.km_.predict(X)
        cluster_edges = [np.flatnonzero(labels == c)
                         for c in range(self.n_clusters)]
        edges = _categorical_edges(df) + self._numeric_edges(df) + cluster_edges
        return _incidence(edges, len(df))


class KNN(HypergraphStrategy):
    """The construction from Feng et al. (2019): every record spawns a hyperedge
    holding itself and its ``k`` nearest neighbours in feature space. The
    neighbour search runs within the split being built, which matches how the
    trained model is later applied to a test graph it has never seen."""

    name = "knn"

    def __init__(self, k: int = 10):
        self.k = k

    def build(self, df, X):
        n = len(df)
        k = min(self.k + 1, n)  # a point is its own nearest neighbour, so ask for k+1
        nn = NearestNeighbors(n_neighbors=k).fit(X)
        _, idx = nn.kneighbors(X)
        edges = [idx[i] for i in range(n)]
        return _incidence(edges, n)


class Combined(KMeansHyper):
    """Categorical, binned, KMeans, and kNN edges together. It carries the most
    structure of the five and is the natural point of comparison for whether the
    additional edge types buy anything over kNN alone."""

    name = "combined"

    def __init__(self, k: int = 10, **kwargs):
        super().__init__(**kwargs)
        self.k = k

    def build(self, df, X):
        base = super().build(df, X)  # categorical, binned, and cluster edges
        knn = KNN(k=self.k).build(df, X)
        from scipy.sparse import hstack
        # Concatenating along the edge axis unions the two edge sets over a
        # shared node ordering.
        return hstack([base, knn]).tocsr()


STRATEGIES: dict[str, type[HypergraphStrategy]] = {
    cls.name: cls for cls in
    [Categorical, Binned, KMeansHyper, KNN, Combined]
}


def build_strategy(name: str, **kwargs) -> HypergraphStrategy:
    """Look up a strategy by name and construct it. The caller passes the union
    of every strategy's hyperparameters (``k``, ``n_bins``, ``n_clusters``); we
    forward only those the chosen class actually accepts, so a single call site
    can drive all five without special-casing."""
    if name not in STRATEGIES:
        raise ValueError(f"Unknown strategy {name!r}. "
                         f"Choose from {sorted(STRATEGIES)}.")
    cls = STRATEGIES[name]
    import inspect
    valid = set(inspect.signature(cls.__init__).parameters)
    return cls(**{k: v for k, v in kwargs.items() if k in valid})


def to_torch_sparse(H: csr_matrix) -> torch.Tensor:
    """Port a scipy CSR incidence matrix into a coalesced torch sparse tensor,
    the form the message-passing layers expect."""
    H = H.tocoo()
    indices = torch.from_numpy(np.vstack((H.row, H.col)).astype(np.int64))
    values = torch.from_numpy(H.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, H.shape).coalesce()


def hypergraph_stats(H: csr_matrix) -> dict:
    """Descriptive statistics for a hypergraph, used in the logs and the
    structure table in the notebook."""
    node_deg = np.asarray(H.sum(axis=1)).ravel()
    edge_deg = np.asarray(H.sum(axis=0)).ravel()
    return {
        "n_nodes": H.shape[0],
        "n_edges": H.shape[1],
        "nnz": int(H.nnz),
        "mean_node_degree": float(node_deg.mean()),
        "mean_edge_size": float(edge_deg.mean()),
        "isolated_nodes": int((node_deg == 0).sum()),
    }
