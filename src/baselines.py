"""Baselines the HGNN is measured against.

:class:`MLP` sees only the feature vectors and answers the first question worth
asking: does the constructed structure contribute anything a plain classifier
does not already recover?

:class:`GCN` performs ordinary pairwise message passing over a sparse kNN graph.
It is tempting to instead clique-expand the hypergraph so the GCN sees the same
structure, but NSL-KDD makes that impractical: a categorical hyperedge such as
the neptune flood spans roughly forty thousand records, and expanding it into
pairwise edges produces a dense block on the order of N by N. The HGNN handles
those large edges without ever materializing the clique, which is part of the
comparison, so the GCN is given the standard bounded-degree kNN graph instead.

All three models take the same ``forward(X, op)`` signature, where ``op`` is a
precomputed sparse operator: the incidence matrix for the HGNN, the normalized
adjacency for the GCN, and nothing for the MLP. Building it once per split in
``train.py`` keeps the neighbour search out of the training loop.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import coo_matrix, eye
from sklearn.neighbors import NearestNeighbors


def knn_adjacency(X: np.ndarray, k: int = 10) -> torch.Tensor:
    """Build the symmetric-normalized kNN adjacency ``Â = D^{-1/2}(A+I)D^{-1/2}``
    used by the GCN. The raw neighbour graph is directed, so it is symmetrized
    (an edge wherever either endpoint lists the other) before normalization. The
    result stays sparse with degree bounded by roughly ``2k``, which is what lets
    it scale to a full split."""
    n = len(X)
    k = min(k + 1, n)
    nn_ = NearestNeighbors(n_neighbors=k).fit(X)
    _, idx = nn_.kneighbors(X)
    rows = np.repeat(np.arange(n), k)
    cols = idx.ravel()
    A = coo_matrix((np.ones(n * k, np.float32), (rows, cols)), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float32)      # symmetrize and binarize
    A = A - A.multiply(eye(n))                  # strip the self-edges kNN includes
    A = A + eye(n, dtype=np.float32)            # re-add a clean self-loop per node
    deg = np.asarray(A.sum(1)).ravel()
    dinv = 1.0 / np.sqrt(np.clip(deg, 1e-10, None))
    A = A.tocoo()
    # Keep float32 throughout: numpy promotes 1.0/float32 to float64, which would
    # then clash with the float32 feature matrix inside torch.sparse.mm.
    vals = (dinv[A.row] * A.data * dinv[A.col]).astype(np.float32)
    indices = torch.from_numpy(np.vstack((A.row, A.col)).astype(np.int64))
    return torch.sparse_coo_tensor(indices, torch.from_numpy(vals),
                                   (n, n)).coalesce()


class MLP(nn.Module):
    """Feed-forward classifier over the feature vectors; it takes ``op`` only to
    share the common call signature and never uses it."""

    def __init__(self, in_features, hidden_features, out_features,
                 num_layers=3, dropout=0.5, **_):
        super().__init__()
        dims = [in_features] + [hidden_features] * (num_layers - 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(a, b), nn.BatchNorm1d(b), nn.ReLU(),
                          nn.Dropout(dropout))
            for a, b in zip(dims[:-1], dims[1:])
        )
        self.out_layer = nn.Linear(dims[-1], out_features)

    def forward(self, X, op=None):
        for block in self.blocks:
            X = block(X)
        return self.out_layer(X)


class GCNConv(nn.Module):
    def __init__(self, in_features, out_features, use_bn=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features) if use_bn else nn.Identity()

    def forward(self, X, A_hat):
        return self.bn(self.linear(torch.sparse.mm(A_hat, X)))


class GCN(nn.Module):
    """Graph convolutional network over the sparse kNN adjacency; ``op`` is the
    precomputed ``Â`` from :func:`knn_adjacency`."""

    def __init__(self, in_features, hidden_features, out_features,
                 num_layers=2, dropout=0.5, use_bn=True, **_):
        super().__init__()
        assert num_layers >= 2
        self.input = GCNConv(in_features, hidden_features, use_bn)
        self.hidden = nn.ModuleList(
            GCNConv(hidden_features, hidden_features, use_bn)
            for _ in range(num_layers - 2)
        )
        self.out_layer = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X, A_hat):
        h = self.dropout(F.relu(self.input(X, A_hat)))
        for conv in self.hidden:
            h = self.dropout(F.relu(conv(h, A_hat)))
        return self.out_layer(h)
