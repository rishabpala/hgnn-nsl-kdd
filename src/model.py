"""The hypergraph network: a single symmetric-normalized convolution and a
residual stack of those layers."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HypergraphConv(nn.Module):
    r"""A single hypergraph convolution following Feng et al. (2019),

    .. math:: Y = D_v^{-1/2} H W_e D_e^{-1} H^\top D_v^{-1/2} X \Theta,

    taking unit edge weights so that ``W_e`` drops out. Reading the operator
    right to left, node features are gathered onto the hyperedges they belong to,
    averaged over each edge, scattered back to the member nodes, and finally
    passed through the learned projection ``Θ``. The two ``D_v^{-1/2}`` factors
    sit on either side of the message passing to keep the operator symmetric.
    """

    def __init__(self, in_features: int, out_features: int, use_bn: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features) if use_bn else nn.Identity()

    def forward(self, X: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        Dv = torch.sparse.sum(H, dim=1).to_dense()          # node degrees
        De = torch.sparse.sum(H, dim=0).to_dense()          # edge degrees
        dv = torch.rsqrt(Dv.clamp(min=1e-10))               # D_v^{-1/2}
        de = 1.0 / De.clamp(min=1e-10)                      # D_e^{-1}

        X = dv.unsqueeze(1) * X
        M = torch.sparse.mm(H.transpose(0, 1), X)           # gather nodes -> edges
        M = de.unsqueeze(1) * M                             # average within each edge
        Y = torch.sparse.mm(H, M)                           # scatter edges -> nodes
        Y = dv.unsqueeze(1) * Y
        return self.bn(self.linear(Y))


class DeepHGNN(nn.Module):
    """A stack of hypergraph convolutions with dropout and a residual link.

    Beyond two layers, repeated hypergraph message passing tends to over-smooth,
    pulling node representations toward a common mean. Feeding the first hidden
    representation back in as a skip connection at every subsequent layer keeps
    that from washing out the signal and makes the deeper variants trainable."""

    def __init__(self, in_features: int, hidden_features: int,
                 out_features: int, num_layers: int = 3,
                 dropout: float = 0.5, use_bn: bool = True):
        super().__init__()
        assert num_layers >= 2
        self.input = HypergraphConv(in_features, hidden_features, use_bn)
        self.hidden = nn.ModuleList(
            HypergraphConv(hidden_features, hidden_features, use_bn)
            for _ in range(num_layers - 2)
        )
        self.out_layer = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        h0 = self.dropout(F.relu(self.input(X, H)))
        h = h0
        for conv in self.hidden:
            h = self.dropout(F.relu(conv(h, H) + h0))  # skip back to the first layer
        return self.out_layer(h)
