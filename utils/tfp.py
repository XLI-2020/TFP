"""Temporal feature propagation: the core of wTFP and wTFPd (Sections 3 and 4)."""
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.transforms import FeaturePropagation


def tng_edge_index(window_len, tau):
    """Algorithm 1: link each instance to its tau succeeding instances, both ways.

    Returns the non-zero entries of the (T+p) x (T+p) adjacency matrix.
    """
    adj = np.zeros((window_len, window_len))
    for i in range(window_len):
        adj[i, i + 1:i + 1 + tau] = 1
        adj[i + 1:i + 1 + tau, i] = 1
    return torch.FloatTensor(adj).nonzero().t().contiguous()


def knn_edge_index(X, k):
    """Each row's k nearest rows by Euclidean distance, as neighbor -> row edges."""
    dist = torch.cdist(X, X)
    dist.fill_diagonal_(float('inf'))
    neighbors = dist.topk(k, largest=False).indices
    rows = torch.arange(len(X)).repeat_interleave(k)
    return torch.stack([neighbors.reshape(-1), rows])


def radius_edge_index(X, r):
    """All pairs of distinct rows within Euclidean distance r."""
    dist = torch.cdist(X, X)
    dist.fill_diagonal_(float('inf'))
    return (dist <= r).nonzero().t().contiguous()


def window_sparsity(missing):
    """Equation 14: the proportion of missing values in the window."""
    return missing.sum() / missing.size


def dynamic_tau(r_w, k=5):
    """Equation 16: tau = max(1, floor(k * r_w))."""
    return max(1, int(k * r_w))


def propagate(X, missing, edge_index, iterations):
    """Algorithm 2, lines 2-4: X <- A_norm X, then reset the observed entries.

    X is a zero-filled float tensor, missing a boolean tensor of the same shape.
    """
    data = Data(x=X, edge_index=edge_index)
    return FeaturePropagation(missing_mask=missing, num_iterations=iterations)(data).x
