import torch
from .Diffusion import membership


def reconstruction_loss(U, H, edge_index, edge_weight, eps=1e-8, chunk_size=65536):
    """Exact normalized Frobenius loss, without forming dense UH."""
    src, dst = edge_index
    a2 = edge_weight.square().sum()
    cross = U.new_zeros(())
    for start in range(0, edge_weight.numel(), chunk_size):
        sl = slice(start, start + chunk_size)
        cross = cross + (edge_weight[sl] * (U[src[sl]] * H.T[dst[sl]]).sum(1)).sum()
    gram = ((U.T @ U) * (H @ H.T)).sum()
    return (a2 - 2 * cross + gram).clamp_min(0) / a2.clamp_min(eps)


def diffusion_consistency_loss(H, H_diff, eps=1e-8):
    return (membership(H, eps) - membership(H_diff, eps)).square().sum(1).mean()


def modularity_loss(H, edge_index, edge_weight, degree, eps=1e-8):
    Q = membership(H, eps)
    src, dst = edge_index
    two_m = degree.sum().clamp_min(eps)
    observed = (edge_weight * (Q[src] * Q[dst]).sum(1)).sum()
    expected = (degree @ Q).square().sum() / two_m
    return -(observed - expected) / two_m


def graph_regularization_loss(H, edge_index, edge_weight, eps=1e-8):
    Q = membership(H, eps)
    src, dst = edge_index
    return (edge_weight * (Q[src] - Q[dst]).square().sum(1)).sum() / edge_weight.sum().clamp_min(eps)
