import torch
from torch import nn


def membership(H, eps=1e-8):
    """H: [K,N], return Q: [N,K]."""
    Q = H.T.clamp_min(eps)
    return Q / Q.sum(dim=1, keepdim=True)


class CommunityDiffusion(nn.Module):
    def __init__(self, A, steps=2, alpha=0.3, rho=0.1, eps=1e-8):
        super().__init__()
        if steps < 0 or not 0 <= alpha <= 1 or not 0 < rho <= 1:
            raise ValueError('Invalid diffusion parameters')
        A = A.to_sparse_coo().coalesce()
        self.n = A.shape[0]
        self.steps, self.alpha, self.rho, self.eps = steps, alpha, rho, eps
        self.register_buffer('edge_index', A.indices())
        self.register_buffer('edge_weight', A.values())
        degree = A.values().new_zeros(self.n).index_add_(0, A.indices()[0], A.values())
        self.register_buffer('degree', degree)
        isolated = torch.where(degree == 0)[0]
        self.register_buffer('isolated', isolated)

    def compute_affinity(self, Q):
        src, dst = self.edge_index
        return (Q[src] * Q[dst]).sum(dim=1)

    def build_transition(self, H, mode='community', detach=True):
        src, dst = self.edge_index
        if mode == 'community':
            Q = membership(H.detach() if detach else H, self.eps)
            w = self.edge_weight * (self.rho + (1-self.rho) * self.compute_affinity(Q))
        elif mode == 'vanilla':
            w = self.edge_weight
        else:
            raise ValueError(f'Unknown diffusion mode: {mode}')
        # No artificial self-loops except isolated nodes; restart controls retention.
        src = torch.cat((src, self.isolated))
        dst = torch.cat((dst, self.isolated))
        w = torch.cat((w, w.new_ones(self.isolated.numel())))
        degree = w.new_zeros(self.n).index_add(0, src, w)
        w = w / degree[src].clamp_min(self.eps)
        return torch.sparse_coo_tensor(torch.stack((src, dst)), w,
                                       (self.n, self.n)).coalesce()

    def propagate(self, H, P):
        H0 = H.T
        X = H0
        for _ in range(self.steps):
            X = (1-self.alpha) * torch.sparse.mm(P, X) + self.alpha * H0
        return X.T

    def forward(self, H, mode='community', detach=True):
        if mode == 'none' or self.steps == 0 or self.alpha == 1:
            return H
        return self.propagate(H, self.build_transition(H, mode, detach))
