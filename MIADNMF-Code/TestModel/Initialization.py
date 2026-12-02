import torch


@torch.no_grad()
def nmf_pretrain(X, rank, iterations=100, eps=1e-8):
    m, n = X.shape
    U = torch.rand(m, rank, device=X.device, dtype=X.dtype).clamp_min_(eps)
    H = torch.rand(rank, n, device=X.device, dtype=X.dtype).clamp_min_(eps)
    sparse = X.layout != torch.strided
    XT = X.transpose(0, 1).coalesce() if sparse else X.T
    for _ in range(iterations):
        numerator = torch.sparse.mm(XT, U).T if sparse else U.T @ X
        H.mul_(numerator / ((U.T @ U) @ H).clamp_min(eps)).clamp_(min=eps)
        numerator = torch.sparse.mm(X, H.T) if sparse else X @ H.T
        U.mul_(numerator / (U @ (H @ H.T)).clamp_min(eps)).clamp_(min=eps)
        # Normalize basis columns and transfer scale to H, preserving UH.
        scale = U.norm(dim=0).clamp_min(eps)
        U.div_(scale)
        H.mul_(scale[:, None])
    return U, H


@torch.no_grad()
def deep_nmf_pretrain(A, layers, iterations=100, eps=1e-8):
    if not layers or any(r < 1 for r in layers):
        raise ValueError('layers must contain positive ranks')
    if any(b > a for a, b in zip([A.shape[0]] + list(layers), layers)):
        raise ValueError('layers must be non-increasing')
    X, factors = A, []
    for rank in layers:
        U, X = nmf_pretrain(X, rank, iterations, eps)
        factors.append(U)
    return factors, X
