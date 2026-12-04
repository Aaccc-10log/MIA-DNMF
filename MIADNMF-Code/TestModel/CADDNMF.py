import torch
from torch import nn
from .Initialization import deep_nmf_pretrain
from .Diffusion import CommunityDiffusion, membership
from .Loss import (reconstruction_loss, diffusion_consistency_loss,
                   modularity_loss, graph_regularization_loss, prototype_contrastive_loss)


class CADDNMF(nn.Module):
    def __init__(self, A, config):
        super().__init__()
        self.config = dict(config)
        self.eps = config.get('eps', 1e-8)
        A = A.detach().to(dtype=torch.float32).to_sparse_coo().coalesce()
        if A.shape[0] != A.shape[1] or not torch.isfinite(A.values()).all() or (A.values() < 0).any():
            raise ValueError('A must be square, finite and nonnegative')
        factors, H = deep_nmf_pretrain(A, config['layers'], config['pre_iterations'], self.eps)
        self.U_list = nn.ParameterList([nn.Parameter(U) for U in factors])
        self.H = nn.Parameter(H)
        self.diffusion = CommunityDiffusion(
            A, config['diffusion_steps'], config['alpha'], config['rho'], self.eps,
            num_classes=H.shape[0], diffusion_type=config.get('diffusion_type', 'fixed'),
            stats_strength=config.get('stats_strength', 0.), stats_hidden=config.get('stats_hidden', 16))

    def get_basis(self):
        # Right-to-left multiplication keeps intermediates narrow.
        U = self.U_list[-1]
        for factor in reversed(self.U_list[:-1]):
            U = factor @ U
        return U

    def forward(self, use_diffusion=True):
        U = self.get_basis()
        # Remove arbitrary community-wise scaling before computing affinities.
        # U_norm @ H_scaled == U @ self.H.
        scale = U.norm(dim=0).clamp_min(self.eps)
        U = U / scale
        H = self.H * scale[:, None]
        mode = self.config['mode'] if use_diffusion else 'none'
        H_diff = self.diffusion(H, mode, self.config['detach'])
        return {'U': U, 'H': H, 'H_diff': H_diff, 'scale': scale,
                'use_diffusion': mode != 'none' and self.diffusion.steps > 0}

    def loss(self, outputs):
        U, H, HD = (outputs[k] for k in ('U', 'H', 'H_diff'))
        e, w = self.diffusion.edge_index, self.diffusion.edge_weight
        rec = reconstruction_loss(U, HD, e, w, self.eps)
        zero = rec.new_zeros(())
        ld, lm, lr = (self.config.get(k, 0.) for k in ('lambda_diff', 'lambda_mod', 'lambda_reg'))
        diff = diffusion_consistency_loss(H, HD, self.eps) if ld and outputs['use_diffusion'] else zero
        mod = modularity_loss(HD, e, w, self.diffusion.degree, self.eps) if lm else zero
        reg = graph_regularization_loss(HD, e, w, self.eps) if lr else zero
        lp = self.config.get('lambda_proto', 0.)
        proto = zero
        if lp and outputs['use_diffusion']:
            # Use the last intermediate DNMF representation, not a new encoder.
            # Undo the community-wise scale transfer before applying the last basis.
            if len(self.U_list) > 1:
                basis = self.U_list[-1] / outputs['scale'][None, :]
                Z, ZD = basis @ H, basis @ HD
            else:
                Z, ZD = H, HD
            proto = prototype_contrastive_loss(Z, ZD, H,
                       self.config.get('proto_temperature', 0.2), self.eps)
        total = rec + ld*diff + lm*mod + lr*reg + lp*proto
        return total, {k: v.detach().item() for k, v in
                       zip(('total','rec','diff','mod','reg','proto'), (total,rec,diff,mod,reg,proto))}

    @torch.no_grad()
    def project_nonnegative(self):
        for p in [*self.U_list, self.H]:
            p.clamp_(min=self.eps)

    @torch.no_grad()
    def diffusion_diagnostics(self, use_diffusion=True):
        if self.diffusion.logits is None or not use_diffusion:
            return None
        outputs = self(use_diffusion)
        H, HD = outputs['H'], outputs['H_diff']
        beta = self.diffusion.community_weights(H, detach=True)
        omega = self.diffusion.node_weights(H, detach=True)
        steps = torch.arange(beta.shape[1], device=beta.device, dtype=beta.dtype)
        pred = HD.argmax(dim=0)
        features, statistics = self.diffusion.community_statistics(membership(H, self.eps))
        return {
            'statistics': {k: v.cpu().tolist() for k,v in statistics.items()},
            'statistics_features': features.cpu().tolist(),
            'beta': beta.cpu().tolist(),
            'effective_order': (beta @ steps).cpu().tolist(),
            'soft_size_before': membership(H, self.eps).sum(0).cpu().tolist(),
            'soft_size_after': membership(HD, self.eps).sum(0).cpu().tolist(),
            'hard_size_after': torch.bincount(pred, minlength=H.shape[0]).cpu().tolist(),
            'mean_node_weights': omega.mean(0).cpu().tolist(),
            'node_effective_order': (omega @ steps).cpu().tolist(),
        }

    @torch.no_grad()
    def predict(self, use_diffusion=True):
        return self(use_diffusion)['H_diff'].argmax(dim=0)
