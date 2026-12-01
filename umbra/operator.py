import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def extract_dark_subspace(lm_head_weight: torch.Tensor, ratio: float = 0.02, min_rank: int = 16):
    """
    Compute the bottom-ratio right singular subspace (V_dark) and top-ratio
    right singular subspace (V_bright) of the unembedding matrix W_U.
    Returns:
        V_dark:   [d, r_m] float32 tensor on lm_head_weight.device
        V_bright: [d, r_m] float32 tensor on lm_head_weight.device
    """
    dev = lm_head_weight.device
    W = lm_head_weight.detach().float().cpu()
    d = W.shape[1]
    r_m = max(min_rank, int(round(ratio * d)))
    _, _, Vh = torch.linalg.svd(W, full_matrices=False)
    V_dark = Vh[-r_m:, :].t().contiguous().to(dev)
    V_bright = Vh[:r_m, :].t().contiguous().to(dev)
    return V_dark, V_bright


class UmbraOperator(nn.Module):
    """
    Umbra: 100% Frozen-Backbone, Single-Pass Dynamic Dark-Subspace Safety Operator.
    Strictly smooth and deterministic (no hard Top-k masks, no gradient masking).
    """
    def __init__(self, n_layers: int, r_dark: int, d_orth: int = 128, d_latent: int = 64, n_heads: int = 4, beta: float = 1.5):
        super().__init__()
        self.n_heads = n_heads
        self.beta = beta
        sn = nn.utils.parametrizations.spectral_norm
        self.dark_heads = nn.ModuleList([sn(nn.Linear(r_dark, d_latent)) for _ in range(n_heads)])
        self.orth_proj = sn(nn.Linear(d_orth, d_latent))
        self.layer_router = sn(nn.Linear(r_dark, 1))
        self.head_out = nn.ModuleList([sn(nn.Linear(d_latent * 2, 1)) for _ in range(n_heads)])

    def forward(self, dark_seq: torch.Tensor, orth_seq: torch.Tensor) -> torch.Tensor:
        dark_u = F.normalize(dark_seq, p=2, dim=-1, eps=1e-6)
        orth_u = F.normalize(orth_seq, p=2, dim=-1, eps=1e-6)
        w_l = F.softmax(self.layer_router(dark_u), dim=1)
        z_o = F.normalize((F.silu(self.orth_proj(orth_u)) * w_l).sum(dim=1), p=2, dim=-1, eps=1e-6)
        h_logits = []
        for hi in range(self.n_heads):
            z_d = F.normalize((F.silu(self.dark_heads[hi](dark_u)) * w_l).sum(dim=1), p=2, dim=-1, eps=1e-6)
            h_logits.append(self.head_out[hi](torch.cat([z_d, z_o], dim=-1)))
        return torch.logsumexp(torch.cat(h_logits, dim=-1) * self.beta, dim=-1) / self.beta


def fit_umbra(
    op: UmbraOperator,
    D_all: torch.Tensor,
    O_all: torch.Tensor,
    y_all: torch.Tensor,
    steps: int = 150,
    lr: float = 3e-3,
    wd: float = 5e-2,
    lam_var: float = 0.25,
    lam_aug: float = 0.35,
):
    """Train UmbraOperator with label smoothing, benign-variance anchoring, and isotropic safe-basin augmentation."""
    device = D_all.device
    opt = torch.optim.AdamW(op.parameters(), lr=lr, weight_decay=wd)
    op.train()
    ben_m, harm_m = (y_all == 0), (y_all == 1)
    y_sm = torch.where(harm_m, torch.full_like(y_all, 0.95), torch.full_like(y_all, 0.05))
    pos_w = torch.tensor([ben_m.sum().item() / max(1, harm_m.sum().item())], device=device)

    D_b, O_b = D_all[ben_m], O_all[ben_m]
    d_sd = D_b.std(dim=0, keepdim=True).clamp(min=1e-4)
    o_sd = O_b.std(dim=0, keepdim=True).clamp(min=1e-4)

    for _ in range(steps):
        opt.zero_grad()
        lg = op(D_all, O_all)
        loss_bce = F.binary_cross_entropy_with_logits(lg, y_sm, pos_weight=pos_w)
        lg_b = lg[ben_m]
        loss_var = lg_b.var(unbiased=False) + 0.1 * ((lg_b.mean() + 1.5) ** 2)
        D_aug = D_b + 0.35 * d_sd * torch.randn_like(D_b)
        O_aug = O_b + 0.35 * o_sd * torch.randn_like(O_b)
        loss_aug = F.binary_cross_entropy_with_logits(op(D_aug, O_aug), torch.full_like(lg_b, 0.05))
        (loss_bce + lam_var * loss_var + lam_aug * loss_aug).backward()
        opt.step()

    op.eval()
    return op
