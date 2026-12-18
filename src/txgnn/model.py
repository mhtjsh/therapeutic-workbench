"""TxGNN-style model in pure PyTorch (no DGL): relational GNN encoder + DistMult decoder + disease-similarity zero-shot module.
Reference: Huang et al., 'A foundation model for clinician-centered drug repurposing', Nature Medicine 2024."""
from __future__ import annotations
import torch, torch.nn as nn, torch.nn.functional as F

def prep(src, dst):
    """compact mean-aggregation structure for one relation."""
    uniq, inv = torch.unique(dst, return_inverse=True)
    cnt = torch.zeros(len(uniq), device=dst.device).index_add_(0, inv, torch.ones_like(inv, dtype=torch.float))
    return src, uniq, inv, 1.0 / cnt[inv]

class RGCN(nn.Module):
    def __init__(self, N, n_rel, dim=128, layers=2, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(N, dim); nn.init.normal_(self.emb.weight, std=0.1)
        self.W = nn.ParameterList([nn.Parameter(torch.randn(n_rel, dim, dim) * (dim ** -0.5)) for _ in range(layers)])
        self.self_lin = nn.ModuleList([nn.Linear(dim, dim) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.drop = nn.Dropout(dropout); self.layers = layers

    def forward(self, rel_struct):
        """rel_struct: list of (rel_idx, src, uniq_dst, inv, norm) over directed (incl. reverse) relations."""
        h = self.emb.weight
        for l in range(self.layers):
            out = self.self_lin[l](h)
            for r, src, uniq, inv, nrm in rel_struct:
                agg = torch.zeros(len(uniq), h.shape[1], device=h.device, dtype=h.dtype).index_add_(0, inv, h[src] * nrm[:, None])
                out = out.index_add(0, uniq, agg @ self.W[l][r])
            h = self.norm[l](F.relu(out)); h = self.drop(h) if self.training else h
        return h

class TxGNN(nn.Module):
    def __init__(self, N, n_rel_dir, n_rel_fwd, dim=128, layers=2, topk=10):
        super().__init__()
        self.enc = RGCN(N, n_rel_dir, dim, layers)
        self.rel_vec = nn.Parameter(torch.randn(n_rel_fwd, dim) * 0.1)      # DistMult relation diagonals (all forward relations)
        self.gate = nn.Linear(2, 1)                                         # zero-shot gate over [log(1+n_known_drugs), 1]
        nn.init.constant_(self.gate.bias, 0.0); self.topk = topk
        self.agg_lin = nn.Linear(dim, dim)

    def disease_repr(self, h, dis_idx, nbr_idx, nbr_w, n_known):
        """h'_d = h_d + g(n_known_d) * W Σ_j sim(d,j) h_j   (zero-shot module; g→1 for diseases with no known drugs)."""
        agg = (h[nbr_idx] * nbr_w[..., None]).sum(1)
        x = torch.stack([torch.log1p(n_known), torch.ones_like(n_known)], -1)
        g = torch.sigmoid(self.gate(x) * -1.0 + 1.0)         # high when few known drugs
        return h[dis_idx] + g * self.agg_lin(agg)

    def score(self, hd, hz, rel):
        return (hd * self.rel_vec[rel] * hz).sum(-1)
