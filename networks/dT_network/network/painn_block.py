"""PaiNN-style equivariant message-passing backbone (Schuett, Unke, Gastegger, ICML 2021) in plain PyTorch.

Scalar features s (n_atoms x F) and vector features v (n_atoms x 3 x F). Each pass is a message block
(continuous filter on a sine radial basis with cosine cutoff, mixing scalars, vectors and edge directions)
followed by an update block (U, V linear maps on vectors; a_ss, a_vv, a_sv gates). Molecular scalars
(e.g. charge, spin, CC diagnostics) condition the initial scalars through a linear projection, as charge/spin
embeddings do in AIMNet2 and UMA. Only index_add_ is used for aggregation. Output: final invariant scalars s.
"""
import math
import torch
import torch.nn as nn


class _Message(nn.Module):
    def __init__(self, F, n_rad):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(F, F), nn.SiLU(), nn.Linear(F, 3 * F))
        self.W = nn.Linear(n_rad, 3 * F)

    def forward(self, s, v, ii, jj, rbf, fcut, u):
        x = self.phi(s)[jj] * (self.W(rbf) * fcut[:, None])              # E x 3F
        a, b, c = x.chunk(3, dim=1)
        ds = s.new_zeros(s.shape).index_add_(0, ii, b)
        dv_e = a[:, None, :] * v[jj] + c[:, None, :] * u[:, :, None]       # E x 3 x F
        dv = v.new_zeros(v.shape).index_add_(0, ii, dv_e)
        return s + ds, v + dv


class _Update(nn.Module):
    def __init__(self, F):
        super().__init__()
        self.U = nn.Linear(F, F, bias=False)
        self.V = nn.Linear(F, F, bias=False)
        self.mlp = nn.Sequential(nn.Linear(2 * F, F), nn.SiLU(), nn.Linear(F, 3 * F))

    def forward(self, s, v):
        Uv, Vv = self.U(v), self.V(v)                                      # N x 3 x F
        nV = torch.sqrt((Vv ** 2).sum(1) + 1e-8)
        a = self.mlp(torch.cat([s, nV], 1))
        a_vv, a_sv, a_ss = a.chunk(3, dim=1)
        dv = a_vv[:, None, :] * Uv
        ds = a_ss + a_sv * (Uv * Vv).sum(1)
        return s + ds, v + dv


class PaiNNBackbone(nn.Module):
    def __init__(self, n_elements, F, n_rad=20, rc=5.0, passes=3, n_mol_feat=0):
        super().__init__()
        self.F, self.rc = F, rc
        self.emb = nn.Embedding(n_elements, F)
        self.cond = nn.Linear(n_mol_feat, F) if n_mol_feat > 0 else None
        self.register_buffer("n", torch.arange(1, n_rad + 1, dtype=torch.float32))
        self.msg = nn.ModuleList([_Message(F, n_rad) for _ in range(passes)])
        self.upd = nn.ModuleList([_Update(F) for _ in range(passes)])
        self.ln = nn.ModuleList([nn.LayerNorm(F) for _ in range(passes)])

    def forward(self, Z, pos, ii, jj, Ma):
        s = self.emb(Z)
        if self.cond is not None: s = s + self.cond(Ma)
        v = s.new_zeros(s.shape[0], 3, self.F)
        rij = pos[jj] - pos[ii]
        r = rij.norm(dim=1).clamp(min=1e-6)
        u = rij / r[:, None]
        rbf = torch.sin(self.n * math.pi * r[:, None] / self.rc) / r[:, None]
        fcut = 0.5 * (torch.cos(math.pi * r / self.rc) + 1) * (r < self.rc)
        for m, up, ln in zip(self.msg, self.upd, self.ln):
            s, v = m(s, v, ii, jj, rbf, fcut, u)
            s, v = up(s, v)
            s = ln(s)
        return s
