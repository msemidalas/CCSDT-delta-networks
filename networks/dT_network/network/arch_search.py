#!/usr/bin/env python3
"""Architecture search for dT = E(CCSDT) - E(CCSD(T)) (kcal/mol) with output forms that are exact by construction.

Physics used (no if-statements in the model): for <= 2 correlated electrons CCSD is exact, so dT = 0, and the
perturbative triples (T) and E[5]ST = (T) - [T] are also exactly 0. Output forms built on them vanish there:
  T     : dT = (T) * tanh(g)                   g learned; |dT| < |(T)|
  TE5   : dT = (T) * tanh(g1) + E[5]ST * g2
  P2add : dT = a(MP2-CCSD) + b(T) + sum_atoms NN   (the current nn_dT.py form; NOT exact, reference only)

Search space: inputs (geometry only / geometry + intensive CC scalars / CC scalars only), output form,
head (per-atom values averaged [summed for P2add] vs one global head on pooled atom features), width, depth
(message passes), weight decay, epochs, ensemble size. Data: dataset_final.csv minus the 8 UHF-flagged (713).

Protocol (selection never sees the test folds)
  outer: GroupKFold(5, shuffle, seed 42+rep), groups = formula (sorted element list)
  inner: GroupKFold(4) inside each outer-training set -> inner MAE used for model selection
  `search` : every config, outer repeat 0: inner MAE per outer fold + outer-test predictions of the config
             retrained on the whole outer-training set (the latter are only scored, never used to select)
  `select` : per outer fold pick the smallest config within 1 SE of the best inner MAE -> honest nested-CV
             score; ranked table of all configs by mean inner MAE; writes best.json (same rule, all folds)
  `final`  : best config, 5 outer repeats (scores, per-subset, zero-dT species) + reference NN form
  `lc`     : learning curve for best config (fractions of the outer-training formulas)
  `loso`   : leave one GMTKN55 subset / W4-17 / element group out, best config vs P2 vs random-CV error
  `fit`    : production ensemble of the best config on all 713 molecules -> arch_best.pt

Usage (see run_arch_search.sh):  python arch_search.py search --task I --n_tasks N
"""
import argparse, itertools, json, os, re, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nn_dT as N
import torch, torch.nn as nn
from sklearn.model_selection import GroupKFold

KCAL = N.KCAL
OUT_DEFAULT = os.path.normpath(os.path.join(HERE, "..", "results", "arch"))
DATA_DEFAULT = os.path.normpath(os.path.join(HERE, "..", "..", "ccsdt_final_17Dec"))
OLD_CSV = os.path.join(HERE, "..", "data", "old_names.csv")      # known in the first training


# ------------------------------------------------------------------------------------------- configs
ROUND = 1
ALPHA = 0.0          # family weights n_family^-alpha (set by --alpha; 0 = unweighted, as 17 Dec)


def round2_configs():
    """Per-atom (T)-gated head: dT = (T) * sum_a w_a tanh(g_a), w = softmax over the molecule's atoms (attention),
    plus the plain mean-gated head and the round-1 linear model for reference."""
    grid = dict(inputs=["geo+cc", "geo"], out=["T"], head=["attn", "atomic"], size=[(16, 32), (32, 96)], passes=[1, 2],
                wd=[1e-4, 1e-2], epochs=[400, 1000], n_ens=[4])
    keys = list(grid); cfgs = [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
    cfgs += [dict(inputs="geo+cc", out="TE5", head="attn", size=(32, 96), passes=2, wd=1e-4, epochs=400, n_ens=4),
             dict(inputs="cc", out="T", head="global", size=(0, 0), passes=0, wd=1e-4, epochs=1000, n_ens=1),
             dict(inputs="cc", out="T", head="global", size=(16, 16), passes=1, wd=1e-4, epochs=1000, n_ens=4)]
    for i, c in enumerate(cfgs): c["id"] = i
    return cfgs


def round3_configs():
    """Round 3 (22 Dec, 1684-entry set). All outputs exact by construction ((T)-gated). Anchors = winners of rounds 1-2
    and the reference forms; new families:
      nqe   : AIMNet2-style neural charge/spin equilibration. Each pass predicts per-atom charge q_a and spin density
              s_a, rescaled so that sum q_a = molecular charge and sum s_a = number of unpaired electrons, and fed to the
              next pass (Anstine, Zubatyuk, Isayev, Chem. Sci. 2025).
      mole  : UMA-style mixture of linear experts (Wood et al. 2025): the first layer of every atom update and of the
              head is sum_k alpha_k W_k, alpha = softmax of a linear map of the molecule's global context
              (charge, unpaired electrons, CC scalars), so one network carries several 'experts' at the cost of one.
      painn : PaiNN equivariant backbone (scalar + vector features, Schuett et al. 2021) instead of the AIMNet2-type
              radial/angular backbone (painn_block.py)."""
    base = dict(inputs="geo+cc", wd=1e-2, n_ens=4)
    cfgs = [  # anchors
        dict(inputs="geo+cc", out="T", head="atomic", size=(16, 32), passes=2, wd=1e-2, epochs=400, n_ens=4, tag="r2_best_cfg22"),
        dict(inputs="geo+cc", out="T", head="attn", size=(32, 96), passes=2, wd=1e-2, epochs=1000, n_ens=4, tag="r2_cfg15"),
        dict(inputs="geo+cc", out="TE5", head="global", size=(16, 32), passes=2, wd=1e-4, epochs=400, n_ens=4, tag="r1_best_cfg57"),
        dict(inputs="geo+cc", out="T", head="atomic", size=(32, 96), passes=2, wd=1e-4, epochs=400, n_ens=4, tag="r1_cfg4"),
        dict(inputs="geo+cc", out="P2add", head="atomic", size=(32, 96), passes=2, wd=1e-4, epochs=400, n_ens=4, tag="ref_nn_not_exact"),
        dict(inputs="cc", out="T", head="global", size=(0, 0), passes=0, wd=1e-4, epochs=1000, n_ens=1, tag="linear_13par"),
    ]
    for head, out, size, passes, nqe, mole, ep in itertools.product(["atomic", "attn"], ["T", "TE5"], [(16, 32), (32, 96)],
                                                                   [2, 3], [0, 1], [0, 4], [400, 1000]):
        cfgs.append(dict(base, out=out, head=head, size=size, passes=passes, nqe=nqe, mole=mole, epochs=ep, backbone="aim"))
    for head, out, size, passes, mole, ep in itertools.product(["atomic", "attn"], ["T", "TE5"], [(16, 32), (32, 64), (64, 128)],
                                                              [2, 3], [0, 4], [400, 1000]):
        cfgs.append(dict(base, out=out, head=head, size=size, passes=passes, mole=mole, epochs=ep, backbone="painn"))
    for i, c in enumerate(cfgs): c["id"] = i
    return cfgs


def all_configs():
    if ROUND == 3: return round3_configs()
    if ROUND == 2: return round2_configs()
    grid = dict(inputs=["geo", "geo+cc", "cc"], out=["T", "TE5", "P2add"], head=["atomic", "global"],
                size=[(16, 32), (32, 96), (64, 128)], passes=[1, 2], wd=[1e-4, 1e-2], epochs=[400, 1000],
                n_ens=[1, 4])
    keys = list(grid)
    full = [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
    rng = np.random.default_rng(0)
    pick = [full[i] for i in rng.choice(len(full), 70, replace=False)]
    special = [  # always included
        dict(inputs="geo+cc", out="P2add", head="atomic", size=(32, 96), passes=2, wd=1e-4, epochs=400, n_ens=4),  # current NN
        dict(inputs="cc", out="T", head="global", size=(0, 0), passes=0, wd=1e-4, epochs=1000, n_ens=1),   # linear: (T)*tanh(w.z+b)
        dict(inputs="cc", out="TE5", head="global", size=(0, 0), passes=0, wd=1e-4, epochs=1000, n_ens=1),
        dict(inputs="cc", out="T", head="global", size=(16, 16), passes=1, wd=1e-4, epochs=1000, n_ens=4),
        dict(inputs="geo+cc", out="T", head="atomic", size=(32, 96), passes=2, wd=1e-4, epochs=400, n_ens=4),
        dict(inputs="geo+cc", out="TE5", head="atomic", size=(32, 96), passes=2, wd=1e-4, epochs=400, n_ens=4),
    ]
    cfgs, seen = [], set()
    for c in special + pick:
        if c["inputs"] == "cc":            # no geometry: head/passes describe the scalar MLP only
            c = dict(c, head="global")
        k = json.dumps(c, sort_keys=True)
        if k not in seen: seen.add(k); cfgs.append(c)
    for i, c in enumerate(cfgs): c["id"] = i
    return cfgs


# ------------------------------------------------------------------------------------------- data
class Data:
    def __init__(self, data_dir, device):
        d, Z, X, owner = N.load(data_dir, "full"); d["estimated"] = 0
        if os.environ.get("EST"):                                    # estimated cc-pVTZ labels, for training only
            q = os.path.join(data_dir, "data", "estimated_")
            d2, Z2, X2, o2 = N.load(data_dir, "full", csv=q + "dataset.csv", geo=q + "geometries.json"); d2["estimated"] = 1
            ok = ~d2.name.isin(set(d.name)).values; am = ok[o2]; re_ = np.cumsum(ok) - 1
            owner = np.r_[owner, re_[o2[am]] + len(d)]; Z = np.r_[Z, Z2[am]]; X = np.r_[X, X2[am]]
            d = pd.concat([d, d2[ok]], ignore_index=True)
        keep = ~d["name"].isin(N.FLAG_UHF).values
        idx = np.where(keep)[0]; remap = -np.ones(len(d), int); remap[idx] = np.arange(len(idx)); am = keep[owner]
        self.d = d[keep].reset_index(drop=True); Z, X, owner = Z[am], X[am], remap[owner[am]]
        self.est = self.d["estimated"].values.astype(bool)
        self.f = N.mol_features(self.d); self.y = self.d["dT_kcal"].values; self.n = len(self.d)
        self.T = self.f["T"].values * KCAL; self.E5 = self.f["E5ST"].values * KCAL; self.dMP2 = self.f["dMP2"].values * KCAL
        self.groups = self.d["formula"].apply(lambda s: "".join(sorted(N.elements(s)))).values
        self.fam = self.d["name"].map(N.fam).values
        self.nval = self.f["n_val_el"].values
        self.w = N.sample_weights(self.d, ALPHA); self.scan = N.is_scan(self.d.name)
        self.dev = device
        hp = dict(rc=5.0)
        self.g = N.graph(Z, X, owner, hp, device)                    # Z, pos, owner, ii, jj
        cnt = np.bincount(owner, minlength=self.n).astype(np.float32)
        self.inv_cnt = torch.as_tensor(1.0 / cnt, device=device)
        self.Tt = torch.as_tensor(self.T, dtype=torch.float32, device=device)
        self.E5t = torch.as_tensor(self.E5, dtype=torch.float32, device=device)
        self.Mraw = N.intensive(self.f, np.zeros(self.n))[:, 1:]       # drop P2_per_el (fold dependent)
        self.els = self.d["formula"].apply(lambda s: set(N.elements(s))).values
        self.Qt = torch.as_tensor(self.d["charge"].values, dtype=torch.float32, device=device)          # for NQE
        self.Ut = torch.as_tensor(self.d["mult"].values - 1.0, dtype=torch.float32, device=device)      # unpaired electrons


def outer_folds(D, rep):
    real, est = np.where(~D.est)[0], np.where(D.est)[0]; out = []
    for tr, te in GroupKFold(5, shuffle=True, random_state=42 + rep).split(real, groups=D.groups[real]):
        ok = ~np.isin(D.groups[est], D.groups[real[te]]); out.append((np.r_[real[tr], est[ok]], real[te]))
    return out


# ------------------------------------------------------------------------------------------- model
class MoLE(nn.Module):
    """Mixture of linear experts (UMA): y = sum_k alpha_k(ctx) (x W_k + b_k), alpha per molecule, broadcast to its atoms."""
    def __init__(self, din, dout, K, dctx):
        super().__init__()
        self.W = nn.Parameter(torch.randn(K, din, dout) / np.sqrt(din)); self.b = nn.Parameter(torch.zeros(K, dout))
        self.gate = nn.Linear(dctx, K)
        with torch.no_grad(): self.gate.weight.mul_(0.1)

    def forward(self, x, ctx_rows):
        al = torch.softmax(self.gate(ctx_rows), -1)                                   # rows x K
        return torch.einsum("rk,rd,kde->re", al, x, self.W) + al @ self.b


class Net(nn.Module):
    def __init__(self, c, n_mol_feat, n_rad=12, n_ang=6, rc=5.0, rca=3.5):
        super().__init__()
        self.c = c; F, H = c["size"]; self.geo = c["inputs"] != "cc"; self.cc = c["inputs"] != "geo"
        self.k = 2 if c["out"] == "TE5" else 1; m = n_mol_feat if self.cc else 0; self.m = m
        self.nqe = int(c.get("nqe", 0)); self.K = int(c.get("mole", 0)); self.bb = c.get("backbone", "aim")
        nh = self.k + (c.get("head") == "attn")
        if self.geo and self.bb == "painn":
            from painn_block import PaiNNBackbone
            self.painn = PaiNNBackbone(len(N.ELEMENTS), F, n_rad=20, rc=rc, passes=c["passes"], n_mol_feat=m)
            self.head = nn.Sequential(MoLE(F + m, H, self.K, m + 2) if self.K else nn.Linear(F + m, H), nn.SiLU(), nn.Linear(H, nh))
        elif self.geo and (self.nqe or self.K):                                # AIMNet2-type backbone with NQE and/or MoLE
            self.rc, self.rca, self.passes = rc, rca, c["passes"]
            self.emb = nn.Embedding(len(N.ELEMENTS), F)
            self.register_buffer("mu_r", torch.linspace(0.6, rc, n_rad)); self.eta_r = (n_rad / rc) ** 2
            self.register_buffer("mu_a", torch.linspace(0.6, rca, n_ang)); self.eta_a = (n_ang / rca) ** 2
            Fa = 8; din = F + n_rad * F + 2 * n_ang * Fa + m + 2 * self.nqe
            self.proj = nn.ModuleList([nn.Linear(F, Fa, bias=False) for _ in range(self.passes)])
            self.ln = nn.ModuleList([nn.LayerNorm(din) for _ in range(self.passes)])
            self.l1 = nn.ModuleList([MoLE(din, H, self.K, m + 2) if self.K else nn.Linear(din, H) for _ in range(self.passes)])
            self.l2 = nn.ModuleList([nn.Linear(H, F + 4 * self.nqe) for _ in range(self.passes)])   # + q, f_q, s, f_s
            self.head = nn.Sequential(MoLE(F + m, H, self.K, m + 2) if self.K else nn.Linear(F + m, H), nn.SiLU(), nn.Linear(H, nh))
            self.bb = "aim2"
        elif self.geo:
            self.rc, self.rca, self.passes = rc, rca, c["passes"]
            self.emb = nn.Embedding(len(N.ELEMENTS), F)
            self.register_buffer("mu_r", torch.linspace(0.6, rc, n_rad)); self.eta_r = (n_rad / rc) ** 2
            self.register_buffer("mu_a", torch.linspace(0.6, rca, n_ang)); self.eta_a = (n_ang / rca) ** 2
            Fa = 8; din = F + n_rad * F + 2 * n_ang * Fa + m
            self.proj = nn.ModuleList([nn.Linear(F, Fa, bias=False) for _ in range(self.passes)])
            self.ln = nn.ModuleList([nn.LayerNorm(din) for _ in range(self.passes)])
            self.upd = nn.ModuleList([nn.Sequential(nn.Linear(din, H), nn.SiLU(), nn.Linear(H, F)) for _ in range(self.passes)])
            self.head = nn.Sequential(nn.Linear(F + m, H), nn.SiLU(), nn.Linear(H, self.k + (c["head"] == "attn")))
        else:                                                                # scalar MLP, passes = hidden layers
            layers, d = [], m
            for _ in range(c["passes"]): layers += [nn.Linear(d, H), nn.SiLU()]; d = H
            self.head = nn.Sequential(*layers, nn.Linear(d, self.k))
        if c["out"] in ("T", "TE5"):                                         # start at the typical ratio dT/(T) ~ 0.05
            with torch.no_grad(): self.head[-1].bias[0].fill_(0.05); self.head[-1].weight.mul_(0.1)

    def ctx(self, D, M):
        g = torch.stack([D.Qt, D.Ut], 1)
        return torch.cat([g, M], 1) if self.cc else g

    def lin(self, layer, x, ctx_rows):
        return layer(x, ctx_rows) if isinstance(layer, MoLE) else layer(x)

    @staticmethod
    def equilibrate(raw, f, total, owner, n):
        """AIMNet2 NQE: shift per-atom values so that their molecular sum equals total, distributed by weights f > 0."""
        fs = raw.new_zeros(n).index_add_(0, owner, f)
        dq = (total - raw.new_zeros(n).index_add_(0, owner, raw)) / fs
        return raw + f * dq[owner]

    def atoms(self, D, M):
        if self.bb == "painn":
            Z, pos, owner, ii, jj = D.g
            Ma = M[owner] if self.cc else pos.new_zeros(len(Z), 0)
            return self.painn(Z, pos, ii, jj, Ma), Ma, owner
        if self.bb == "aim2": return self.atoms_aim2(D, M)
        Z, pos, owner, ii, jj = D.g
        a = self.emb(Z); rij = pos[jj] - pos[ii]; r = rij.norm(dim=1).clamp(min=1e-6); u = rij / r[:, None]
        gr = torch.exp(-self.eta_r * (r[:, None] - self.mu_r) ** 2) * N.cosine_cut(r, self.rc)[:, None]
        sa = r < self.rca; ia, ja, ra, ua = ii[sa], jj[sa], r[sa], u[sa]
        ga = torch.exp(-self.eta_a * (ra[:, None] - self.mu_a) ** 2) * N.cosine_cut(ra, self.rca)[:, None]
        Q = (ua[:, :, None] * ua[:, None, :] - torch.eye(3, device=u.device)[None] / 3).reshape(-1, 1, 1, 9)
        Ma = M[owner] if self.cc else a.new_zeros(len(Z), 0); nA = len(Z)
        for p in range(self.passes):
            rad = a.new_zeros(nA, gr.shape[1], a.shape[1]).index_add_(0, ii, gr[:, :, None] * a[jj][:, None, :])
            w = ga[:, :, None] * self.proj[p](a)[ja][:, None, :]
            v1 = a.new_zeros(nA, w.shape[1], w.shape[2], 3).index_add_(0, ia, w[..., None] * ua[:, None, None, :])
            v2 = a.new_zeros(nA, w.shape[1], w.shape[2], 9).index_add_(0, ia, w[..., None] * Q)
            h = torch.cat([a, rad.flatten(1), (v1 ** 2).sum(-1).flatten(1), (v2 ** 2).sum(-1).flatten(1), Ma], 1)
            a = a + self.upd[p](self.ln[p](h))
        return a, Ma, owner

    def atoms_aim2(self, D, M):
        Z, pos, owner, ii, jj = D.g
        a = self.emb(Z); rij = pos[jj] - pos[ii]; r = rij.norm(dim=1).clamp(min=1e-6); u = rij / r[:, None]
        gr = torch.exp(-self.eta_r * (r[:, None] - self.mu_r) ** 2) * N.cosine_cut(r, self.rc)[:, None]
        sa = r < self.rca; ia, ja, ra, ua = ii[sa], jj[sa], r[sa], u[sa]
        ga = torch.exp(-self.eta_a * (ra[:, None] - self.mu_a) ** 2) * N.cosine_cut(ra, self.rca)[:, None]
        Q = (ua[:, :, None] * ua[:, None, :] - torch.eye(3, device=u.device)[None] / 3).reshape(-1, 1, 1, 9)
        Ma = M[owner] if self.cc else a.new_zeros(len(Z), 0); nA = len(Z)
        cr = self.ctx(D, M)[owner]
        qs = a.new_zeros(nA, 2 * self.nqe)                                             # charges/spins, start at 0
        for p in range(self.passes):
            rad = a.new_zeros(nA, gr.shape[1], a.shape[1]).index_add_(0, ii, gr[:, :, None] * a[jj][:, None, :])
            w = ga[:, :, None] * self.proj[p](a)[ja][:, None, :]
            v1 = a.new_zeros(nA, w.shape[1], w.shape[2], 3).index_add_(0, ia, w[..., None] * ua[:, None, None, :])
            v2 = a.new_zeros(nA, w.shape[1], w.shape[2], 9).index_add_(0, ia, w[..., None] * Q)
            h = torch.cat([a, rad.flatten(1), (v1 ** 2).sum(-1).flatten(1), (v2 ** 2).sum(-1).flatten(1), Ma, qs], 1)
            o = self.l2[p](nn.functional.silu(self.lin(self.l1[p], self.ln[p](h), cr)))
            a = a + o[:, :a.shape[1]]
            if self.nqe:
                x = o[:, a.shape[1]:]; F_ = nn.functional.softplus
                q = self.equilibrate(x[:, 0], F_(x[:, 1]) + 1e-3, D.Qt, owner, D.n)
                s = self.equilibrate(x[:, 2], F_(x[:, 3]) + 1e-3, D.Ut, owner, D.n)
                qs = torch.stack([q, s], 1)
        return a, Ma, owner

    def headf(self, x, D, M, owner):
        """Head MLP with optional MoLE first layer (context per row)."""
        if self.K:
            cr = self.ctx(D, M)[owner] if owner is not None else self.ctx(D, M)
            return self.head[2](self.head[1](self.head[0](x, cr)))
        return self.head(x)

    def raw(self, D, M):
        """Molecular head outputs (n_mol x k)."""
        if not self.geo: return self.head(M)
        a, Ma, owner = self.atoms(D, M)
        if self.c["head"] == "attn":                                         # bounded per-atom gates, attention weights
            o = self.headf(torch.cat([a, Ma], 1), D, M, owner); sc = o[:, -1]
            mx = sc.new_full((D.n,), -1e9).index_reduce_(0, owner, sc, "amax", include_self=True)
            e = torch.exp(sc - mx[owner]); w = e / e.new_zeros(D.n).index_add_(0, owner, e)[owner]
            gates = torch.cat([torch.tanh(o[:, :1]), o[:, 1:self.k]], 1)
            return o.new_zeros(D.n, self.k).index_add_(0, owner, w[:, None] * gates)
        if self.c["head"] == "atomic":
            o = self.headf(torch.cat([a, Ma], 1), D, M, owner)
            s = a.new_zeros(D.n, self.k).index_add_(0, owner, o)
            return s if self.c["out"] == "P2add" else s * D.inv_cnt[:, None]    # additive: sum; factors: mean
        pooled = a.new_zeros(D.n, a.shape[1]).index_add_(0, owner, a) * D.inv_cnt[:, None]
        return self.headf(torch.cat([pooled, M], 1) if self.cc else pooled, D, M, None)

    def forward(self, D, M, p2):
        r = self.raw(D, M)
        g0 = r[:, 0] if (self.geo and self.c["head"] == "attn") else torch.tanh(r[:, 0])   # attn gates already bounded
        if self.c["out"] == "T": return D.Tt * g0
        if self.c["out"] == "TE5": return D.Tt * g0 + D.E5t * r[:, 1]
        return p2 + r[:, 0]


def n_params(c, D):
    return sum(p.numel() for p in Net(c, D.Mraw.shape[1]).parameters())


def train_predict(c, D, tr, seed0=0):
    """Train c['n_ens'] networks on molecules tr; return ensemble-mean prediction for all molecules (kcal/mol)."""
    tr = np.asarray(tr)
    A = np.c_[D.dMP2, D.T]
    if D.w is None: coef = np.linalg.lstsq(A[tr], D.y[tr], rcond=None)[0]
    else: s = np.sqrt(D.w[tr]); coef = np.linalg.lstsq(A[tr] * s[:, None], D.y[tr] * s, rcond=None)[0]
    p2 = A @ coef
    wt = None if D.w is None else torch.as_tensor(D.w[tr] / D.w[tr].mean(), dtype=torch.float32, device=D.dev)
    M = D.Mraw; mm, ms = M[tr].mean(0), M[tr].std(0) + 1e-8; M = np.clip((M - mm) / ms, -6, 6)
    Mt = torch.as_tensor(M, dtype=torch.float32, device=D.dev); p2t = torch.as_tensor(p2, dtype=torch.float32, device=D.dev)
    yt = torch.as_tensor(D.y, dtype=torch.float32, device=D.dev); trt = torch.as_tensor(tr, device=D.dev)
    sc = float(np.std(D.y[tr] - (p2[tr] if c["out"] == "P2add" else 0)) + 1e-6)
    preds = []
    for e in range(c["n_ens"]):
        torch.manual_seed(seed0 + e)
        net = Net(c, M.shape[1]).to(D.dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=c["wd"])
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=c["epochs"], pct_start=0.1)
        for ep in range(c["epochs"]):
            net.train(); opt.zero_grad()
            err = (net(D, Mt, p2t)[trt] - yt[trt]) / sc
            loss = (err ** 2).mean() if wt is None else (wt * err ** 2).mean(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sch.step()
        net.eval()
        with torch.no_grad(): preds.append(net(D, Mt, p2t).cpu().numpy())
    return np.mean(preds, 0), p2


# ------------------------------------------------------------------------------------------- commands
def cmd_search(a, D):
    cfgs = all_configs(); mine = cfgs[a.task::a.n_tasks]
    os.makedirs(os.path.join(a.out, "search"), exist_ok=True)
    of = outer_folds(D, 0)
    for c in mine:
        path = os.path.join(a.out, "search", f"cfg_{c['id']:03d}.csv")
        if os.path.exists(path): continue
        t0 = time.time(); rows = []
        for k, (tr, te) in enumerate(of):
            inner = list(GroupKFold(4).split(tr, groups=D.groups[tr]))
            maes = []
            for j, (itr, iva) in enumerate(inner):
                p, _ = train_predict(c, D, tr[itr], seed0=100 * k + 10 * j)
                wv = np.ones(len(iva)) if D.w is None else D.w[tr[iva]]           # family-weighted when --alpha > 0
                maes.append(np.average(np.abs(p[tr[iva]] - D.y[tr[iva]]), weights=wv))
            p, _ = train_predict(c, D, tr, seed0=100 * k + 50)
            for i in te: rows.append(dict(cfg=c["id"], fold=k, name=D.d.name[i], pred=p[i], y=D.y[i],
                                          inner_mae=np.mean(maes), inner_se=np.std(maes) / np.sqrt(len(maes))))
            print(f"cfg {c['id']} fold {k} inner {np.mean(maes):.4f} outer {np.abs(p[te]-D.y[te]).mean():.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(path, index=False)


def pick(table):
    """Smallest model within 1 SE of the best inner MAE. table: cfg, inner_mae, inner_se, params."""
    b = table.loc[table.inner_mae.idxmin()]
    ok = table[table.inner_mae <= b.inner_mae + b.inner_se]
    return int(ok.sort_values(["params", "inner_mae"]).iloc[0].cfg)


def zero_mask(D): return D.nval <= 2                                   # for reporting only

def metrics(e):
    e = np.asarray(e, float); e = e[~np.isnan(e)]
    if len(e) == 0: return dict(N=0, MAE=np.nan, RMSE=np.nan, MAX=np.nan)       # empty subset (e.g. ISOC7 absent)
    return dict(N=len(e), MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()), MAX=np.abs(e).max())


def cmd_select(a, D):
    cfgs = {c["id"]: c for c in all_configs()}
    fs = sorted(os.listdir(os.path.join(a.out, "search")))
    R = pd.concat([pd.read_csv(os.path.join(a.out, "search", f)) for f in fs])
    R["err"] = R.pred - R.y
    zero = set(D.d.name[zero_mask(D)])
    params = {i: n_params(c, D) for i, c in cfgs.items() if i in set(R.cfg)}
    per_fold = R.groupby(["cfg", "fold"]).agg(inner_mae=("inner_mae", "first"), inner_se=("inner_se", "first")).reset_index()
    per_fold["params"] = per_fold.cfg.map(params)
    # nested: choose per outer fold on inner data only
    chosen = {k: pick(g) for k, g in per_fold.groupby("fold")}
    nested = pd.concat([R[(R.fold == k) & (R.cfg == c)] for k, c in chosen.items()])
    # ranked table of configs (ranked by inner MAE, outer shown for information)
    rows = []
    for cid, g in R.groupby("cfg"):
        c = cfgs[cid]; z = g[g.name.isin(zero)]
        pf = per_fold[per_fold.cfg == cid]
        rows.append(dict(cfg=cid, inputs=c["inputs"], out=c["out"], head=c["head"], F_H="x".join(map(str, c["size"])),
                         passes=c["passes"], wd=c["wd"], epochs=c["epochs"], n_ens=c["n_ens"], params=params[cid],
                         inner_mae=pf.inner_mae.mean(), inner_se=np.sqrt((pf.inner_se ** 2).mean() / len(pf)),
                         outer_mae=g.err.abs().mean(), outer_rmse=np.sqrt((g.err ** 2).mean()),
                         outer_max=g.err.abs().max(), zero_mae=z.err.abs().mean(), zero_max=z.err.abs().max(),
                         n_folds=g.fold.nunique()))
    T = pd.DataFrame(rows).sort_values("inner_mae").reset_index(drop=True)
    T = T[T.n_folds == 5]
    best = pick(T); T["selected"] = T.cfg == best
    T.to_csv(os.path.join(a.out, "search_ranked.csv"), index=False)
    json.dump(cfgs[best], open(os.path.join(a.out, "best.json"), "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(f"{len(T)} configs complete. Ranked by inner-CV MAE (selection data); outer = held-out folds, information only")
    print(T.head(25).round(4).to_string(index=False))
    e = nested.err.values; zn = nested[nested.name.isin(zero)].err
    print(f"\nNested CV (config chosen per outer fold from inner CV only): MAE {np.abs(e).mean():.4f} "
          f"RMSE {np.sqrt((e**2).mean()):.4f} MAX {np.abs(e).max():.3f}  zero-dT species max |err| {zn.abs().max():.2e}")
    print("configs chosen per fold:", chosen, "  overall selected:", best, cfgs[best])
    json.dump(dict(nested_mae=float(np.abs(e).mean()), nested_rmse=float(np.sqrt((e ** 2).mean())), chosen=chosen, best=best),
              open(os.path.join(a.out, "nested.json"), "w"), indent=1)


def best_cfg(a):
    return json.load(open(os.path.join(a.out, "best.json")))


def subsets(D):
    nm = D.d.name.values
    old = set(pd.read_csv(OLD_CSV)["name"]) if os.path.exists(OLD_CSV) else set()
    s = {"all": np.ones(D.n, bool), "all excl. scans": ~D.scan, "DIAT scans": D.scan,
         "known in the first training": D.d.name.isin(old).values, "new molecules excl. scans": ~D.d.name.isin(old).values & ~D.scan,
         "W4-17": D.fam == "W4-17", "GMTKN55": (D.fam != "W4-17") & (D.fam != "ISOC7") & ~D.scan, "ISOC7": D.fam == "ISOC7",
         "open-shell": D.d.mult.values > 1, "zero-dT species (<=2 corr. el.)": zero_mask(D),
         "BH76 halogen TS": np.array([bool(re.search(r"BH76_.*(CL|F).*TS$", x)) for x in nm]),
         "G21IP cations": np.array(["G21IP" in x and c > 0 for x, c in zip(nm, D.d.charge.values)])}
    for fm in ["ALK8", "ALKBDE10", "AHB21", "BH76", "G21IP", "G21EA"]: s[fm] = D.fam == fm
    return s


def cmd_final(a, D):
    c = best_cfg(a); ref = dict(inputs="geo+cc", out="P2add", head="atomic", size=(32, 96), passes=2, wd=1e-4, epochs=400, n_ens=5)
    if a.epochs_override: ref = dict(ref, epochs=a.epochs_override, n_ens=1)
    path = os.path.join(a.out, f"final_rep_{a.rep}.csv")
    rows = pd.DataFrame({"name": D.d.name, "y": D.y, "rep": a.rep})
    models = [("best", dict(c, n_ens=max(c["n_ens"], 5) if not a.epochs_override else 1)), ("ref_nn", ref)]
    for pth in (a.compare or []):                                       # e.g. results/arch2/best.json (current production)
        cc = json.load(open(pth)); lab = "cmp_" + os.path.basename(os.path.dirname(os.path.abspath(pth)))
        models.append((lab, dict(cc, n_ens=max(cc["n_ens"], 5) if not a.epochs_override else 1)))
    for lab, cc in models:
        p = np.full(D.n, np.nan); p2o = p.copy()
        for k, (tr, te) in enumerate(outer_folds(D, a.rep)):
            pk, p2 = train_predict(cc, D, tr, seed0=1000 * a.rep + 10 * k); p[te] = pk[te]; p2o[te] = p2[te]
            print(f"{lab} rep {a.rep} fold {k} MAE {np.abs(pk[te]-D.y[te]).mean():.4f}", flush=True)
        rows[lab] = p; rows["P2"] = p2o
    rows[~D.est].to_csv(path, index=False)


def cmd_lc(a, D):
    c = best_cfg(a); rows = []
    for rep in range(3):
        for k, (tr, te) in enumerate(outer_folds(D, rep)):
            ug = np.unique(D.groups[tr]); rng = np.random.default_rng(rep * 10 + k)
            for frac in [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]:
                gs = set(rng.permutation(ug)[:max(2, int(round(frac * len(ug))))])
                sub = tr[np.isin(D.groups[tr], list(gs))]
                p, p2 = train_predict(c, D, sub, seed0=rep * 100 + k)
                e = p[te] - D.y[te]; e2 = p2[te] - D.y[te]
                rows.append(dict(rep=rep, fold=k, frac=frac, n_train=len(sub), mae=np.abs(e).mean(), rmse=np.sqrt((e ** 2).mean()),
                                 p2_mae=np.abs(e2).mean()))
                print(rows[-1], flush=True)
    L = pd.DataFrame(rows); L.to_csv(os.path.join(a.out, "learning_curve_raw.csv"), index=False)
    S = L.groupby("frac").agg(n_train=("n_train", "mean"), mae=("mae", "mean"), mae_sd=("mae", "std"), rmse=("rmse", "mean"),
                              p2_mae=("p2_mae", "mean")).reset_index()
    S.to_csv(os.path.join(a.out, "learning_curve.csv"), index=False); print(S.round(4).to_string(index=False))


def cmd_loso(a, D):
    c = best_cfg(a)
    blocks = {f"subset:{f}": D.fam == f for f in sorted(set(D.fam))}
    for lab, els in {"alkali/alkaline-earth": {"Li", "Na", "K", "Be", "Mg", "Ca"}, "3rd-row p (Al-Cl)": {"Al", "Si", "P", "S", "Cl"},
                     "noble gas": {"Ne", "Ar", "Kr"}, "boron": {"B"}, "fluorine": {"F"}}.items():
        blocks[f"elements:{lab}"] = np.array([len(s & els) > 0 for s in D.els])
    rows = []
    for lab, m in blocks.items():
        te = np.where(m)[0]; tr = np.where(~m)[0]
        if len(te) < 3 or len(tr) < 50: continue
        p, p2 = train_predict(c, D, tr, seed0=7)
        e = p[te] - D.y[te]; e2 = p2[te] - D.y[te]
        rows.append(dict(block=lab, n_test=len(te), mae=np.abs(e).mean(), rmse=np.sqrt((e ** 2).mean()), max=np.abs(e).max(),
                         p2_mae=np.abs(e2).mean(), zero_max=np.abs(e[zero_mask(D)[te]]).max() if zero_mask(D)[te].any() else np.nan))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "loso_raw.csv"), index=False)


def cmd_report(a, D):
    out = []
    fs = sorted(x for x in os.listdir(a.out) if x.startswith("final_rep_"))
    if fs:
        F = pd.concat([pd.read_csv(os.path.join(a.out, x)) for x in fs]).groupby("name", sort=False).mean(numeric_only=True)
        F = F.reindex(D.d.name)
        rows = []
        for lab, m in subsets(D).items():
            for col in ["best"] + sorted(c for c in F.columns if c.startswith("cmp_")) + ["ref_nn", "P2"]:
                rows.append(dict(set=lab, model=col, **metrics((F[col] - F["y"]).values[m])))
        S = pd.DataFrame(rows); S.to_csv(os.path.join(a.out, "final_scores.csv"), index=False)
        print(f"Final CV ({len(fs)} repeats), best = {best_cfg(a)}"); print(S.round(4).to_string(index=False))
        rand_err = (F["best"] - F["y"]).abs().values
    if os.path.exists(os.path.join(a.out, "loso_raw.csv")):
        L = pd.read_csv(os.path.join(a.out, "loso_raw.csv"))
        if fs:
            L["random_cv_mae"] = [rand_err[(D.fam == b.split(":", 1)[1]) if b.startswith("subset:") else
                                           np.array([len(s & {"alkali/alkaline-earth": {"Li", "Na", "K", "Be", "Mg", "Ca"},
                                                              "3rd-row p (Al-Cl)": {"Al", "Si", "P", "S", "Cl"},
                                                              "noble gas": {"Ne", "Ar", "Kr"}, "boron": {"B"}, "fluorine": {"F"}}[b.split(":", 1)[1]]) > 0
                                                     for s in D.els])].mean() for b in L.block]
            L["ratio_vs_random"] = L.mae / L.random_cv_mae
        L.to_csv(os.path.join(a.out, "loso.csv"), index=False); print("\nLeave-block-out"); print(L.round(4).to_string(index=False))
    if os.path.exists(os.path.join(a.out, "learning_curve.csv")):
        print("\nLearning curve"); print(pd.read_csv(os.path.join(a.out, "learning_curve.csv")).round(4).to_string(index=False))


def cmd_fit(a, D):
    c = dict(best_cfg(a)); c["n_ens"] = max(c["n_ens"], 5) if not a.epochs_override else 1; tr = np.arange(D.n)
    A = np.c_[D.dMP2, D.T]
    if D.w is None: coef = np.linalg.lstsq(A, D.y, rcond=None)[0]
    else: s = np.sqrt(D.w); coef = np.linalg.lstsq(A * s[:, None], D.y * s, rcond=None)[0]
    wt = None if D.w is None else torch.as_tensor(D.w, dtype=torch.float32, device=D.dev)
    M = D.Mraw; mm, ms = M.mean(0), M.std(0) + 1e-8
    states = []
    Mt = torch.as_tensor(np.clip((M - mm) / ms, -6, 6), dtype=torch.float32, device=D.dev)
    p2t = torch.as_tensor(A @ coef, dtype=torch.float32, device=D.dev); yt = torch.as_tensor(D.y, dtype=torch.float32, device=D.dev)
    sc = float(np.std(D.y - (A @ coef if c["out"] == "P2add" else 0)))
    for e in range(c["n_ens"]):
        torch.manual_seed(e); net = Net(c, M.shape[1]).to(D.dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=c["wd"])
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=c["epochs"], pct_start=0.1)
        for ep in range(c["epochs"]):
            opt.zero_grad(); e2 = ((net(D, Mt, p2t) - yt) / sc) ** 2
            loss = e2.mean() if wt is None else (wt * e2).mean(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sch.step()
        states.append({k: v.cpu() for k, v in net.state_dict().items()})
    torch.save(dict(cfg=c, p2_coef=coef, M_mean=mm, M_std=ms, states=states, n_train=D.n, excluded=N.FLAG_UHF, alpha=ALPHA,
                    feature_note="M = nn_dT.intensive(features)[:, 1:]"), os.path.join(a.out, "arch_best.pt"))
    print("saved", os.path.join(a.out, "arch_best.pt"), c)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "search", "select", "final", "lc", "loso", "report", "fit"])
    ap.add_argument("--task", type=int, default=0); ap.add_argument("--n_tasks", type=int, default=1)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--round", type=int, default=1, help="2 = attention-gated (T) family (results/arch2); 3 = NQE/MoLE/PaiNN families (results/arch3)")
    ap.add_argument("--compare", nargs="*", default=None, help="final: also score these config json files (e.g. results/arch2/best.json)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--epochs_override", type=int, default=0, help="testing only")
    ap.add_argument("--data", default=DATA_DEFAULT); ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--alpha", type=float, default=0.0, help="family weights n_family^-alpha (0 = unweighted, as 17 Dec)")
    a = ap.parse_args(); ROUND = a.round; ALPHA = a.alpha
    if a.round in (2, 3) and a.out == OUT_DEFAULT: a.out = OUT_DEFAULT + str(a.round)
    torch.set_num_threads(a.threads); os.makedirs(a.out, exist_ok=True)
    if a.cmd == "list":
        for c in all_configs(): print(c)
        sys.exit()
    if a.epochs_override:
        _ac = all_configs
        all_configs = lambda: [dict(c, epochs=a.epochs_override, n_ens=1) for c in _ac()]
        _bc = best_cfg
        best_cfg = lambda a_: dict(_bc(a_), epochs=a.epochs_override, n_ens=1)
    D = Data(a.data, a.device)
    globals()[f"cmd_{a.cmd}"](a, D)
