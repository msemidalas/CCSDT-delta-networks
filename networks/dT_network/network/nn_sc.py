#!/usr/bin/env python3
"""Size-consistent networks for dT(cc-pVTZ) = E(CCSDT) - E(CCSD(T)).

  sc_dz : dT = sum_k b_k X_k + sum_A [(T)_A r1_A + E5_ST,A r2_A + M_A r3_A]     X = dT(DZ), M, T, F, T-Tdz, M-Mdz, F-Fdz (see Data)
  sc_t  : dT = b1 M + b2 T + b3 F + the same sum over atoms                      without any CCSDT or cc-pVDZ calculation
(M = MP2-CCSD, F = E5_ST = (T)-[T].) b_k are fixed numbers (robust linear fit on the training molecules) and every X_k adds up over
separate molecules. r_A sees only atom A, its surroundings within the 5 A cutoff (PaiNN, 2 passes) and its own shares of the CCSD(T)
calculation: (T)_A, E5_ST,A, MP2 and CCSD energy, |t1|^2, |t2|^2, charge, spin. No whole-molecule input. So dT(A..B) = dT(A) + dT(B)
for any weights, and dT(H2) = 0. Set dT = 0 for a whole molecule with <= 2 correlated electrons (formula: <= 0.02 kcal/mol for He, LiH, Li2). Shares: tsplit_26Dec, the localization-free columns.
Folds, sample weights and molecules are those of nn_dz.py, so the results can be compared one to one with final5_26Dec.

  python nn_sc.py check | fit | run --rep R --fold K | report"""
import argparse, os, re, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nn_dT as N, arch_search as A, nn_dz as Z
import torch, torch.nn as nn
from painn_block import PaiNNBackbone
K = N.KCAL; TOL = 1e-4                                                      # Eh, allowed difference of the summed split from CFOUR
CFG = {"sc_dz": dict(size=(32, 64), epochs=1000, wd=1e-2), "sc_t": dict(size=(32, 64), epochs=1000, wd=1e-2)}
NF = 9
H2 = -0.07995  # (M - Mdz) / M of the H2 molecule, 0.7414 A: M - Mdz enters as (M - Mdz) - H2 M, which is zero for H2
BAD = {"MET_0662_H2HeN": "CCSD(T) of the split is another solution"}
ZN = dict(zip(N.ELEMENTS, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 36]))
def core(z): return 0 if z <= 2 else 2 if z <= 10 else 10 if z <= 18 else 18 if z <= 20 else 28


class Data(Z.Data):
    """Z.Data restricted to molecules with a usable (T) split; fold = the fold of nn_dz.py for the full set."""
    def __init__(self, data_dir, dz_csv, split, pops, dev, alpha):
        super().__init__(data_dir, dz_csv, dev, alpha); Zt, _, owner = [t.cpu().numpy() for t in self.g[:3]]
        at = pd.read_csv(split); at = {n: g.sort_values("atom") for n, g in at.groupby("name")}
        po = {n: g.sort_values("atom") for n, g in pd.read_csv(pops).groupby("name")}
        self.F = np.zeros((len(Zt), NF)); self.TE = np.zeros((len(Zt), 3)); self.ok = np.ones(self.n, bool); self.miss = {}
        T0, E0 = self.d["dE_(T)"].fillna(0).values, self.d.E5_ST.fillna(0).values; first = np.searchsorted(owner, np.arange(self.n)); nat = np.bincount(owner, minlength=self.n)
        for k, n in enumerate(self.d.name):
            if n in BAD: self.ok[k] = False; self.miss[n] = BAD[n]; continue
            if T0[k] == 0: continue
            s = slice(first[k], first[k] + nat[k]); sy = [N.ELEMENTS[z] for z in Zt[s]]; a, p = at.get(n), po.get(n); why = None
            if a is None or a[["T_inv", "E5_ST_inv", "MP2_inv", "CCSD_inv", "t1sq", "t2sq"]].isna().any().any(): why = "no (T) split"
            elif p is None: why = "no atomic populations"
            elif list(a.el.str.capitalize()) != sy or list(p.el.str.capitalize()) != sy: why = "atoms differ"
            elif abs(a.T_inv.sum() - T0[k]) > TOL or abs(a.E5_ST_inv.sum() - E0[k]) > TOL: why = "(T) differs from CFOUR"
            else:
                pa, pb = p.pop_a.values, p.pop_b.values; q = np.array([ZN[x] - core(ZN[x]) for x in sy]) - pa - pb
                if abs(q.sum() - self.d.charge[k]) > 2e-3 or abs((pa - pb).sum() - self.d.mult[k] + 1) > 2e-3: why = "populations do not match charge and spin"
            if why: self.ok[k] = False; self.miss[n] = why; continue
            t, e, mp, cc = [a[c].values * K for c in ("T_inv", "E5_ST_inv", "MP2_inv", "CCSD_inv")]; ne = np.maximum(pa + pb, 0.05)
            rat = lambda x, y: np.where(np.abs(y) > 1e-4, x / np.where(np.abs(y) > 1e-4, y, 1), 0)
            self.TE[s] = np.c_[t, e, mp - cc]
            self.F[s] = np.c_[t, rat(e, t).clip(-1, 1), rat(t, cc).clip(-1, 1), rat(mp, cc).clip(-3, 3), cc / ne, a.t1sq.values / ne, a.t2sq.values / ne, q, pa - pb]
        self.first, self.nat, self.owner = first, nat, owner
        self.TE[:, 2] *= -np.expm1(-np.abs(self.F[:, 2]) / 0.005)                                   # M_A counts only where there are triples
        self.X = self.X.copy(); self.X[:, 5] -= H2 * self.X[:, 1]; self.X[:, 1] = np.bincount(owner, self.TE[:, 2], self.n)


class Net(nn.Module):
    def __init__(self, c, b, s):
        super().__init__(); F, H = c["size"]; self.painn = PaiNNBackbone(len(N.ELEMENTS), F, n_rad=20, rc=5.0, passes=2, n_mol_feat=NF)
        self.head = nn.Sequential(nn.Linear(F + NF, H), nn.SiLU(), nn.Linear(H, 3)); nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        t = lambda a: torch.as_tensor(np.array(a), dtype=torch.float32); self.register_buffer("b", t(b)); self.register_buffer("s", t(s))

    def forward(self, g, F, TE, X):
        Zt, pos, owner, ii, jj = g; r = self.head(torch.cat([self.painn(Zt, pos, ii, jj, F), F], 1))
        return (X @ self.b).index_add(0, owner, (TE * r * self.s).sum(1))


def train(m, D, tr, seed0, epochs=0, n_ens=5, states=None):
    c = CFG[m]; tr = np.asarray(tr); t = lambda a: torch.as_tensor(np.array(a), dtype=torch.float32, device=D.dev); ep = epochs or c["epochs"]
    if m == "sc_dz": b = Z.linfit(D.X[tr], D.y[tr], D.w[tr])
    else: b = np.zeros(7); b[[1, 2, 3]] = Z.linfit(D.X[tr][:, [1, 2, 3]], D.y[tr], D.w[tr])
    am = np.isin(D.owner, tr); mm, ms = D.F[am].mean(0), D.F[am].std(0) + 1e-8; F = t(np.clip((D.F - mm) / ms, -6, 6)); TE = t(D.TE); X = t(D.X)
    sc = float(np.std(D.y[tr] - D.X[tr] @ b) + 1e-6); s = sc / D.X[tr][:, [2, 3, 1]].std(0); y, w, trt = t(D.y), t(D.w[tr] / D.w[tr].mean()), torch.as_tensor(tr, device=D.dev); out = []
    for e in range(n_ens):
        torch.manual_seed(seed0 + e); net = Net(c, b, s).to(D.dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=c["wd"])
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=ep, pct_start=0.1)
        for _ in range(ep):
            opt.zero_grad(); err = (net(D.g, F, TE, X)[trt] - y[trt]) / sc; (w * nn.functional.huber_loss(err, 0 * err, reduction="none", delta=3.0)).mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sch.step()
        with torch.no_grad(): out.append(net(D.g, F, TE, X).cpu().numpy())
        if states is not None: states.append(dict(state={k: v.cpu() for k, v in net.state_dict().items()}, mean=mm, std=ms, b=b, s=s, cfg=c))
    return np.mean(out, 0)


def far_pairs(D, idx, n, seed):
    """Pairs A..B without edges between them; every input is the one of the separate molecules (they are all per atom)."""
    rng = np.random.default_rng(seed); a, b = rng.choice(idx, n), rng.choice(idx, n); Zt, pos, ow, ii, jj = [t.cpu().numpy() for t in D.g]
    at, o, I, J, off = [], [], [], [], 0; ef = np.searchsorted(ow[ii], np.arange(D.n + 1)) if (np.diff(ow[ii]) >= 0).all() else None
    for k, ab in enumerate(zip(a, b)):
        for m in ab:
            f, na = D.first[m], D.nat[m]; e = slice(ef[m], ef[m + 1]); at.append(np.arange(f, f + na)); o.append(np.full(na, k)); I.append(ii[e] - f + off); J.append(jj[e] - f + off); off += na
    at, o, I, J = map(np.concatenate, (at, o, I, J)); t = lambda v, y=torch.long: torch.as_tensor(np.array(v), dtype=y, device=D.dev)
    return a, b, at, [t(Zt[at]), t(pos[at], torch.float32), t(o), t(I), t(J)]


def evaluate(st, D, at=None, g=None, X=None):
    t = lambda a: torch.as_tensor(np.array(a), dtype=torch.float32, device=D.dev); at = slice(None) if at is None else at; out = []
    for s in st:
        net = Net(s["cfg"], s["b"], s["s"]).to(D.dev); net.load_state_dict(s["state"])
        with torch.no_grad(): out.append(net(D.g if g is None else g, t(np.clip((D.F[at] - s["mean"]) / s["std"], -6, 6)), t(D.TE[at]), t(D.X if X is None else X)).cpu().numpy())
    return np.mean(out, 0)


def additivity(st, D, idx, seed=1):
    a, b, at, g = far_pairs(D, idx, 500, seed); f = evaluate(st, D); return np.abs(evaluate(st, D, at, g, D.X[a] + D.X[b]) - f[a] - f[b]).max()


def save(o, p): o.to_csv(p + ".tmp", index=False); os.replace(p + ".tmp", p)


def run(a, D):
    tr, te = A.outer_folds(D, a.rep)[a.fold]; tr, te = tr[D.ok[tr]], te[D.ok[te]]; o = pd.DataFrame({"name": D.d.name.values[te], "y": D.y[te], "rep": a.rep, "fold": a.fold})
    for m in a.models.split(","):
        t0 = time.time(); st = []; o[m] = train(m, D, tr, 1000 * a.rep + 10 * a.fold, a.epochs, a.n_ens, st)[te]; e = np.abs(o[m] - o.y); s = D.scan[te]
        print(f"rep {a.rep} fold {a.fold} {m}: MAE molecules {e[~s].mean():.4f}, scans {e[s].mean():.4f}, far-apart pairs max {additivity(st, D, te):.1e}  {time.time() - t0:.0f} s", flush=True)
    save(o, os.path.join(a.out, f"{a.models.replace(',', '+')}_rep_{a.rep}_fold_{a.fold}.csv"))


def fit(a, D):
    for m in a.models.split(","):
        st = []; ix = np.where(D.ok)[0]; p = train(m, D, ix, 0, a.epochs, a.n_ens, st); f = os.path.join(a.out, m + "_final.pt")
        torch.save(dict(states=st, model=m, n_train=len(ix), features="nn_sc.py Data.F, Data.TE, Data.X"), f + ".tmp"); os.replace(f + ".tmp", f)
        print(f"{m}: trained on {len(ix)} molecules, MAE there {np.abs(p - D.y)[ix].mean():.4f}, far-apart pairs max {additivity(st, D, ix):.1e} kcal/mol; saved {f}", flush=True)


def report(a, D):
    P = {}
    for m in CFG:
        fs = sorted(f for f in os.listdir(a.out) if re.fullmatch(m + r"_rep_\d_fold_\d\.csv", f))
        if fs: R = pd.concat([pd.read_csv(os.path.join(a.out, f)) for f in fs]); P[m] = R.groupby("name")[m].mean(); print(f"{m}: {len(fs)} of 25 folds, {R.name.nunique()} molecules")
    P = pd.DataFrame(P); o = pd.read_csv(a.old).set_index("name"); P = P.join(o[["lin", "dz_painn", "dz_aim"]], how="left").dropna()
    if os.path.exists(a.old_noccsdt): P["noccsdt"] = P.index.map(pd.read_csv(a.old_noccsdt).set_index("name").nn)
    d = D.d.set_index("name").loc[P.index]; P.insert(0, "y", d.dT_kcal); P.to_csv(os.path.join(a.out, "oof_nn_sc.csv")); s = N.is_scan(P.index); u = (d.mult > 1).values
    print("\nmean / largest error, kcal/mol, molecules not trained on. lin, dz_painn, dz_aim, noccsdt: final5_26Dec")
    print(f"{'':16s}{'N':>5s}" + "".join(f"{m:>15s}" for m in P.columns[1:]))
    for k, i in {"molecules": ~s, "  closed shell": ~s & ~u, "  open shell": ~s & u, "  >= 8 atoms": ~s & (d.n_atoms >= 8).values, "  ions": ~s & (d.charge != 0).values, "all scans": s}.items():
        print(f"{k:16s}{i.sum():5d}" + "".join(f"{np.abs(P[m] - P.y)[i].mean():8.4f} /{np.abs(P[m] - P.y)[i].max():5.2f}" for m in P.columns[1:]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("cmd", choices=["check", "run", "fit", "report"])
    p.add_argument("--rep", type=int, default=0); p.add_argument("--fold", type=int, default=0); p.add_argument("--models", default="sc_dz,sc_t"); p.add_argument("--out", default="results")
    p.add_argument("--data", default="data"); p.add_argument("--dz", default="dT_ccpvdz_cfour.csv"); p.add_argument("--split", default="split/all_t_atoms.csv"); p.add_argument("--pops", default="split/all_pops.csv")
    p.add_argument("--old", default="old/oof_nn_dz.csv"); p.add_argument("--old_noccsdt", default="old/oof_noccsdt.csv"); p.add_argument("--n_ens", type=int, default=5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); p.add_argument("--threads", type=int, default=1); p.add_argument("--epochs", type=int, default=0, help="testing only")
    a = p.parse_args(); torch.set_num_threads(a.threads); os.makedirs(a.out, exist_ok=True); D = Data(a.data, a.dz, a.split, a.pops, a.device, 0.5)
    if a.cmd == "check":
        print(f"{D.n} molecules, {D.ok.sum()} with a usable (T) split"); [print("  left out:", n, w) for n, w in D.miss.items()]
        torch.manual_seed(0); st = []; train("sc_dz", D, np.arange(D.n)[D.ok][::20], 0, 3, 1, st); print(f"far-apart pairs, largest deviation from dT(A) + dT(B): {additivity(st, D, np.where(D.ok)[0]):.1e} kcal/mol"); sys.exit(int(D.ok.mean() < 0.98))
    globals()[a.cmd](a, D)
