#!/usr/bin/env python3
"""Neural networks for dT(cc-pVTZ) that start from CCSDT/cc-pVDZ.

  dT(TZ) = sum_k X_k * (b_k + r_k)       X = dT(DZ), M, T, F, T-Tdz, M-Mdz, F-Fdz   (M = MP2-CCSD, T = (T), F = (T)-[T])
b_k: robust linear fit inside every training fold. r_k: network output (mean over the atoms), 0 at the start, so the network
learns only how the coefficients depend on the molecule. All X_k are 0 for <= 2 correlated electrons, so dT = 0 there.
Models, all on the same folds as arch_search.py (5 x 5, a formula is never in both training and test set):
  lin      the linear fit alone
  dz_aim   coefficients from the round-2 backbone (AIMNet2 type)      dz_painn  from PaiNN      dz_mlp  no geometry
  old_nn   the round-2 network, dT = (T) tanh(g), without any cc-pVDZ information
  python nn_dz.py run --rep 0 --fold 0 | report | fit        (see run_nndz_pbs.sh)"""
import argparse, os, re, sys, time, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nn_dT as N, arch_search as A
import torch, torch.nn as nn
K = N.KCAL
# old cc-pVTZ values that belong to a wrong SCF state: left out for as long as dataset_final.csv still has them
OLD = {"GMTKN55_ALKBDE10_LIO": -0.259731, "GMTKN55_ALKBDE10_NAO": -0.264160, "GMTKN55_BH76_HN2TS": -0.202, "GMTKN55_BH76_RKT11": -0.509,
       "GMTKN55_BH76_RKT14": -0.255, "GMTKN55_BH76_RKT15": -3.124164, "GMTKN55_RC21_8P1": -0.401, "GMTKN55_RC21_9P1": -0.436, "W4-17_t-hooo": -1.811531}
NEVER = {"W4-17_cloo": "wrong SCF state in cc-pVTZ", "GMTKN55_ALKBDE10_CAO": "cc-pVDZ SCF energy not understood"}
geo = dict(inputs="geo+cc", head="atomic", passes=2, wd=1e-2, epochs=400, n_ens=4)
CFG = {"dz_aim": dict(geo, out="DZ", size=(16, 32)), "dz_painn": dict(geo, out="DZ", size=(32, 64), backbone="painn"),
       "dz_mlp": dict(inputs="cc", head="global", passes=2, wd=1e-2, epochs=1000, n_ens=4, out="DZ", size=(32, 32)),
       "old_nn": dict(geo, out="T", size=(16, 32))}


class Data:
    def __init__(self, data_dir, dz_csv, dev, alpha):
        d, Z, X, owner = N.load(data_dir, "full"); z = pd.read_csv(dz_csv).drop_duplicates("name").set_index("name"); why = {}
        for n, y in zip(d.name, d.dT_kcal):
            if n not in z.index: why[n] = "no cc-pVDZ result"
            elif n in NEVER: why[n] = NEVER[n]
            elif n in OLD and abs(y - OLD[n]) < 1e-3: why[n] = "cc-pVTZ value not repaired in dataset_final.csv"
            elif z.scf_minus_pyscf[n] > 0.02 or "different SCF" in str(z.flag[n]): why[n] = "wrong SCF state in cc-pVDZ"
        self.why = why; keep = ~d.name.isin(why).values; idx = np.where(keep)[0]; re_ = -np.ones(len(d), int); re_[idx] = np.arange(len(idx)); am = keep[owner]
        self.d = d = d[keep].reset_index(drop=True); Z, X, owner = Z[am], X[am], re_[owner[am]]; z = z.loc[d.name]; self.n = len(d); self.dev = dev; self.est = np.zeros(self.n, bool)
        f = N.mol_features(d); self.y = d.dT_kcal.values
        T, F, M = f["T"].values * K, f["E5ST"].values * K, f["dMP2"].values * K
        Td, Fd, Md = z["dE_(T)"].values * K, (z["dE_(T)"] - z["dE_[T]"]).values * K, (z.E_corr_mp2 - z.E_corr_ccsd).values * K
        self.X = np.c_[z.dT_dz_kcal.values, M, T, F, T - Td, M - Md, F - Fd]; ne = f.n_val_el.clip(lower=1).values[:, None]
        rat = np.where(np.abs(T) > 1e-6, 1 / np.where(np.abs(T) > 1e-6, T, 1), 0)
        self.Mold = N.intensive(f, np.zeros(self.n))[:, 1:]
        self.Mdz = np.c_[self.Mold, self.X[:, [0, 4, 5, 6]] / ne, self.X[:, 0] * rat, Td * rat]
        self.groups = d.formula.apply(lambda s: "".join(sorted(N.elements(s)))).values
        w = N.sample_weights(d, alpha); self.w = np.ones(self.n) if w is None else w; self.scan = N.is_scan(d.name)
        t = lambda a: torch.as_tensor(np.array(a), dtype=torch.float32, device=dev)
        self.g = N.graph(Z, X, owner, dict(rc=5.0), dev); self.inv_cnt = t(1.0 / np.bincount(owner, minlength=self.n)); self.Tt = t(T); self.E5t = t(F)
        self.Qt = t(d.charge.values); self.Ut = t(d.mult.values - 1.0)


class Net(A.Net):
    """A.Net with 7 outputs r_k; the last layer starts at 0."""
    def __init__(self, c, m, b, s):
        super().__init__(dict(c, out="TE5"), m); self.k = len(b); L = self.head[-1]
        self.head[-1] = nn.Linear(L.in_features, self.k); nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("b", torch.as_tensor(b, dtype=torch.float32)); self.register_buffer("s", torch.as_tensor(s, dtype=torch.float32))

    def forward(self, D, M, X): return (X * (self.b + self.s * self.raw(D, M))).sum(1)


def linfit(X, y, w):
    h0 = np.sqrt(w); h = h0
    for _ in range(50):
        b = np.linalg.lstsq(X * h[:, None], y * h, rcond=None)[0]; r = np.abs(y - X @ b); h = h0 * np.sqrt(np.minimum(1, .3 / np.maximum(r, 1e-9)))
    return b


def train(c, D, tr, seed0, epochs=0, states=None):
    """Ensemble mean for all molecules."""
    dz = c["out"] == "DZ"; tr = np.asarray(tr); t = lambda a: torch.as_tensor(np.array(a), dtype=torch.float32, device=D.dev)
    F = D.Mdz if dz else D.Mold; mm, ms = F[tr].mean(0), F[tr].std(0) + 1e-8; M = t(np.clip((F - mm) / ms, -6, 6))
    b = linfit(D.X[tr], D.y[tr], D.w[tr]); sc = float(np.std(D.y[tr] - (D.X[tr] @ b if dz else 0)) + 1e-6); s = sc / D.X[tr].std(0)
    X, y, w, trt, out = t(D.X), t(D.y), t(D.w[tr] / D.w[tr].mean()), torch.as_tensor(tr, device=D.dev), []; ep_ = epochs or c["epochs"]
    for e in range(c["n_ens"] if not epochs else 1):
        torch.manual_seed(seed0 + e); net = (Net(c, M.shape[1], b, s) if dz else A.Net(c, M.shape[1])).to(D.dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=c["wd"]); sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=ep_, pct_start=0.1)
        f = lambda: net(D, M, X if dz else y)
        for _ in range(ep_):
            opt.zero_grad(); err = (f()[trt] - y[trt]) / sc; loss = (w * (nn.functional.huber_loss(err, 0 * err, reduction="none", delta=3.0) if dz else err ** 2)).mean()
            loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sch.step()
        with torch.no_grad(): out.append(f().cpu().numpy())
        if states is not None: states.append(dict(state={k: v.cpu() for k, v in net.state_dict().items()}, mean=mm, std=ms, b=b, s=s, cfg=c))
    return np.mean(out, 0)


def run(a, D):
    tr, te = A.outer_folds(D, a.rep)[a.fold]; o = pd.DataFrame({"name": D.d.name[te], "y": D.y[te], "rep": a.rep, "fold": a.fold})
    b = linfit(D.X[tr], D.y[tr], D.w[tr]); o["dT(DZ)"] = D.X[te, 0]; o["lin"] = D.X[te] @ b
    for m in a.models.split(","):
        t0 = time.time(); o[m] = train(CFG[m], D, tr, 1000 * a.rep + 10 * a.fold, a.epochs)[te]
        print(f"rep {a.rep} fold {a.fold} {m:9s} MAE {np.abs(o[m] - o.y).mean():.4f}  lin {np.abs(o.lin - o.y).mean():.4f}  {time.time() - t0:.0f} s", flush=True)
    p = os.path.join(a.out, f"rep_{a.rep}_fold_{a.fold}.csv"); o.to_csv(p + ".tmp", index=False); os.replace(p + ".tmp", p)


def report(a, D):
    fs = sorted(f for f in os.listdir(a.out) if re.fullmatch(r"rep_\d_fold_\d\.csv", f)); R = pd.concat([pd.read_csv(os.path.join(a.out, f)) for f in fs])
    P = R.drop(columns=["rep", "fold"]).groupby("name").mean(); P = P.reindex([n for n in D.d.name if n in P.index]); P.to_csv(os.path.join(a.out, "oof_nn_dz.csv"))
    n = P.index.to_series(); s = N.is_scan(n); u = (D.d.set_index("name").mult.reindex(P.index) > 1).values; na = D.d.set_index("name").n_atoms.reindex(P.index).values
    S = {"molecules": ~s, "  closed shell": ~s & ~u, "  open shell": ~s & u, "  >= 8 atoms": ~s & (na >= 8), "all scans": s}
    for m in sorted(set(n[s].str.extract(r"DIAT_(\w+?)_r")[0])): S["  scan " + m] = n.str.contains(f"DIAT_{m}_").values
    M = [c for c in ("dT(DZ)", "lin", "dz_aim", "dz_painn", "dz_mlp", "old_nn") if c in P]
    print(f"{len(fs)} of 25 folds, {len(P)} molecules. Left out ({len(D.why)}): " + "; ".join(f"{r}: {sum(v == r for v in D.why.values())}" for r in sorted(set(D.why.values()))))
    print("mean / largest error, kcal/mol, molecules not trained on\n" + f"{'':16s}{'N':>5s}" + "".join(f"{m:>15s}" for m in M))
    for k, i in S.items():
        if i.any(): print(f"{k:16s}{i.sum():5d}" + "".join(f"{np.abs(P[m] - P.y)[i].mean():8.3f} /{np.abs(P[m] - P.y)[i].max():5.2f}" for m in M))
    q = P[n.str.contains("DIAT_BN_r1[1-5]7")]; print("\nBN scan\n" + q.round(2).to_string())
    best = min((m for m in M if m.startswith("dz_")), key=lambda m: np.abs(P[m] - P.y)[~s].mean()); e = (P[best] - P.y).abs().sort_values(ascending=False)
    print(f"\nlargest errors of {best}\n" + P.loc[e.index[:12]].round(2).to_string())


def fit(a, D):
    st = {}
    for m in a.models.split(","):
        if m != "old_nn": st[m] = []; train(dict(CFG[m], n_ens=5), D, np.arange(D.n), 0, a.epochs, st[m])
    torch.save(dict(states=st, lin=linfit(D.X, D.y, D.w), n_train=D.n, left_out=D.why), os.path.join(a.out, "nn_dz_final.pt")); print("saved", os.path.join(a.out, "nn_dz_final.pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["check", "run", "report", "fit"]); p.add_argument("--rep", type=int, default=0); p.add_argument("--fold", type=int, default=0)
    p.add_argument("--data", default="data"); p.add_argument("--dz", default="dT_ccpvdz_cfour.csv"); p.add_argument("--out", default="results/nn_dz"); p.add_argument("--models", default=",".join(CFG))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); p.add_argument("--threads", type=int, default=1); p.add_argument("--epochs", type=int, default=0, help="testing only")
    p.add_argument("--alpha", type=float, default=0.5, help="a scan of n points counts as n^(1-alpha) molecules")
    a = p.parse_args(); torch.set_num_threads(a.threads); os.makedirs(a.out, exist_ok=True); D = Data(a.data, a.dz, a.device, a.alpha)
    if a.cmd == "check":
        print(f"{D.n} molecules for training, {len(D.why)} left out:")
        for r in sorted(set(D.why.values())): x = [n for n, v in D.why.items() if v == r]; print(f"  {r}: {len(x)}  {', '.join(x[:12])}{' ...' if len(x) > 12 else ''}")
    else: globals()[a.cmd](a, D)
