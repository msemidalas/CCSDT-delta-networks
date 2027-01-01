#!/usr/bin/env python3
"""AIMNet2/ANI-style neural network for dT = E(CCSDT) - E(CCSD(T)) (kcal/mol).

  dT = P2 + sum_atoms NN_atom,      P2 = a*(MP2-CCSD) + b*(T)   (linear, refit inside every training fold)

Atoms in space: learned element embeddings; radial Gaussian shells (cutoff 5 A) contracted with neighbour
embeddings; angular information as AIMNet2 does it, through norms of vector sums sum_j g_k(r_ij) a_j u_ij
(l = 1) and the traceless quadrupole sum (l = 2); two message-passing updates of the atom features.
Every atom also sees the intensive CCSD(T) scalars of its molecule (P2 per electron, (T), MP2/CCSD
correlation per electron, E[5]ST/(T), max|t1|, max|t2|, gap, unpaired electrons, <S2> deviation, charge).
Each atom gives a mean and a variance; the molecule sums both (Gaussian NLL, i.e. a deep ensemble).
Ensemble of N_ENS models per fold, sigma^2 = mean predicted variance + variance of the ensemble means
(+ spread over CV repeats in the final summary, as in gp_final.py).

CV: exactly gp_final.py's folds -- GroupKFold(5, shuffle=True, random_state=42+r), groups =
sorted element list | charge | multiplicity, on the same molecule order.

Usage
  python nn_dT.py run   --set full|pairsubset --rep R [--device cpu|cuda] [--out DIR]   # one CV repeat
  python nn_dT.py score --out DIR                                                     # merge + metrics
  python nn_dT.py all   [--reps 5] [--jobs 4]                                         # both sets, all repeats, score
  python nn_dT.py fit   [--csv dataset.csv --geo geoms.json]                          # final ensemble on ALL data
  python nn_dT.py predict --csv new.csv --geo new_geoms.json                         # dT + sigma for new molecules
Paths default to ../../ccsdt_final_17Dec relative to this script (override with --data).
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
KCAL = 627.509474
HARD = ["W4-17_bn", "W4-17_c2", "W4-17_cn", "W4-17_b2", "W4-17_o3", "W4-17_cloo"]
FLAG_UHF = ["GMTKN55_ALKBDE10_LIO", "GMTKN55_ALKBDE10_NAO", "GMTKN55_BH76_HN2TS", "GMTKN55_BH76_RKT11",
            "GMTKN55_BH76_RKT14", "GMTKN55_BH76_RKT15", "GMTKN55_RC21_8P1", "GMTKN55_RC21_9P1"]
ELEMENTS = ["H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
            "K", "Ca", "Kr"]
HP = dict(F=32, n_rad=12, n_ang=6, rc=5.0, rca=3.5, passes=2, hidden=96, epochs=400, lr=2e-3, wd=1e-4,
          mse_epochs=100, n_ens=5)          # 400 epochs: the setting checked on CPU (17 Dec)

import re
EL_RE = re.compile(r"(Al|Si|Cl|Be|Li|Na|Mg|Ne|Ar|Kr|Ca|[HBCNOFPSK])")
def elements(f): return EL_RE.findall(f)
def fam(n): return "W4-17" if n.startswith("W4-17") else n.replace("GMTKN55_", "").split("_")[0]   # scans -> "DIAT"
def is_scan(names): return np.array(["_DIAT_" in x or x.startswith("DIAT_") for x in names])


# ----------------------------------------------------------------------------------------- sample weights
def family_of(d):
    """Family = a set of closely related rows that should count as a few molecules, not as many.
    A 'family' column in the dataset wins (use it for conformer / isomer sets); otherwise a diatomic scan curve
    DIAT_<M>_r### is one family and every other molecule is its own family."""
    if "family" in d.columns:
        f = d["family"].astype(object)
        return f.where(f.notna(), d["name"]).astype(str).values
    n = d["name"].str.replace(r"^(?:GMTKN55_)?(DIAT_[^_]+)_r\d+$", r"\1", regex=True)
    return n.str.replace(r"^(ISOC7_C\d+H\d+)_\d+$", r"\1", regex=True).values   # ISOC7: one family per formula

def sample_weights(d, alpha):
    """w = n_family^-alpha, normalised to mean 1. alpha = 0 -> None (plain mean, identical to 17 Dec)."""
    if not alpha: return None
    fam_ = pd.Series(family_of(d)); n = fam_.map(fam_.value_counts()).values.astype(float)
    w = n ** (-alpha); return w / w.mean()


# ----------------------------------------------------------------------------------------- data
def mol_features(d):
    """Same quantities as baselines.build_features (only those the NN needs)."""
    f = pd.DataFrame(index=d.index)
    nb = d["n_occ_beta"].fillna(d["n_occ_alpha"])
    f["n_val_el"] = d["n_occ_alpha"] + nb - 2 * d["n_frozen_core"].fillna(0)
    f["n_unpaired"] = d["mult"] - 1
    f["T"] = d["dE_(T)"].fillna(0.0)
    f["E5ST"] = d["E5_ST"].fillna(0.0)
    f["Ecorr"] = d["E_corr_ccsd"]; f["Emp2"] = d["E_corr_mp2"]
    f["dMP2"] = f["Emp2"] - f["Ecorr"]
    f["S2dev"] = (d["S2"] - ((d["mult"] - 1) / 2) * ((d["mult"] - 1) / 2 + 1)).fillna(0.0)
    f["max_t1"] = d["max_abs_t1"].fillna(0); f["max_t2"] = d["max_abs_t2"].fillna(0)
    ga = d["lumo_alpha"] - d["homo_alpha"]; gb = (d["lumo_beta"] - d["homo_beta"]).fillna(ga)
    f["gap"] = np.minimum(ga, gb).fillna(ga.median())
    f["charge"] = d["charge"].astype(float)
    return f.fillna(0.0)          # as gp_final.py (build_features(d).fillna(0))

def intensive(f, p2):
    ne = f["n_val_el"].clip(lower=1).values
    with np.errstate(all="ignore"):
        cols = {"P2_per_el": p2 / ne * KCAL, "T_per_el": f["T"].values / ne * KCAL,
                "Ec_per_el": f["Ecorr"].values / ne, "dMP2_per_el": f["dMP2"].values / ne * KCAL,
                "E5_over_T": np.where(f["T"] != 0, f["E5ST"] / f["T"].replace(0, np.nan), 0.0),
                "mp2_over_cc": np.where(f["Ecorr"] != 0, f["Emp2"] / f["Ecorr"].replace(0, np.nan), 1.0),
                "max_t1": f["max_t1"].values, "max_t2": f["max_t2"].values, "gap": f["gap"].values,
                "n_unpaired": f["n_unpaired"].values, "S2dev": f["S2dev"].values, "charge": f["charge"].values,
                "log_nel": np.log(ne)}
    M = np.nan_to_num(np.column_stack(list(cols.values())).astype(float))
    return M

def fit_p2(f, y, tr, w=None):
    A = f[["dMP2", "T"]].values
    if w is None: c, *_ = np.linalg.lstsq(A[tr], y[tr], rcond=None)
    else: s = np.sqrt(w[tr]); c, *_ = np.linalg.lstsq(A[tr] * s[:, None], y[tr] * s, rcond=None)
    return A @ c, c

def groups_of(d):
    return (d["formula"].apply(lambda s: "".join(sorted(elements(s)))) + "|" + d["charge"].astype(str) + "|"
            + d["mult"].astype(str)).values

def load(data_dir, which, csv=None, geo=None):
    d = pd.read_csv(csv or os.path.join(data_dir, "data", "dataset_final.csv"))
    if which == "pairsubset":                   # the 671 molecules of gp_final.py's pair run, same order
        sub = set(pd.read_csv(os.path.join(data_dir, "results_full", "oof_pairsubset.csv"))["name"])
        d = d[d["name"].isin(sub)].reset_index(drop=True)
    geoms = json.load(open(geo or os.path.join(data_dir, "data", "geometries_final.json")))
    Z, X, owner = [], [], []
    for k, n in enumerate(d["name"]):
        g = geoms[n]["geometry"]
        Z += [ELEMENTS.index(a[0].capitalize()) for a in g]; X += [a[1:] for a in g]; owner += [k] * len(g)
    return d, np.array(Z), np.array(X, float), np.array(owner)


# ----------------------------------------------------------------------------------------- model
import torch, torch.nn as nn

def cosine_cut(r, rc): return 0.5 * (torch.cos(np.pi * r / rc) + 1) * (r < rc)

class AtomNet(nn.Module):
    def __init__(self, n_mol_feat, F=32, n_rad=12, n_ang=6, rc=5.0, rca=3.5, passes=2, hidden=96):
        super().__init__()
        self.rc, self.rca, self.passes = rc, rca, passes
        self.emb = nn.Embedding(len(ELEMENTS), F)
        self.register_buffer("mu_r", torch.linspace(0.6, rc, n_rad)); self.eta_r = (n_rad / rc) ** 2
        self.register_buffer("mu_a", torch.linspace(0.6, rca, n_ang)); self.eta_a = (n_ang / rca) ** 2
        Fa = 8                                                            # channels for the vector (angular) sums
        self.proj = nn.ModuleList([nn.Linear(F, Fa, bias=False) for _ in range(passes)])
        din = F + n_rad * F + 2 * n_ang * Fa + n_mol_feat
        self.upd = nn.ModuleList([nn.Sequential(nn.Linear(din, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                                nn.Linear(hidden, F)) for _ in range(passes)])
        self.head = nn.Sequential(nn.Linear(F + n_mol_feat, hidden), nn.SiLU(), nn.Linear(hidden, hidden // 2), nn.SiLU(),
                                  nn.Linear(hidden // 2, 2))
        self.ln = nn.ModuleList([nn.LayerNorm(din) for _ in range(passes)])

    def forward(self, Z, pos, owner, ii, jj, M, n_mol):
        a = self.emb(Z)
        rij = pos[jj] - pos[ii]; r = rij.norm(dim=1).clamp(min=1e-6); u = rij / r[:, None]
        gr = torch.exp(-self.eta_r * (r[:, None] - self.mu_r) ** 2) * cosine_cut(r, self.rc)[:, None]      # P x n_rad
        sa = r < self.rca                                                     # angular terms only inside rca
        ia, ja, ra, ua = ii[sa], jj[sa], r[sa], u[sa]
        ga = torch.exp(-self.eta_a * (ra[:, None] - self.mu_a) ** 2) * cosine_cut(ra, self.rca)[:, None]  # Pa x n_ang
        Q = (ua[:, :, None] * ua[:, None, :] - torch.eye(3, device=u.device)[None] / 3).reshape(-1, 1, 1, 9)
        Ma = M[owner]; nA = len(Z)
        for p in range(self.passes):
            aj = a[jj]
            rad = a.new_zeros(nA, gr.shape[1], a.shape[1]).index_add_(0, ii, gr[:, :, None] * aj[:, None, :])
            w = ga[:, :, None] * self.proj[p](a)[ja][:, None, :]                                                          # Pa x n_ang x F
            v1 = a.new_zeros(nA, w.shape[1], w.shape[2], 3).index_add_(0, ia, w[..., None] * ua[:, None, None, :])
            v2 = a.new_zeros(nA, w.shape[1], w.shape[2], 9).index_add_(0, ia, w[..., None] * Q)
            h = torch.cat([a, rad.flatten(1), (v1 ** 2).sum(-1).flatten(1), (v2 ** 2).sum(-1).flatten(1), Ma], 1)
            a = a + self.upd[p](self.ln[p](h))
        o = self.head(torch.cat([a, Ma], 1))
        mu = a.new_zeros(n_mol).index_add_(0, owner, o[:, 0])
        var = a.new_zeros(n_mol).index_add_(0, owner, nn.functional.softplus(o[:, 1]) + 1e-4)
        return mu, var


def graph(Z, X, owner, hp, dev):
    ii, jj = [], []
    for k in np.unique(owner):                               # neighbour list inside each molecule, r < rc
        idx = np.where(owner == k)[0]; D = np.linalg.norm(X[idx, None] - X[None, idx], axis=-1)
        a, b = np.where((D < hp["rc"]) & (D > 0)); ii.append(idx[a]); jj.append(idx[b])
    ii, jj = np.concatenate(ii), np.concatenate(jj)
    return [torch.as_tensor(Z, device=dev), torch.as_tensor(X, dtype=torch.float32, device=dev),
            torch.as_tensor(owner, device=dev), torch.as_tensor(ii, dtype=torch.long, device=dev),
            torch.as_tensor(jj, dtype=torch.long, device=dev)]


def fit_final(args):
    """Train the production ensemble on ALL molecules of dataset_final.csv and save it (no CV)."""
    torch.set_num_threads(args.threads)
    hp = dict(HP); hp.update(json.loads(args.hp) if args.hp else {})
    d, Z, X, owner = load(args.data, "full", args.csv, args.geo)
    f = mol_features(d); y = d["dT_Eh"].values; n = len(d); tr = np.arange(n)
    p2, coef = fit_p2(f, y, tr); M = intensive(f, p2); mm, ms = M.mean(0), M.std(0) + 1e-8
    Ms = np.clip((M - mm) / ms, -6, 6); res = (y - p2) * KCAL; sc = res.std()
    T = {"M": Ms, "n_mol": n, "args": graph(Z, X, owner, hp, args.device) + [torch.as_tensor(Ms, dtype=torch.float32, device=args.device)]}
    states = []
    for e in range(hp["n_ens"]):
        net = train_one(T, tr, res / sc, seed=e, hp=hp, device=args.device, return_net=True)
        states.append({k: v.cpu() for k, v in net.state_dict().items()}); print(f"model {e} trained", flush=True)
    path = args.model or os.path.join(args.out, "nn_dT_final.pt")
    torch.save({"hp": hp, "p2_coef": coef, "M_mean": mm, "M_std": ms, "scale": sc, "n_mol_feat": M.shape[1],
                "states": states, "n_train": n}, path)
    print("saved", path, f"({n} molecules, P2 coef a={coef[0]:.4f} b={coef[1]:.4f})")


def predict(args):
    """dT (kcal/mol) and sigma for new molecules: --csv with the CCSD(T) columns of dataset_final.csv
    (formula, charge, mult, E_corr_mp2, E_corr_ccsd, dE_(T), E5_ST, S2, max_abs_t1/t2, homo/lumo, n_occ_*, n_frozen_core)
    and --geo with geometries in the geometries_final.json format."""
    ck = torch.load(args.model or os.path.join(args.out, "nn_dT_final.pt"), weights_only=False); hp = ck["hp"]
    d, Z, X, owner = load(args.data, "full", args.csv, args.geo); f = mol_features(d)
    p2 = f[["dMP2", "T"]].values @ ck["p2_coef"]
    M = np.clip((intensive(f, p2) - ck["M_mean"]) / ck["M_std"], -6, 6)
    A = graph(Z, X, owner, hp, args.device) + [torch.as_tensor(M, dtype=torch.float32, device=args.device)]
    mus, vs = [], []
    for st in ck["states"]:
        net = AtomNet(ck["n_mol_feat"], hp["F"], hp["n_rad"], hp["n_ang"], hp["rc"], hp["rca"], hp["passes"], hp["hidden"]).to(args.device)
        net.load_state_dict(st); net.eval()
        with torch.no_grad(): mu, v = net(*A, len(d))
        mus.append(mu.cpu().numpy() * ck["scale"]); vs.append(v.cpu().numpy() * ck["scale"] ** 2)
    mus, vs = np.array(mus), np.array(vs)
    out = d[["name"]].copy(); out["P2_kcal"] = p2 * KCAL; out["dT_pred_kcal"] = p2 * KCAL + mus.mean(0)
    out["sigma_kcal"] = np.sqrt(vs.mean(0) + mus.var(0))
    if "E_ccsd(t)" in d: out["E_ccsdt_pred_Eh"] = d["E_ccsd(t)"] + out["dT_pred_kcal"] / KCAL
    if "dT_kcal" in d: out["dT_ref_kcal"] = d["dT_kcal"]
    p = args.pred_out or os.path.join(args.out, "predictions.csv"); out.to_csv(p, index=False); print(out.round(4).to_string(index=False)); print("written", p)


def train_one(T, tr, r_scaled, seed, hp, device, return_net=False, w=None):
    torch.manual_seed(seed); np.random.seed(seed)
    net = AtomNet(T["M"].shape[1], hp["F"], hp["n_rad"], hp["n_ang"], hp["rc"], hp["rca"], hp["passes"], hp["hidden"]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=hp["epochs"], pct_start=0.1)
    trt = torch.as_tensor(tr, device=device); yt = torch.as_tensor(r_scaled, dtype=torch.float32, device=device)
    wt = None if w is None else torch.as_tensor(w[tr] / w[tr].mean(), dtype=torch.float32, device=device)
    for ep in range(hp["epochs"]):
        net.train(); opt.zero_grad()
        mu, var = net(*T["args"], T["n_mol"])
        e = mu[trt] - yt[trt]
        li = e ** 2 if ep < hp["mse_epochs"] else 0.5 * (e ** 2 / var[trt] + torch.log(var[trt]))
        loss = li.mean() if wt is None else (wt * li).mean()
        loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sch.step()
    net.eval()
    if return_net: return net
    with torch.no_grad():
        mu, var = net(*T["args"], T["n_mol"])
    return mu.cpu().numpy(), var.cpu().numpy()


def run_rep(args):
    from sklearn.model_selection import GroupKFold
    torch.set_num_threads(args.threads)
    hp = dict(HP); hp.update(json.loads(args.hp) if args.hp else {})
    d, Z, X, owner = load(args.data, args.set)
    f = mol_features(d); y = d["dT_Eh"].values; n = len(d)
    # neighbour list (within the molecule, r < rc)
    dev = args.device; base_args = graph(Z, X, owner, hp, dev)
    groups = groups_of(d); r = args.rep
    pred = np.full(n, np.nan); var_m = pred.copy(); var_e = pred.copy(); p2o = pred.copy()
    t0 = time.time()
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=5, shuffle=True, random_state=42 + r).split(np.arange(n), groups=groups)):
        p2, _ = fit_p2(f, y, tr)
        M = intensive(f, p2); mm, ms = M[tr].mean(0), M[tr].std(0) + 1e-8
        M = np.clip((M - mm) / ms, -6, 6)
        res = (y - p2) * KCAL; sc = res[tr].std()
        T = {"M": M, "n_mol": n, "args": base_args + [torch.as_tensor(M, dtype=torch.float32, device=dev)]}
        mus, vs = [], []
        for e in range(hp["n_ens"]):
            mu, v = train_one(T, tr, res / sc, seed=1000 * r + 10 * fold + e, hp=hp, device=dev)
            mus.append(mu * sc); vs.append(v * sc ** 2)
        mus, vs = np.array(mus), np.array(vs)
        pred[te] = p2[te] * KCAL + mus[:, te].mean(0)
        var_m[te] = vs[:, te].mean(0); var_e[te] = mus[:, te].var(0); p2o[te] = p2[te] * KCAL
        print(f"[{args.set} rep {r}] fold {fold} {time.time()-t0:.0f}s  fold MAE {np.abs(pred[te]-y[te]*KCAL).mean():.4f}", flush=True)
    out = pd.DataFrame({"name": d["name"], "rep": r, "pred": pred, "var_model": var_m, "var_ens": var_e, "P2": p2o,
                        "dT_kcal": d["dT_kcal"]})
    os.makedirs(args.out, exist_ok=True)
    out.to_csv(os.path.join(args.out, f"rep_{args.set}_{r}.csv"), index=False)


# ----------------------------------------------------------------------------------------- scoring
from scipy.stats import spearmanr
def stats(e, s):
    z = np.abs(e / s)
    return {"N": len(e), "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()), "MAX": np.abs(e).max(),
            "within_1sd": np.mean(z < 1), "within_2sd": np.mean(z < 2), "mean_sd": s.mean(),
            "spearman_sd_abserr": spearmanr(s, np.abs(e))[0] if len(e) > 2 else np.nan}

def score(args):
    rows, hard = [], []
    gp = {"full": pd.read_csv(os.path.join(args.data, "results_full", "oof_atoms_full.csv")),
          "pairsubset": pd.read_csv(os.path.join(args.data, "results_full", "oof_pairsubset.csv"))}
    for st in ["full", "pairsubset"]:
        fs = sorted(x for x in os.listdir(args.out) if x.startswith(f"rep_{st}_"))
        if not fs: continue
        R = pd.concat([pd.read_csv(os.path.join(args.out, x)) for x in fs])
        g = R.groupby("name", sort=False)
        o = pd.DataFrame({"pred": g["pred"].mean(), "dT_kcal": g["dT_kcal"].first(), "P2_oof": g["P2"].mean(),
                          "sd": np.sqrt(g["var_model"].mean() + g["var_ens"].mean() + g["pred"].var(ddof=0)),
                          "sd_ens_only": np.sqrt(g["var_ens"].mean() + g["pred"].var(ddof=0))}).reset_index()
        o["err_nn"] = o["pred"] - o["dT_kcal"]; o["err_P2"] = o["P2_oof"] - o["dT_kcal"]
        G = gp[st].set_index("name")
        for v in ["atoms", "pairs"]:
            if f"err_{v}" in G: o[f"err_gp_{v}"] = o["name"].map(G[f"err_{v}"]); o[f"sd_gp_{v}"] = o["name"].map(G[f"sd_{v}"])
        o["family"] = o["name"].map(fam); o["n_reps"] = len(fs)
        d = pd.read_csv(os.path.join(args.data, "data", "dataset_final.csv")).set_index("name")
        o["mult"] = o["name"].map(d["mult"]); o["formula"] = o["name"].map(d["formula"])
        o["flag_uhf_state"] = o["name"].isin(FLAG_UHF)
        o.to_csv(os.path.join(args.out, f"oof_nn_{st}.csv"), index=False)
        sets = {"all": o.index == o.index, "W4-17": o.family == "W4-17", "GMTKN55 (all)": o.family != "W4-17",
                "open-shell": o.mult > 1, "atoms (1 atom)": o.formula.apply(lambda s: len(elements(s)) == 1),
                "excl. 8 UHF-flagged": ~o.flag_uhf_state}
        for fm in sorted(o.family.unique()):
            if fm != "W4-17": sets[f"GMTKN55/{fm}"] = o.family == fm
        for lab, m in sets.items():
            m = np.asarray(m)
            if m.sum() < 3: continue
            rows.append({"run": st, "model": "NN ensemble", "set": lab, **stats(o.err_nn[m].values, o.sd[m].values)})
            for v in ["atoms", "pairs"]:
                if f"err_gp_{v}" in o:
                    rows.append({"run": st, "model": f"GP {v}", "set": lab, **stats(o[f"err_gp_{v}"][m].values, o[f"sd_gp_{v}"][m].values)})
            e2 = o.err_P2[m].values
            rows.append({"run": st, "model": "P2 baseline", "set": lab, "N": int(m.sum()), "MAE": np.abs(e2).mean(),
                         "RMSE": np.sqrt((e2 ** 2).mean()), "MAX": np.abs(e2).max()})
        h = o[o.name.isin(HARD)][["name", "dT_kcal", "err_nn", "sd"] + [c for c in o if c.startswith(("err_gp", "sd_gp"))]].copy()
        h.insert(0, "run", st); hard.append(h)
    S = pd.DataFrame(rows); S.to_csv(os.path.join(args.out, "scores_nn.csv"), index=False)
    H = pd.concat(hard); H.to_csv(os.path.join(args.out, "hard_cases_nn.csv"), index=False)
    pd.set_option("display.width", 250)
    print(S[S.set.isin(["all", "W4-17", "GMTKN55 (all)", "open-shell", "excl. 8 UHF-flagged"])].round(3).to_string(index=False))
    print(H.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "score", "all", "fit", "predict"])
    ap.add_argument("--csv", default=None, help="dataset csv (default: <data>/data/dataset_final.csv)")
    ap.add_argument("--geo", default=None, help="geometries json (default: <data>/data/geometries_final.json)")
    ap.add_argument("--model", default=None, help="saved ensemble (default: <out>/nn_dT_final.pt)")
    ap.add_argument("--pred_out", default=None)
    ap.add_argument("--set", default="full", choices=["full", "pairsubset"])
    ap.add_argument("--rep", type=int, default=0); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--data", default=os.path.normpath(os.path.join(HERE, "..", "..", "ccsdt_final_17Dec")))
    ap.add_argument("--out", default=os.path.normpath(os.path.join(HERE, "..", "results")))
    ap.add_argument("--hp", default="", help='JSON overrides of HP, e.g. \'{"epochs": 800}\'')
    a = ap.parse_args()
    if a.cmd == "run": run_rep(a)
    elif a.cmd == "score": score(a)
    elif a.cmd == "fit": fit_final(a)
    elif a.cmd == "predict": predict(a)
    else:
        import subprocess
        from concurrent.futures import ThreadPoolExecutor
        cmds = [[sys.executable, os.path.abspath(__file__), "run", "--set", s, "--rep", str(r), "--device", a.device,
                 "--data", a.data, "--out", a.out, "--threads", str(a.threads)] + (["--hp", a.hp] if a.hp else [])
                for s in ["full", "pairsubset"] for r in range(a.reps)]
        with ThreadPoolExecutor(a.jobs) as ex: list(ex.map(subprocess.run, cmds))
        score(a)
