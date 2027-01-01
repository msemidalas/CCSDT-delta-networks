#!/usr/bin/env python3
"""Predicted dT(cc-pVTZ) = E(CCSDT) - E(CCSD(T)), kcal/mol, of the 44 training-set species that have no predictions in the ESI workbook.
  python3 predict_missing.py            reads inputs/ and the networks in ../dT_network and ../notSC_and_LIN; writes predictions.csv
LIN/DZ, NN/DZ, NN/0, notSC-NN/DZ: the final linear fit and networks. None of these species was used to train them (one exception, see below).
notSC-NN/0: its training set includes all 44 species, so the cross-validated predictions are used (species and formula left out).
MET_0662_H2HeN was used to train LIN/DZ and notSC-NN/DZ: cross-validated predictions for these two.
Needs numpy, pandas, scikit-learn, torch (CPU is enough)."""
import os, sys, json, tempfile
import numpy as np, pandas as pd, torch
H = os.path.dirname(os.path.abspath(__file__)); NET = os.path.dirname(H); sys.path.insert(0, NET + "/dT_network/network")
import nn_dT as N, nn_dz as Z, nn_sc as S, arch_search as A
I = H + "/inputs/"; torch.set_num_threads(4)
Z.NEVER.clear(); S.BAD.clear()                                             # these lists select training data; here every species is predicted
load = lambda f: torch.load(NET + ("/notSC_and_LIN/" if f.startswith("nn_") else "/dT_network/network/") + f, map_location="cpu", weights_only=False)


def data(names):
    """Z.Data and S.Data of these species; has = the cc-pVDZ results exist"""
    d = pd.read_csv(I + "dataset_tz.csv").set_index("name", drop=False).loc[names]; z = pd.read_csv(I + "ccpvdz.csv").set_index("name"); g = json.load(open(I + "geometries.json")); has = d.name.isin(z.index).values
    q = d[["name", "E_corr_mp2", "E_corr_ccsd", "dE_[T]", "dE_(T)"]].set_index("name"); q["dT_dz_kcal"] = 0.0       # placeholder without cc-pVDZ, set to nan below
    for c in q: q[c] = z[c].reindex(q.index).where(has, q[c])
    q["scf_minus_pyscf"] = 0.0; q["flag"] = ""
    with tempfile.TemporaryDirectory() as w:
        os.mkdir(w + "/data"); d.to_csv(w + "/data/dataset_final.csv", index=False); json.dump({n: g[n] for n in names}, open(w + "/data/geometries_final.json", "w")); q.reset_index().to_csv(w + "/dz.csv", index=False)
        a = Z.Data(w, w + "/dz.csv", "cpu", 0.0); b = S.Data(w, w + "/dz.csv", I + "atoms_T.csv", I + "atoms_populations.csv", "cpu", 0.0)
    assert not a.why and list(a.d.name) == list(b.d.name) == list(names); return a, b, has


def predict(names):
    a, b, has = data(names); o = pd.DataFrame(index=pd.Index(names, name="name"))
    ck = load("nn_dz_final.pt"); X = torch.as_tensor(a.X, dtype=torch.float32); o["LIN/DZ"] = a.X @ ck["lin"]
    for m in ("sc_dz", "sc_t"): v = S.evaluate(load(m + "_final.pt")["states"], b); o[{"sc_dz": "NN/DZ", "sc_t": "NN/0"}[m]] = np.where(b.ok, v, np.nan)
    p = []
    for m in ("dz_aim", "dz_painn"):
        q = []
        for s in ck["states"][m]:
            M = torch.as_tensor(np.clip((a.Mdz - s["mean"]) / s["std"], -6, 6), dtype=torch.float32); net = Z.Net(s["cfg"], M.shape[1], s["b"], s["s"]); net.load_state_dict(s["state"])
            with torch.no_grad(): q.append(net(a, M, X).numpy())
        p.append(np.mean(q, 0))
    o["notSC-NN/DZ"] = np.mean(p, 0)
    o.loc[~has, ["LIN/DZ", "NN/DZ", "notSC-NN/DZ"]] = np.nan
    return o, b


if __name__ == "__main__":
    L = pd.read_csv(I + "species.csv").set_index("name"); o, b = predict(list(L.index)); c = pd.read_csv(I + "cross_validation.csv").set_index("name")
    o["notSC-NN/0"] = c["notSC-NN/0"].reindex(o.index)
    for m in ("LIN/DZ", "notSC-NN/DZ"): o[m] = c[m].reindex(o.index).fillna(o[m])
    raw = o.copy(); few = L.correlated_electrons <= 2; o[few] = 0.0         # no triples: dT = 0 (rule of nn_sc.py); the unrounded model values are in raw_
    y = L["dT_TZ_CCSDT"]; r = pd.concat([L, o, raw.add_prefix("raw ")], axis=1); r.to_csv(H + "/predictions.csv", float_format="%.6f")
    pd.set_option("display.width", 250); print(r[~few].drop(columns=[x for x in r if x.startswith("raw ")]).round(3).to_string())
    print("\nspecies with <= 2 correlated electrons, largest |value| of the models without the rule:"); print(raw[few].abs().max().round(4).to_string())
    print("\nnot usable (T) split:", b.miss); e = o.sub(y, axis=0)[~few]; e.loc[["GMTKN55_G21IP_IP_76", "GMTKN55_G21EA_EA_23N"], ["LIN/DZ", "NN/DZ", "notSC-NN/DZ"]] = np.nan      # P2+ and PO: cc-pVDZ and cc-pVTZ are different SCF states
    print("\nmean absolute error of the species with triples:"); print(pd.DataFrame({"N": e.notna().sum(), "MAE": e.abs().mean(), "largest": e.abs().max()}).round(3).to_string())
