#!/usr/bin/env python3
"""dT = E(CCSDT) - E(CCSD(T)) in cc-pVTZ (frozen core, no d functions on H) from CFOUR/NCC outputs, in kcal/mol.

  python predict_dT.py mol.out                            CCSD(T)/cc-pVTZ output: is CCSDT/cc-pVDZ needed? If not, the prediction
  python predict_dT.py mol.out --dz ccsdt.pt.out ccsdt.out      also with the CCSD(T) and CCSDT outputs in cc-pVDZ
  python predict_dT.py TZ_folder --dz PT_folder T_folder  whole folders; the .out files must have the same names in all of them
Options: --csv result.csv   --limit 0.05   --t2 0.12

The rule, from the CCSD(T)/cc-pVTZ output: ratio = |E5_ST / (T)| = |((T) - [T]) / (T)|, and the largest T2 amplitude of CCSD.
  ratio <= 0.05 and T2 <= 0.12   network without CCSDT
  otherwise                      run CCSD(T) and CCSDT in cc-pVDZ; mean of two networks that start from dT(cc-pVDZ)
If the cc-pVDZ outputs are given they are always used.

dT is the cc-pVTZ value, and E_ccsdt belongs to it. dT_extrap is an estimate for larger basis sets, dT + 0.503 (dT - dT_dz), with the
VDZ(d,s)/VTZ(f,p) coefficient of the W4Lambda paper (exponent 2.7174). It needs the cc-pVDZ outputs, and it is left empty if they seem to
be on another SCF state than cc-pVTZ. Use it for energy differences (atomization, reactions). Tests against larger basis sets, RMSD in
kcal/mol: atomization energies 0.07; 64 small molecules with cc-pVQZ, also with metals and noble gases: 0.05 (cc-pVTZ alone: 0.11).
For a single molecule with S, Cl, Ar or Kr, dT_extrap is on average 0.06 too negative; this mostly cancels in balanced reactions.

The errors of the present networks are in networks.txt. The script cannot see whether the SCF is the lowest state: check that for radicals. Needs python 3 with numpy,
pandas, scikit-learn and torch (no GPU)."""
import argparse, glob, json, os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd, torch
import cfour_parse as P, nn_dT as N, arch_search as A, nn_dz as DZ
K = N.KCAL
COLS = ["E_scf", "S2", "E_corr_mp2", "E_corr_ccsd", "dE_[T]", "dE_(T)", "E5_ST", "max_abs_t1", "max_abs_t2", "homo_alpha", "lumo_alpha",
        "homo_beta", "lumo_beta", "n_frozen_core", "n_occ_alpha", "n_occ_beta", "E_ccsd(t)", "E_final"]
A_EXTRAP = 1 / (1.5 ** 2.7174 - 1)                               # dT(extrapolated) = dT(VTZ) + A (dT(VTZ) - dT(VDZ))
EXTRAP_ELEMENTS = set("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar Ca Kr".split())      # elements in the larger-basis tests
FEW = 10                                                         # warn if an element is in fewer training molecules than this


def training_counts():
    """{element: number of training molecules}, written by update_networks.py"""
    p = os.path.join(HERE, "training_elements.json"); return json.load(open(p)) if os.path.exists(p) else {}


def read(path):
    """One CFOUR output -> dict, or an error text."""
    if not os.path.exists(path): return "file not found: " + path
    r = P.parse_output(path); geo = r.get("geometry"); kw = r.get("keywords") or {}
    if "did not converge" in open(path, errors="replace").read(): return "iterations did not converge, the energies can't be used: " + path
    if r.get("E_final") is None: return "not finished: " + path
    if not geo: return "no Cartesian geometry in " + path
    if kw.get("UNITS", "").upper().startswith("BOHR"): geo = [[g[0]] + [x * 0.529177210903 for x in g[1:]] for g in geo]
    c = r.get("control", {}); q = kw.get("CHARGE", c.get("CHARGE", 0)); m = kw.get("MULTI", kw.get("MULTIPLICITY", c.get("MULTIPLICTY", 1)))
    out = {k: r.get(k) for k in COLS}
    out.update(geo=[[g[0].capitalize()] + g[1:] for g in geo], charge=int(q), mult=int(m), calc=kw.get("CALC", ""), n_basis=r.get("n_basis"),
               basis=" ".join(sorted({b for v in (r.get("basis") or {}).values() for b in v})).upper() + " " + kw.get("BASIS", "").upper())
    return out


def dist(g):
    x = np.array([a[1:] for a in g], float); return np.linalg.norm(x[:, None] - x[None], axis=-1)


def problems(t, dp=None, dt=None):
    """(fatal, warnings)"""
    bad, warn = [], []; el = {a[0] for a in t["geo"]}
    if el - set(N.ELEMENTS): bad.append("elements the networks don't know: " + " ".join(sorted(el - set(N.ELEMENTS))))
    if any(t[k] is None for k in ("E_corr_mp2", "E_corr_ccsd", "dE_(T)", "dE_[T]", "E_ccsd(t)")): bad.append("the first output is not a complete CCSD(T) calculation")
    if "PVDZ" in t["basis"]: bad.append("the first output must be cc-pVTZ, this one is cc-pVDZ")
    if not t["n_frozen_core"] and el - {"H", "He"}: warn.append("no frozen-core orbitals found; the networks were trained with a frozen core")
    count = training_counts(); rare = sorted(x for x in el if count and count.get(x, 0) < FEW)
    if rare: warn.append("few training molecules with " + ", ".join(f"{x} ({count.get(x, 0)})" for x in rare))
    if t["S2"] is not None and abs(t["S2"] - (t["mult"] ** 2 - 1) / 4) > 0.4: warn.append(f"strong spin contamination, <S2> = {t['S2']:.2f}")
    if dp is None: return bad, warn
    for x, n in ((dp, "CCSD(T)"), (dt, "CCSDT")):
        if "PVTZ" in x["basis"]: bad.append(f"the second pair must be cc-pVDZ, the {n} output is cc-pVTZ")
        a, b = dist(t["geo"]), dist(x["geo"])
        if [g[0] for g in x["geo"]] != [g[0] for g in t["geo"]] or a.shape != b.shape or np.abs(a - b).max() > 1e-3: bad.append(f"different molecule or geometry in the cc-pVDZ {n} output")
        if (x["charge"], x["mult"]) != (t["charge"], t["mult"]): bad.append(f"different charge or multiplicity in the cc-pVDZ {n} output")
    if dp["dE_(T)"] is None or dp["dE_[T]"] is None or dp["E_ccsd(t)"] is None: bad.append("the first cc-pVDZ output is not CCSD(T)")
    if "CCSDT" not in dt["calc"].upper(): bad.append("the second cc-pVDZ output is not CCSDT")
    if abs(dp["E_scf"] - dt["E_scf"]) > 1e-6: bad.append(f"CCSD(T) and CCSDT in cc-pVDZ have different SCF states ({dp['E_scf']:.6f} and {dt['E_scf']:.6f} Eh)")
    if None not in (t["S2"], dp["S2"]) and abs(t["S2"] - dp["S2"]) > 0.1: warn.append(f"<S2> differs between cc-pVTZ ({t['S2']:.2f}) and cc-pVDZ ({dp['S2']:.2f}): maybe not the same SCF state")
    return bad, warn


def batch(rows, dz=None):
    """The object the networks read: features and neighbour lists of all molecules."""
    d = pd.DataFrame([{k: r[k] for k in COLS + ["charge", "mult"]} for r in rows]).astype(float); f = N.mol_features(d); n = len(d)
    ga = d.lumo_alpha - d.homo_alpha; f["gap"] = np.minimum(ga, (d.lumo_beta - d.homo_beta).fillna(ga)).fillna(0.5)
    Z = np.array([N.ELEMENTS.index(a[0]) for r in rows for a in r["geo"]]); X = np.array([a[1:] for r in rows for a in r["geo"]], float)
    owner = np.repeat(np.arange(n), [len(r["geo"]) for r in rows]); t = lambda a: torch.as_tensor(np.array(a), dtype=torch.float32)
    T, F, M = f["T"].values * K, f["E5ST"].values * K, f["dMP2"].values * K
    D = types.SimpleNamespace(n=n, T=T, F=F, g=N.graph(Z, X, owner, dict(rc=5.0), "cpu"), inv_cnt=t(1 / np.bincount(owner, minlength=n)), Tt=t(T), E5t=t(F),
                              Qt=t(d.charge.values), Ut=t(d.mult.values - 1), Mold=N.intensive(f, np.zeros(n))[:, 1:])
    if dz:
        z = pd.DataFrame([dict(y=(b["E_final"] - a["E_ccsd(t)"]) * K, T=a["dE_(T)"] * K, F=(a["dE_(T)"] - a["dE_[T]"]) * K, M=(a["E_corr_mp2"] - a["E_corr_ccsd"]) * K) for a, b in dz])
        ne = f.n_val_el.clip(lower=1).values[:, None]; ok = np.abs(T) > 1e-6; rat = np.where(ok, 1 / np.where(ok, T, 1), 0)
        D.X = np.c_[z.y, M, T, F, T - z["T"], M - z.M, F - z.F]; D.Mdz = np.c_[D.Mold, D.X[:, [0, 4, 5, 6]] / ne, D.X[:, 0] * rat, z["T"] * rat]
    return D


def noccsdt(D):
    ck = torch.load(os.path.join(HERE, "nn_noccsdt.pt"), weights_only=False)
    M = torch.as_tensor(np.clip((D.Mold - ck["M_mean"]) / ck["M_std"], -6, 6), dtype=torch.float32); out = []
    for s in ck["states"]:
        net = A.Net(ck["cfg"], M.shape[1]); net.load_state_dict(s)
        with torch.no_grad(): out.append(net(D, M, None).numpy())
    return np.mean(out, 0)


def withdz(D):
    ck = torch.load(os.path.join(HERE, "nn_dz_final.pt"), weights_only=False); X = torch.as_tensor(D.X, dtype=torch.float32); out = {"linear": D.X @ ck["lin"]}
    for m in ("dz_aim", "dz_painn"):
        p = []
        for s in ck["states"][m]:
            M = torch.as_tensor(np.clip((D.Mdz - s["mean"]) / s["std"], -6, 6), dtype=torch.float32); net = DZ.Net(s["cfg"], M.shape[1], s["b"], s["s"]); net.load_state_dict(s["state"])
            with torch.no_grad(): p.append(net(D, M, X).numpy())
        out[m] = np.mean(p, 0)
    return out


def extrapolate(r):
    """Fill in dT_extrap where dT and a usable dT(cc-pVDZ) exist. Outputs that did not converge never get this far."""
    if r["method"] == "no triples": r["dT_extrap"] = 0.0; return
    if "_dz" not in r: return
    a, b = r["_t"]["S2"], r["_dz"][0]["S2"]
    if None not in (a, b) and abs(a - b) > 0.1: r["_w"].append("not extrapolated, because <S2> differs"); return
    r["dT_extrap"] = r["dT"] + A_EXTRAP * (r["dT"] - r["dT_dz"]); new = sorted({g[0] for g in r["_t"]["geo"]} - EXTRAP_ELEMENTS)
    if new: r["_w"].append("extrapolation not tested for " + ", ".join(new))


def predict(jobs, limit=0.05, t2=0.12):
    """jobs: list of (name, cc-pVTZ CCSD(T) output, None or (cc-pVDZ CCSD(T) output, cc-pVDZ CCSDT output)) -> DataFrame"""
    R = []; good = []; good_dz = []
    for name, tz, dz in jobs:
        r = dict(name=name, dT=np.nan, dT_extrap=np.nan, method="", ratio=np.nan, max_t2=np.nan, dT_no_ccsdt=np.nan, dT_dz=np.nan, linear=np.nan, dz_aim=np.nan, dz_painn=np.nan, E_ccsdt=np.nan, notes=""); R.append(r)
        t = read(tz)
        if isinstance(t, str): r["notes"] = "ERROR " + t; continue
        bad, warn = problems(t)
        if bad: r["notes"] = "ERROR " + "; ".join(bad); continue
        T = t["dE_(T)"]; r["ratio"] = abs((T - t["dE_[T]"]) / T) if abs(T) > 1e-9 else 0.0; r["max_t2"] = t["max_abs_t2"] if t["max_abs_t2"] is not None else np.nan; r["_t"] = t; r["_w"] = warn; good.append(r)
        if dz:
            p, q = map(read, dz); e = [x for x in (p, q) if isinstance(x, str)]
            if not e: e, r["_w"] = problems(t, p, q)
            if e: r["_e"] = "; ".join(e); continue
            r["_dz"] = (p, q); good_dz.append(r)
    if good:
        for r, v in zip(good, noccsdt(batch([r["_t"] for r in good]))): r["dT_no_ccsdt"] = v
    if good_dz:
        D = batch([r["_t"] for r in good_dz], [r["_dz"] for r in good_dz]); o = withdz(D)
        for i, r in enumerate(good_dz):
            r.update(dT_dz=D.X[i, 0], **{k: v[i] for k, v in o.items()}); r["dT"] = (r["dz_aim"] + r["dz_painn"]) / 2; r["method"] = "networks with CCSDT/cc-pVDZ"
            if abs(r["dz_aim"] - r["dz_painn"]) > 0.05: r["_w"].append("the two networks differ by more than 0.05")
            if abs(r["dT"] - r["linear"]) > 0.6: r["_w"].append("far from the linear fit, check the outputs")
    for r in good:
        if r["_t"]["dE_(T)"] is not None and abs(r["_t"]["dE_(T)"]) < 1e-9: r["dT"], r["method"] = 0.0, "no triples"
        elif not r["method"] and "_e" in r: r["notes"] = "ERROR " + r["_e"]; continue
        elif not r["method"] and r["ratio"] <= limit and not r["max_t2"] > t2: r["dT"], r["method"] = r["dT_no_ccsdt"], "network without CCSDT"
        elif not r["method"]: r["method"] = "CCSDT/cc-pVDZ NEEDED"
        extrapolate(r)
        if np.isfinite(r["dT"]): r["E_ccsdt"] = r["_t"]["E_ccsd(t)"] + r["dT"] / K
        r["notes"] = "; ".join(r["_w"])
    return pd.DataFrame([{k: v for k, v in r.items() if k[0] != "_"} for r in R])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tz", nargs="+", help="CCSD(T)/cc-pVTZ output(s) or a folder"); p.add_argument("--dz", nargs=2, metavar=("CCSD_T", "CCSDT")); p.add_argument("--csv"); p.add_argument("--limit", type=float, default=0.05); p.add_argument("--t2", type=float, default=0.12)
    a = p.parse_args(); torch.set_num_threads(min(4, os.cpu_count() or 1)); base = lambda f: os.path.basename(f)[:-4] if f.endswith(".out") else os.path.basename(f)
    files = [f for t in a.tz for f in (sorted(glob.glob(os.path.join(t, "*.out"))) if os.path.isdir(t) else [t])]
    if not files: sys.exit("no .out files found")
    if a.dz and os.path.isdir(a.dz[0]) != os.path.isdir(a.dz[1]): sys.exit("--dz needs two files or two folders")
    if a.dz and not os.path.isdir(a.dz[0]) and len(files) != 1: sys.exit("with several molecules --dz needs two folders")
    def pair(f):
        if not a.dz: return None
        if not os.path.isdir(a.dz[0]): return tuple(a.dz)
        q = tuple(os.path.join(x, os.path.basename(f)) for x in a.dz); return q if any(map(os.path.exists, q)) else None
    r = predict([(base(f), f, pair(f)) for f in files], a.limit, a.t2)
    if a.csv: r.to_csv(a.csv, index=False)
    if len(r) == 1:
        for k, v in r.iloc[0].items():
            if isinstance(v, str) and v or not isinstance(v, str) and np.isfinite(v): print(f"{k:12s} {v if isinstance(v, str) else format(v, '.8f' if k == 'E_ccsdt' else '.3f')}")
    else: print(r.drop(columns=["E_ccsdt"]).round(3).to_string(index=False, na_rep="-"))
    if r.dT_extrap.notna().any(): print("\ndT_extrap: for energy differences. For a single molecule with S, Cl, Ar or Kr it is about 0.06 too negative")
    if (r.method == "CCSDT/cc-pVDZ NEEDED").any(): print(f"\nratio above {a.limit} or T2 above {a.t2}: run CCSD(T) and CCSDT in cc-pVDZ for these and give both outputs with --dz")
