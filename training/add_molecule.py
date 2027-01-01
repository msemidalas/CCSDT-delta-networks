#!/usr/bin/env python3
"""Add a molecule of your own to the training data.

  1. python ../networks/dT_network/dt_pyscf.py mol.xyz            CCSD(T) in both basis sets and CCSDT/cc-pVDZ; writes mol_dT/steps.json
  2. calculate the total CCSDT/cc-pVTZ energy with any program: same geometry, SCF state, frozen orbitals and basis set
     (cc-pVTZ without d functions on hydrogen, see ../networks/dT_network/GENBAS and basis.json)
  3. python add_molecule.py mol_dT/steps.json --name MY_mol --ccsdt_tz -76.123456789 --scf_tz -76.012345678

The new rows go to the files in data/. Keep a copy of that folder. Then: python train.py check, python train.py fit."""
import argparse, csv, json, os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"); KCAL = 627.509474
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("steps"); p.add_argument("--name", required=True)
p.add_argument("--ccsdt_tz", type=float, required=True, help="total CCSDT/cc-pVTZ energy, hartree"); p.add_argument("--scf_tz", type=float, required=True, help="SCF energy of that calculation, hartree"); a = p.parse_args()
S = json.load(open(a.steps)); m = S["molecule"]; el = [x[0] for x in m["atoms"]]
if any(k not in S for k in ("CCSD(T)/cc-pVTZ", "CCSD(T)/cc-pVDZ", "CCSDT/cc-pVDZ")): sys.exit("steps.json is not complete: run dt_pyscf.py with the model NN/DZ (the default) to the end")
t, z = S["CCSD(T)/cc-pVTZ"], S["CCSD(T)/cc-pVDZ"]["energies"]; e = t["energies"]; zt = S["CCSDT/cc-pVDZ"]["E_ccsdt"]
if abs(a.scf_tz - e["E_scf"]) > 1e-5: sys.exit(f"The SCF energies differ: {a.scf_tz:.8f} and {e['E_scf']:.8f} (PySCF). Another SCF state, geometry or basis set?")
Z = dict(H=1, He=2, Li=3, Be=4, B=5, C=6, N=7, O=8, F=9, Ne=10, Na=11, Mg=12, Al=13, Si=14, P=15, S=16, Cl=17, Ar=18, K=19, Ca=20, Kr=36)
core = lambda n: 0 if n <= 2 else 1 if n <= 10 else 5 if n <= 18 else 9 if n <= 20 else 14
n = sum(Z[x] for x in el) - m["charge"]; dT = a.ccsdt_tz - e["E_ccsd(t)"]
G = json.load(open(D + "/geometries_final.json"))
if a.name in G: sys.exit(a.name + " is already in the data")
row = {"name": a.name, "formula": "".join(sorted(el)), "n_atoms": len(el), "n_heavy": sum(x != "H" for x in el), "charge": m["charge"], "mult": m["mult"], "reference": "UHF" if m["mult"] > 1 else "RHF",
       "E_ccsd(t)": e["E_ccsd(t)"], "E_ccsdt": a.ccsdt_tz, "dT_Eh": dT, "dT_kcal": dT * KCAL, "E_scf": e["E_scf"], "E_corr_mp2": e["E_corr_mp2"], "E_corr_ccsd": e["E_corr_ccsd"], "dE_[T]": e["E_T4"], "dE_(T)": e["E_T"],
       "E5_ST": e["E_T"] - e["E_T4"], "n_frozen_core": sum(core(Z[x]) for x in el), "n_occ_alpha": (n + m["mult"] - 1) // 2, "n_occ_beta": (n - m["mult"] + 1) // 2}
dz = {"name": a.name, "dT_dz_kcal": (zt - z["E_ccsd(t)"]) * KCAL, "dT_tz_kcal": dT * KCAL, "E_scf": z["E_scf"], "E_corr_mp2": z["E_corr_mp2"], "E_corr_ccsd": z["E_corr_ccsd"], "dE_[T]": z["E_T4"], "dE_(T)": z["E_T"],
      "E_ccsd(t)": z["E_ccsd(t)"], "E_ccsdt": zt}
def append(f, rows):
    s = open(f"{D}/{f}", newline="").read(); h = next(csv.reader([s.split("\n", 1)[0].strip()]))
    with open(f"{D}/{f}", "a", newline="") as o:
        if not s.endswith("\n"): o.write("\n")
        w = csv.DictWriter(o, h, extrasaction="ignore", lineterminator="\n"); [w.writerow(r) for r in rows]
append("dataset_final.csv", [row]); append("dT_ccpvdz_cfour.csv", [dz])
append("all_t_atoms.csv", [{"name": a.name, "atom": i, "el": x, **{k: v[i] for k, v in t["atoms"].items()}} for i, x in enumerate(el)])
append("all_pops.csv", [{"name": a.name, "atom": i, "el": x, "pop_a": t["pop_a"][i], "pop_b": t["pop_b"][i]} for i, x in enumerate(el)])
G[a.name] = {"geometry": m["atoms"], "charge": str(m["charge"]), "mult": str(m["mult"])}; json.dump(G, open(D + "/geometries_final.json", "w"))
print(f"{a.name} added: dT(TZ) {dT * KCAL:.4f}, dT(DZ) {dz['dT_dz_kcal']:.4f} kcal/mol")
