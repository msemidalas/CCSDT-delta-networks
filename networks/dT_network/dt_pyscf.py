#!/usr/bin/env python3
"""dT = E(CCSDT) - E(CCSD(T)) in cc-pVTZ from a neural network or from LIN/DZ. Everything is calculated with PySCF.

  python dt_pyscf.py water.xyz
  python dt_pyscf.py nh2.xyz --mult 2
  python dt_pyscf.py cn-.xyz --charge -1 --threads 16 --memory 60
  python dt_pyscf.py water.xyz --model NN/0          no CCSDT at all: faster, less accurate
  python dt_pyscf.py water.xyz --model LIN/DZ        linear expression, no neural network

The xyz file is in Angstrom. Results: the screen and <name>_dT/result.json. A run that was stopped continues with the
steps that are not finished when you give the same command again."""
import argparse
import json
import os
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("xyz")
    p.add_argument("--charge", type=int, default=0)
    p.add_argument("--mult", type=int, default=1, help="multiplicity: 1 singlet, 2 doublet, 3 triplet ...")
    p.add_argument("--model", choices=["NN/DZ", "NN/0", "LIN/DZ"], default="NN/DZ")
    p.add_argument("--threads", type=int, default=0, help="number of cores (default: OMP_NUM_THREADS, or all cores)")
    p.add_argument("--memory", type=float, default=8, help="memory for PySCF in GB (default 8)")
    p.add_argument("--s2", type=float, help="use the lowest SCF solution with this <S^2> instead of the lowest one of all")
    p.add_argument("--out", help="folder for the results (default <name>_dT)")
    a = p.parse_args()
    n = a.threads or int(os.environ.get("OMP_NUM_THREADS", 0)) or len(getattr(os, "sched_getaffinity", lambda _: range(os.cpu_count()))(0))
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):       # before numpy is loaded
        os.environ[v] = str(n)
    import core as C
    C.say(f"cores: {n}   memory: {a.memory:g} GB")
    m = C.Molecule(a.xyz, a.charge, a.mult)
    out = a.out or m.name + "_dT"
    os.makedirs(out, exist_ok=True)
    f = os.path.join(out, "steps.json")
    S = json.load(open(f)) if os.path.exists(f) else {}
    if S.get("molecule") != m.key() or S.get("s2") != a.s2:
        S = {"molecule": m.key(), "s2": a.s2}

    def save():
        json.dump(S, open(f + ".tmp", "w"), indent=1)
        os.replace(f + ".tmp", f)

    C.say(f"{m.name}: {len(m.atoms)} atoms, charge {m.charge}, multiplicity {m.mult}, {'UHF' if m.uhf else 'RHF'}, "
          f"{m.n_frozen} frozen orbitals, {m.n_corr} correlated electrons")
    if m.n_corr <= 2:
        C.say("\nAt most 2 correlated electrons: CCSD is exact and dT = 0.")
        json.dump(dict(molecule=m.key(), model=a.model, dT_TZ_kcal=0.0), open(os.path.join(out, "result.json"), "w"), indent=1)
        return
    need = ["cc-pVTZ"] + (["cc-pVDZ"] if a.model != "NN/0" else [])
    steps = [("CCSD(T)/" + b, b) for b in need] + ([("CCSDT/cc-pVDZ", "cc-pVDZ")] if a.model != "NN/0" else [])
    if any(s not in S for s, _ in steps) or "warnings" not in S or set(need) - set(S.get("scf_basis", [])):
        t = time.time()
        C.say("\nSCF: looking for the lowest state")
        best = C.lowest_scf(m, {b: m.build(b, a.memory) for b in need}, a.s2)
        S["warnings"] = C.scf_checks(m, best)
        if not m.uhf:
            d = C.rhf_is_multireference(best["cc-pVTZ"][0].mol, best["cc-pVTZ"][0])
            if d > 1.0:
                S["warnings"].append(f"an unrestricted solution lies {d:.1f} kcal/mol below RHF: possible multireference character")
        for b in need:                                             # finished steps must belong to the same SCF state
            for s, c in steps:
                if s in S and c == b and abs(S[s]["E_scf"] - best[b][0].e_tot) > 1e-6:
                    del S[s]
        S["scf_basis"] = need
        save()
        C.say(f"  {time.time() - t:.0f} s")
        nproc = 1 if sys.platform == "darwin" else n               # forking is not safe with the BLAS of macOS
        for s, b in steps:
            if s in S:
                C.say(f"{s}: already done")
                continue
            C.say(f"{s} ...")
            mf = best[b][0]
            if s.startswith("CCSDT"):
                r = C.ccsdt(m, mf, os.path.join(out, "ccsdt.log"), a.memory)
                C.say(f"  E = {r['E_ccsdt']:.8f}   {r['seconds']} s")
            else:
                r = C.ccsd_t(m, mf, nproc)
                C.say(f"  E = {r['energies']['E_ccsd(t)']:.8f}   {r['seconds']} s")
            S[s] = dict(r, E_scf=float(mf.e_tot))
            save()
    tz, dz = S["CCSD(T)/cc-pVTZ"], None
    if a.model != "NN/0":
        dz = {**S["CCSD(T)/cc-pVDZ"]["energies"], "E_ccsdt": S["CCSDT/cc-pVDZ"]["E_ccsdt"]}
    dT = C.lin_dz(tz["energies"], dz) if a.model == "LIN/DZ" else C.network(m, tz, dz, a.model)
    R = dict(molecule=m.key(), model=a.model, dT_TZ_kcal=dT, E_CCSDT_TZ_estimate=tz["energies"]["E_ccsd(t)"] + dT / C.KCAL,
             E_CCSD_T_TZ=tz["energies"]["E_ccsd(t)"], warnings=S["warnings"])
    C.say("")
    if dz:
        R["dT_DZ_kcal"] = C.KCAL * (dz["E_ccsdt"] - dz["E_ccsd(t)"])
        C.say(f"dT in cc-pVDZ, calculated      {R['dT_DZ_kcal']:10.4f} kcal/mol")
    C.say(f"dT in cc-pVTZ, {a.model + ('' if a.model == 'LIN/DZ' else ' network'):<13s}   {dT:10.4f} kcal/mol")
    C.say(f"E(CCSD(T)/cc-pVTZ)             {R['E_CCSD_T_TZ']:.8f} Hartree")
    C.say(f"E(CCSD(T)/cc-pVTZ) + dT        {R['E_CCSDT_TZ_estimate']:.8f} Hartree")
    for w in S["warnings"]:
        C.say("WARNING: " + w)
    json.dump(R, open(os.path.join(out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
