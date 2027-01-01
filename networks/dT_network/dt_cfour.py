#!/usr/bin/env python3
"""dT = E(CCSDT) - E(CCSD(T)) in cc-pVTZ from a neural network or from LIN/DZ, with CFOUR for the expensive steps.

  python dt_cfour.py inputs  water.xyz --memory 16      1. writes water_cfour/ with one folder per CFOUR calculation
  bash water_cfour/run.sh                               2. runs CFOUR (needs xcfour in the PATH), one after the other
  python dt_cfour.py predict water_cfour                3. checks the outputs, (T) energy per atom with PySCF, network

Charge and multiplicity: --charge -1 --mult 2 in step 1. Without CCSDT: --model NN/0 in step 1.
Linear expression, no neural network: --model LIN/DZ in step 1, or in step 3 if the calculations were made for NN/DZ.
On a cluster, run step 2 and step 3 in batch jobs."""
import argparse
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CALC = {"CCSD_T_TZ": ("CCSD(T)", "cc-pVTZ"), "CCSD_T_DZ": ("CCSD(T)", "cc-pVDZ"), "CCSDT_DZ": ("CCSDT", "cc-pVDZ")}
RUN = """#!/bin/bash
# runs the CFOUR calculations of this folder one after the other; finished ones are skipped
command -v xcfour > /dev/null || { echo "xcfour is not in the PATH"; exit 1; }
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-%d}
cd "$(dirname "$0")" || exit 1
for d in %s; do
  grep -q "final electronic energy is" $d/output.txt 2> /dev/null && { echo "$d: already done"; continue; }
  echo "$d ..."
  ( cd $d && find . -type f ! -name ZMAT ! -name GENBAS -delete && xcfour > output.txt 2>&1 )
  grep -q "final electronic energy is" $d/output.txt && echo "  finished" || echo "  FAILED, see $d/output.txt"
done
"""


def dropmo(numbers):
    """[1, 2, 3, 5, 6] -> 1>3-5>6"""
    r = []
    for i in numbers:
        if r and i == r[-1][1] + 1:
            r[-1][1] = i
        else:
            r.append([i, i])
    return "-".join(str(a) if a == b else f"{a}>{b}" for a, b in r)


def zmat(m, calc, basis, memory, extra, core):
    names = {"cc-pVTZ": "cc-pVTZnoDonH", "cc-pVDZ": "cc-pVDZnoPonH"}
    key = [f"CALC={calc}", "BASIS=SPECIAL", "SPHERICAL=ON", f"CHARGE={m.charge}", f"MULTI={m.mult}"]
    key += (["REFERENCE=UHF"] if m.uhf else []) + extra
    key += ["CC_PROG=NCC", "CC_MAXCYC=150", "SCF_CONV=9", f"CC_CONV={7 if calc == 'CCSDT' else 9}", "LINEQ_CONV=8",
            *(["FROZEN_CORE=OFF", "DROPMO=" + dropmo(core)] if core else ["FROZEN_CORE=ON"]), "COORD=CARTESIAN", f"MEMORY={memory:g},MEM_UNIT=GB"]
    return ("Jobfile\n" + "".join("%-2s %15.10f %15.10f %15.10f\n" % tuple(a) for a in m.atoms) + "\n*CFOUR("
            + "\n".join(key) + ")\n\n" + "".join(f"{a[0]}:{names[basis] if a[0] == 'H' else basis}\n" for a in m.atoms) + "\n")


def inputs(a):
    import core as C
    m = C.Molecule(a.xyz, a.charge, a.mult)
    if m.n_corr <= 2:
        sys.exit("At most 2 correlated electrons: CCSD is exact and dT = 0. No calculation is needed.")
    out = a.out or m.name + "_cfour"
    todo = [d for d in CALC if a.model != "NN/0" or d == "CCSD_T_TZ"]
    done = [d for d in todo if os.path.exists(f"{out}/{d}/output.txt")]
    if done:
        sys.exit(f"{out} already has CFOUR outputs ({', '.join(done)}). Remove them first, or choose another folder with --out.")
    core = {}
    if len(m.atoms) > 1 and {x[0] for x in m.atoms} & {"Na", "Mg", "K", "Ca"}:
        # the outer core orbitals of these atoms can lie above 2s of O, F or Ne; CFOUR would then freeze the wrong ones
        print("Metal atoms: looking with PySCF which orbitals are core orbitals ...", flush=True)
        for b, (mf, _, _) in C.lowest_scf(m, {b: m.build(b, 4) for b in {CALC[d][1] for d in todo}}, a.s2).items():
            f, _ = C.core_orbitals(m, mf)
            if any(x != f[0] for x in f):
                sys.exit(f"{b}: the core orbitals have other numbers for alpha and beta. CFOUR cannot do this, use dt_pyscf.py")
            if f[0] != list(range(1, m.n_frozen + 1)):
                core[b] = f[0]
                print(f"  {b}: DROPMO={dropmo(f[0])}")
    for d in todo:
        os.makedirs(f"{out}/{d}", exist_ok=True)
        shutil.copy(HERE + "/GENBAS", f"{out}/{d}/GENBAS")
        with open(f"{out}/{d}/ZMAT", "w") as fh:
            fh.write(zmat(m, *CALC[d], a.memory, [x for x in a.extra.split(",") if x], core.get(CALC[d][1])))
    with open(out + "/molecule.json", "w") as fh:
        json.dump(dict(name=m.name, model=a.model, **m.key()), fh, indent=1)
    shutil.copy(a.xyz, out + "/geometry.xyz")
    with open(out + "/run.sh", "w") as fh:
        fh.write(RUN % (a.threads, " ".join(todo)))
    print(f"{out}: {len(todo)} CFOUR inputs written ({', '.join(todo)}).\nNext:  bash {out}/run.sh\nThen:  python {sys.argv[0]} predict {out}")


def read(path, m):
    """energies of one CFOUR output"""
    sys.path.insert(0, HERE + "/network")
    import cfour_parse
    if not os.path.exists(path):
        sys.exit(f"{path} does not exist. Run CFOUR first (bash run.sh).")
    text = open(path, errors="replace").read()
    r = cfour_parse.parse_output(path)
    if r.get("E_final") is None or "did not converge" in text:
        sys.exit(f"{path}: this calculation did not finish or did not converge")
    # numbers of the frozen orbitals, from the orbital list of xncc (one list per spin)
    r["frozen"] = [sorted(int(x) for x in re.findall(r"----\s*\(\s*(\d+)\)", b))
                   for b in re.findall(r"^Frozen core:\s*\n\s*\n(.*?)^Occupied:", text, re.S | re.M)]
    n = {len(x) for x in r["frozen"]} or {r.get("n_frozen_core") or 0}
    if n != {m.n_frozen}:
        sys.exit(f"{path}: CFOUR froze {' or '.join(map(str, n))} orbitals, the training data have {m.n_frozen}")
    g = r["geometry"]
    if len(g) != len(m.atoms) or any(x[0].capitalize() != y[0] or max(abs(p - q) for p, q in zip(x[1:], y[1:])) > 1e-6 for x, y in zip(g, m.atoms)):
        sys.exit(f"{path}: the geometry is not the one in molecule.json")
    return r


def predict(a):
    import core as C
    d = a.folder.rstrip("/")
    j = json.load(open(d + "/molecule.json"))
    m = C.Molecule(d + "/geometry.xyz", j["charge"], j["mult"])
    m.name, m.atoms = j["name"], j["atoms"]
    model = a.model or j["model"]
    todo = [k for k in CALC if os.path.isdir(f"{d}/{k}")]
    if model != "NN/0" and len(todo) < 3:
        sys.exit(f"{model} needs the folders {', '.join(CALC)}; {d} has only {', '.join(todo)}.")
    R = {k: read(f"{d}/{k}/output.txt", m) for k in todo}
    C.say(f"{m.name}: {len(todo)} CFOUR outputs read")
    if "CCSDT_DZ" in R and abs(R["CCSD_T_DZ"]["E_scf"] - R["CCSDT_DZ"]["E_scf"]) > 1e-6:
        sys.exit("The CCSD(T) and the CCSDT calculation in cc-pVDZ have different SCF energies: two different states.")
    need = {CALC[k][1]: R[k]["E_scf"] for k in todo}
    C.say("SCF check with PySCF: looking for the lowest state")
    best = C.lowest_scf(m, {b: m.build(b, a.memory) for b in need}, a.s2)
    warn = C.scf_checks(m, best)
    for b, e in need.items():
        x = (e - best[b][0].e_tot) * C.KCAL
        if abs(x) > 0.01:
            t = (f"{b}: the SCF energy of CFOUR ({e:.8f}) is {abs(x):.2f} kcal/mol {'above' if x > 0 else 'below'} the "
                 f"one of PySCF ({best[b][0].e_tot:.8f}).\n")
            sys.exit(t + ("CFOUR is in a wrong SCF state. Run it again in the lowest state." if x > 0 else
                          "PySCF did not find the state of CFOUR, so the result cannot be checked."))
    for k in todo:
        f = C.core_orbitals(m, best[CALC[k][1]][0])[0]
        if R[k]["frozen"] and any(x != f[i] for i, x in enumerate(R[k]["frozen"])):
            sys.exit(f"{d}/{k}: CFOUR froze the orbitals {dropmo(R[k]['frozen'][0])}, but the core orbitals are {dropmo(f[0])}.\n"
                     f"Run it again with FROZEN_CORE=OFF and DROPMO={dropmo(f[0])} in the ZMAT file.")
    if not m.uhf:
        x = C.rhf_is_multireference(best["cc-pVTZ"][0].mol, best["cc-pVTZ"][0])
        if x > 1.0:
            warn.append(f"an unrestricted solution lies {x:.1f} kcal/mol below RHF: possible multireference character")
    r = R["CCSD_T_TZ"]
    if model != "LIN/DZ":                                          # LIN/DZ needs only the total energies
        C.say("(T) energy per atom with PySCF ...")
        tz = C.ccsd_t(m, best["cc-pVTZ"][0], 1 if sys.platform == "darwin" else a.threads)
        e = tz["energies"]
        C.say(f"  {tz['seconds']} s")
        for x, y in (("E_corr_ccsd", "E_corr_ccsd"), ("E_T", "dE_(T)")):
            if abs(e[x] - r[y]) > 1e-5:
                sys.exit(f"{y} of CFOUR ({r[y]:.7f}) and PySCF ({e[x]:.7f}) are different. Same geometry, basis set and frozen core?")
    dz = None

    def terms(c):
        return {"E_corr_mp2": c["E_corr_mp2"], "E_corr_ccsd": c["E_corr_ccsd"], "E_T": c["dE_(T)"], "E_T4": c["dE_[T]"], "E_ccsd(t)": c["E_final"]}

    if model != "NN/0":
        dz = {**terms(R["CCSD_T_DZ"]), "E_ccsdt": R["CCSDT_DZ"]["E_final"]}
    dT = C.lin_dz(terms(r), dz) if model == "LIN/DZ" else C.network(m, tz, dz, model)
    out = dict(molecule=m.key(), model=model, dT_TZ_kcal=dT, E_CCSD_T_TZ=r["E_final"],
               E_CCSDT_TZ_estimate=r["E_final"] + dT / C.KCAL, warnings=warn)
    C.say("")
    if dz:
        out["dT_DZ_kcal"] = C.KCAL * (dz["E_ccsdt"] - dz["E_ccsd(t)"])
        C.say(f"dT in cc-pVDZ, calculated      {out['dT_DZ_kcal']:10.4f} kcal/mol")
    C.say(f"dT in cc-pVTZ, {model + ('' if model == 'LIN/DZ' else ' network'):<13s}   {dT:10.4f} kcal/mol")
    C.say(f"E(CCSD(T)/cc-pVTZ)             {out['E_CCSD_T_TZ']:.8f} Hartree")
    C.say(f"E(CCSD(T)/cc-pVTZ) + dT        {out['E_CCSDT_TZ_estimate']:.8f} Hartree")
    for w in warn:
        C.say("WARNING: " + w)
    json.dump(out, open(d + "/result.json", "w"), indent=1)


def main():
    cores = len(getattr(os, "sched_getaffinity", lambda _: range(os.cpu_count()))(0))
    cores = int(os.environ.get("OMP_NUM_THREADS", 0)) or cores
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("inputs", help="write the CFOUR inputs")
    q.add_argument("xyz")
    q.add_argument("--charge", type=int, default=0)
    q.add_argument("--mult", type=int, default=1, help="multiplicity: 1 singlet, 2 doublet, 3 triplet ...")
    q.add_argument("--model", choices=["NN/DZ", "NN/0", "LIN/DZ"], default="NN/DZ")
    q.add_argument("--memory", type=float, default=8, help="memory for CFOUR in GB (default 8)")
    q.add_argument("--extra", default="", help='more CFOUR keywords, for example "SYMMETRY=OFF,SCF_MAXCYC=1000"')
    q.add_argument("--out", help="folder (default <name>_cfour)")
    q = s.add_parser("predict", help="read the CFOUR outputs and run the network")
    q.add_argument("folder")
    q.add_argument("--model", choices=["NN/DZ", "NN/0", "LIN/DZ"], help="default: the one chosen with inputs")
    q.add_argument("--memory", type=float, default=8, help="memory for PySCF in GB (default 8)")
    for q in s.choices.values():
        q.add_argument("--s2", type=float, help="use the lowest SCF solution with this <S^2> instead of the lowest one of all")
        q.add_argument("--threads", type=int, default=cores, help=f"number of cores (default {cores})")
    a = p.parse_args()
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):       # before numpy is loaded
        os.environ[v] = str(a.threads)
    inputs(a) if a.cmd == "inputs" else predict(a)


if __name__ == "__main__":
    main()
