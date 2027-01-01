"""Shared parts of dt_pyscf.py and dt_cfour.py: molecule, SCF, CCSD(T) with energies per atom, CCSDT, network."""
import contextlib
import json
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KCAL = 627.509474
BASIS = json.load(open(os.path.join(HERE, "basis.json")))        # the basis sets of the training data
ELEMENTS = {"H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10, "Na": 11, "Mg": 12,
            "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20, "Kr": 36}
MODELS = {"NN/DZ": "sc_dz", "NN/0": "sc_t"}
# LIN/DZ: the coefficients of dT(DZ), M(TZ), (T)(TZ), E5_ST(TZ), delta (T), delta M, delta E5_ST; delta = TZ - DZ
LIN_DZ = (0.9192728016767173, -0.005542679958965228, -0.025764093764720577, -0.048114590443485754,
          0.03552694421871917, -0.036049779129718545, -0.12887413709607412)


def _old_cpu():
    """x86 processor without AVX2: the library of pytblis can crash there ("Illegal instruction")"""
    try:
        with open("/proc/cpuinfo") as fh:
            flags = next((l.split() for l in fh if l.startswith("flags")), None)
    except OSError:
        return False
    return flags is not None and "avx2" not in flags


if _old_cpu():                                                   # before PySCF is imported: it uses pytblis if it can
    sys.modules["pytblis"] = None


def say(*x):
    print(*x, flush=True)


# ------------------------------------------------------------------------------------------------ the molecule
def frozen_core(el):
    """number of frozen orbitals of one atom"""
    z = ELEMENTS[el]
    return (0 if z <= 2 else 2 if z <= 10 else 10 if z <= 18 else 18 if z <= 20 else 28) // 2


class Molecule:
    def __init__(self, path, charge=0, mult=1):
        lines = open(path).read().splitlines()
        try:
            n = int(lines[0])
            atoms = [l.split()[:4] for l in lines[2:2 + n]]
            self.atoms = [[a[0].capitalize()] + [float(x) for x in a[1:]] for a in atoms]
            assert len(self.atoms) == n and all(len(a) == 4 for a in self.atoms)
        except (ValueError, IndexError, AssertionError):
            sys.exit(f"{path}: not a normal xyz file (number of atoms, comment line, then: element x y z in Angstrom)")
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.charge, self.mult = charge, mult
        bad = sorted({a[0] for a in self.atoms} - set(ELEMENTS))
        if bad:
            sys.exit(f"The network was not trained on: {', '.join(bad)}. Known elements: {' '.join(ELEMENTS)}")
        self.n_el = sum(ELEMENTS[a[0]] for a in self.atoms) - charge
        if mult < 1 or self.n_el < mult - 1 or (self.n_el - mult + 1) % 2:
            sys.exit(f"{self.n_el} electrons and multiplicity {mult} do not fit together")
        self.n_frozen = sum(frozen_core(a[0]) for a in self.atoms)
        self.n_corr = self.n_el - 2 * self.n_frozen                # correlated electrons
        self.uhf = mult > 1

    def key(self):
        return dict(atoms=self.atoms, charge=self.charge, mult=self.mult)

    def build(self, basis, memory_gb):
        from pyscf import gto
        return gto.M(atom=[(a[0], a[1:]) for a in self.atoms], unit="Angstrom", charge=self.charge, spin=self.mult - 1,
                     basis={a[0]: BASIS[basis][a[0]] for a in self.atoms}, symmetry=False, verbose=0,
                     max_memory=int(memory_gb * 1000))


# ------------------------------------------------------------------------------------------------ SCF
def _scf(mol, uhf, guess=None, dm=None):
    """one SCF, followed downhill until it is stable. Returns all solutions on the way: [(mf, stable), ...]"""
    from pyscf import scf

    def solve(dm=None):
        mf = (scf.UHF if uhf else scf.RHF)(mol)
        mf.conv_tol, mf.max_cycle = 1e-11, 200
        if guess and dm is None:
            mf.init_guess = guess
        mf.kernel(dm)
        if not mf.converged:
            mf = mf.newton()
            mf.kernel(mf.mo_coeff, mf.mo_occ)
        return mf

    mf, out = solve(dm), []
    for _ in range(6):
        mo, _, stable, _ = mf.stability(return_status=True)
        out.append((mf, bool(stable)))
        if stable:
            break
        new = solve(mf.make_rdm1(mo, mf.mo_occ))
        if new.e_tot > mf.e_tot - 1e-8:
            break
        mf = new
    return out


def spin2(mf):
    return float(mf.spin_square()[0]) if mf.mo_coeff[0].ndim == 2 else 0.0


def lowest_scf(m, mols, s2=None):
    """Lowest SCF solution for the molecule in every basis set of mols (dict basis -> pyscf molecule).
    Several starts in each basis; the best density is also carried over to the other basis sets.
    s2: take the lowest solution with this <S^2> (+-0.1) instead of the lowest one of all"""
    from pyscf import scf
    found = {b: [] for b in mols}

    import triples as T
    runs = dict.fromkeys(mols, 0)

    def keep(b, solutions):
        runs[b] += 1
        T.progress(f"{b}: SCF run {runs[b]} done")
        for mf, ok in solutions:
            if mf.converged and all(abs(mf.e_tot - x[0].e_tot) > 1e-6 for x in found[b]):
                found[b].append((mf, ok, spin2(mf)))
        found[b].sort(key=lambda x: x[0].e_tot)

    def best(b):
        return next((x for x in found[b] if s2 is None or abs(x[2] - s2) < 0.1), None)

    for b, mol in mols.items():
        for g in ("minao", "atom", "1e") if m.uhf else ("minao", "atom"):
            keep(b, _scf(mol, m.uhf, g))
        if m.uhf:                                                 # start from the ions with one electron less or more
            for dq in (1, -1):
                ion = mol.copy()
                ion.charge, ion.spin = mol.charge + dq, m.mult - 2
                try:
                    ion.build(False, False)
                    keep(b, _scf(mol, True, dm=_scf(ion, True)[-1][0].make_rdm1()))
                except Exception as err:                          # an ion that does not work must not stop the search
                    say(f"  (start from the ion {dq:+d} failed: {err!r})")
    for b in mols:
        for c in mols:
            if b != c and best(c):
                keep(b, _scf(mols[b], m.uhf, dm=scf.addons.project_dm_nr2nr(mols[c], best(c)[0].make_rdm1(), mols[b])))
    T.progress_end()
    for b in mols:
        for mf, ok, x in found[b] if len(found[b]) > 1 else []:
            say(f"  {b}: found E(SCF) = {mf.e_tot:.8f}" + (f"   <S^2> = {x:.3f}" if m.uhf else "") + ("" if ok else "   not stable"))
        if not found[b]:
            sys.exit(f"No SCF converged in {b}. Check the geometry, the charge and the multiplicity.")
        if not best(b):
            sys.exit(f"No SCF solution in {b} has <S^2> = {s2}. Those that were found are listed above.")
    return {b: best(b) for b in mols}


def scf_checks(m, best):
    """report on the SCF solutions; returns the warnings"""
    warn, s2 = [], {}
    s0 = (m.mult - 1) / 2
    for b, (mf, ok, x) in best.items():
        s2[b] = x - s0 * (s0 + 1) if m.uhf else 0.0
        say(f"  {b}: used  E(SCF) = {mf.e_tot:.8f}   {'stable' if ok else 'NOT STABLE'}"
            + (f"   <S^2> = {s2[b] + s0 * (s0 + 1):.3f} (pure spin: {s0 * (s0 + 1):.3f})" if m.uhf else ""))
        core, clear = core_orbitals(m, mf)
        if core[0] != list(range(1, m.n_frozen + 1)):
            say(f"  {b}: frozen orbitals {' '.join(map(str, core[0]))} (chosen by atomic core character)")
        if clear < 0.2:
            warn.append(f"core and valence orbitals are mixed in {b}: the frozen core is not well defined")
        if not ok:
            warn.append(f"the SCF solution in {b} is not stable")
        if s2[b] > 0.15:
            warn.append(f"strong spin contamination in {b} (<S^2> too high by {s2[b]:.2f}): multireference, the result can be poor")
    if len(s2) == 2 and abs(np.diff(list(s2.values()))[0]) > 0.05:
        warn.append("<S^2> is different in the two basis sets: they may be in different electronic states")
    return warn


def rhf_is_multireference(mol, mf):
    """does an unrestricted solution lie below the RHF one? Returns the energy difference in kcal/mol"""
    from pyscf import scf
    n = mol.nelectron // 2
    c = mf.mo_coeff
    if c.shape[1] == n or n == 0:
        return 0.0
    a, b = c[:, :n].copy(), c[:, :n].copy()
    a[:, n - 1], b[:, n - 1] = (c[:, n - 1] + c[:, n]) / 2 ** 0.5, (c[:, n - 1] - c[:, n]) / 2 ** 0.5
    u = scf.UHF(mol)
    u.max_cycle = 200
    u.kernel(np.array([a @ a.T, b @ b.T]))
    return max(0.0, float(mf.e_tot - u.e_tot)) * KCAL if u.converged else 0.0


def core_orbitals(m, mf):
    """Numbers (from 1, in the order of the energies) of the orbitals to freeze, one list per spin, and the clearness.
    They are chosen by their overlap with the core orbitals of the atoms, not by energy: 3p of K and Ca and 2p of Na lie
    above 2s of O, F or Ne in some molecules. The training data were made in the same way."""
    mol, n = mf.mol, m.n_frozen
    spins = range(2 if m.uhf else 1)
    if not n:
        return [[] for _ in spins], 1.0
    # the first contracted functions of cc-pVnZ are the Hartree-Fock orbitals of the atom
    shells = {0: (), 1: ("1s",), 5: ("1s", "2s", "2p"), 9: ("1s", "2s", "2p", "3s", "3p"), 14: ("1s", "2s", "2p", "3s", "3p", "3d")}
    k = [i for i, l in enumerate(mol.ao_labels(fmt=False)) if l[2] in shells[frozen_core(m.atoms[l[0]][0])]]
    assert len(k) == n
    S = mol.intor("int1e_ovlp")
    X = np.linalg.inv(np.linalg.cholesky(S[np.ix_(k, k)])).T
    out, clear = [], 1.0
    for s in spins:
        C, e, o = (x[s] if m.uhf else x for x in (mf.mo_coeff, mf.mo_energy, mf.mo_occ))
        i = np.where(o > 0)[0]
        i = i[np.argsort(e[i])]
        w = ((C[:, i].T @ S[:, k] @ X) ** 2).sum(1)                    # part of each occupied orbital that is atomic core
        j = np.argsort(-w)
        out.append(sorted(int(x) + 1 for x in j[:n]))
        clear = min(clear, float(w[j[n - 1]] - (w[j[n]] if len(j) > n else 0)))
    return out, clear


def sort_orbitals(m, mf):
    """frozen orbitals first, then the other occupied ones, then the virtual ones, so that 'the first n are frozen' is right"""
    core, _ = core_orbitals(m, mf)
    u = m.uhf
    C, e, o = ([np.array(x) for x in (y if u else [y])] for y in (mf.mo_coeff, mf.mo_energy, mf.mo_occ))
    for s in range(len(C)):
        k = np.lexsort((e[s], -o[s]))
        f = [i - 1 for i in core[s]]
        k = np.concatenate([k[f], np.delete(k, f)]).astype(int)
        C[s], e[s], o[s] = C[s][:, k], e[s][k], o[s][k]
    mf = mf.copy()
    mf.mo_coeff, mf.mo_energy, mf.mo_occ = (np.array(C), np.array(e), np.array(o)) if u else (C[0], e[0], o[0])
    return mf


# ------------------------------------------------------------------------------------------------ coupled cluster
def ccsd_t(m, mf, nproc):
    """CCSD(T), frozen core. Returns the energies and the shares of the atoms (Hartree)"""
    from pyscf import cc
    import triples as T
    T.NPROC = nproc
    T.robust_eigh()
    t0 = time.time()
    n, mol = m.n_frozen, mf.mol
    mf = sort_orbitals(m, mf)
    my = cc.CCSD(mf, frozen=n or None)
    my.conv_tol, my.conv_tol_normt, my.max_cycle = 1e-9, 1e-7, 200
    eris = my.ao2mo()
    say("  integrals done, CCSD starts")
    T.run_ccsd(my, eris)
    T.progress_end()
    if not my.converged:
        sys.exit("CCSD did not converge")
    spins = (0, 1) if m.uhf else (0,)
    no = [x.shape[0] for x in my.t1] if m.uhf else [my.t1.shape[0]]
    P = [T.lowdin_projectors(mol, (mf.mo_coeff[s] if m.uhf else mf.mo_coeff)[:, n:n + no[s]]) for s in spins]
    U = [np.eye(k) for k in no]
    X = T.uhf_triples(my.t1, my.t2, eris, U) if m.uhf else {"closed": T.rhf_triples(my.t1, my.t2, eris, U[0])}
    at = {"T_inv": np.zeros(mol.natm), "T4_inv": np.zeros(mol.natm)}
    for case, E in X.items():
        s = {"closed": (0, 0, 0), "aaa": (0,) * 3, "bbb": (1,) * 3, "baa": (1, 0, 0), "abb": (0, 1, 1)}[case]
        for q, name in enumerate(at):
            for ax in range(3):
                at[name] += np.einsum("Ail,il->A", P[s[ax]], E[4 * q + 1 + ax]) / 3
    at["E5_ST_inv"] = at["T_inv"] - at["T4_inv"]
    at.update(_pair_shares(m, my, eris, P))
    pop = [np.einsum("Aii->A", p) for p in P] * (1 if m.uhf else 2)
    e = dict(E_scf=float(mf.e_tot), E_corr_mp2=float(my.emp2), E_corr_ccsd=float(my.e_corr),
             E_T=float(sum(x[0].sum() for x in X.values())), E_T4=float(sum(x[4].sum() for x in X.values())))
    e["E_ccsd(t)"] = e["E_scf"] + e["E_corr_ccsd"] + e["E_T"]
    d = max(abs(at["T_inv"].sum() - e["E_T"]), abs(at["T4_inv"].sum() - e["E_T4"]),
            abs(at["MP2_inv"].sum() - e["E_corr_mp2"]), abs(at["CCSD_inv"].sum() - e["E_corr_ccsd"]))
    if d > 1e-6:
        sys.exit(f"The energies per atom do not add up to the total energy (difference {d:.1e} Eh). Please report this molecule.")
    return dict(energies=e, atoms={k: v.tolist() for k, v in at.items()}, pop_a=pop[0].tolist(), pop_b=pop[1].tolist(),
                seconds=round(time.time() - t0, 1))


def _pair_shares(m, my, eris, P):
    """MP2 and CCSD correlation energy and squared amplitudes per atom, one occupied index open as for (T)"""
    A = P[0].shape[0]
    D = {k: np.zeros(A) for k in ("MP2_inv", "CCSD_inv", "t1sq", "t2sq")}
    mo = eris.mo_energy

    def op(x, y):
        return np.tensordot(x, y, axes=([1, 2, 3], [1, 2, 3]))

    def tr(M, p):
        return np.einsum("Ail,il->A", p, M)

    if not m.uhf:
        t1, t2, p = my.t1, my.t2, P[0]
        no = t1.shape[0]
        g = np.asarray(eris.ovov).transpose(0, 2, 1, 3)
        d = mo[:no, None] - mo[None, no:]
        L = 2 * g - g.transpose(0, 1, 3, 2)
        D["MP2_inv"] = tr(op(g / (d[:, None, :, None] + d[None, :, None, :]), L), p)
        D["CCSD_inv"] = tr(op(t2 + np.einsum("ia,jb->ijab", t1, t1), L), p)
        D["t1sq"] = 2 * tr(t1 @ t1.T, p)
        D["t2sq"] = tr(op(t2, 2 * t2 - t2.transpose(0, 1, 3, 2)), p)
        return D
    t1, t2 = my.t1, my.t2
    no = [x.shape[0] for x in t1]
    d = [mo[s][:no[s], None] - mo[s][None, no[s]:] for s in (0, 1)]
    for s, g in ((0, eris.ovov), (1, eris.OVOV)):
        if not no[s]:
            continue
        D["t1sq"] += tr(t1[s] @ t1[s].T, P[s])
        g = np.asarray(g).transpose(0, 2, 1, 3)
        g = g - g.transpose(0, 1, 3, 2)
        x = np.einsum("ia,jb->ijab", t1[s], t1[s])
        t = t2[2 * s]
        D["MP2_inv"] += tr(op(g / (d[s][:, None, :, None] + d[s][None, :, None, :]), g), P[s]) / 4
        D["CCSD_inv"] += tr(op(t + x - x.transpose(0, 1, 3, 2), g), P[s]) / 4
        D["t2sq"] += tr(op(t, t), P[s]) / 4
    if min(no):
        g = np.asarray(eris.ovOV).transpose(0, 2, 1, 3)
        t = t2[1]
        x = t + np.einsum("ia,jb->ijab", t1[0], t1[1])
        w = g / (d[0][:, None, :, None] + d[1][None, :, None, :])
        for s, f in ((0, lambda y: y), (1, lambda y: y.transpose(1, 0, 3, 2))):
            G = f(g)
            D["MP2_inv"] += tr(op(f(w), G), P[s]) / 2
            D["CCSD_inv"] += tr(op(f(x), G), P[s]) / 2
            D["t2sq"] += tr(op(f(t), f(t)), P[s]) / 2
    return D


def ccsdt_memory(o, v):
    """GB for the fast CCSDT program of PySCF; o, v: numbers of correlated occupied and of virtual orbitals per spin"""
    if len(o) == 1:
        t3, eri = (o[0] * v[0]) ** 3, (o[0] + v[0]) ** 4
    else:
        (a, b), n = (o[0] * v[0], o[1] * v[1]), [x + y for x, y in zip(o, v)]
        t3, eri = a ** 3 + a * a * b + a * b * b + b ** 3, n[0] ** 4 + n[0] ** 2 * n[1] ** 2 + n[1] ** 4
    return (4 * t3 + 3 * eri) * 8e-9


def ccsdt(m, mf, log, memory_gb):
    """CCSDT, frozen core, with PySCF. Returns the total energy"""
    from pyscf import cc
    t0 = time.time()
    na, nb = (m.n_el + m.mult - 1) // 2 - m.n_frozen, (m.n_el - m.mult + 1) // 2 - m.n_frozen
    n = mf.mol.nao - m.n_frozen
    need = ccsdt_memory([na, nb], [n - na, n - nb]) if m.uhf else ccsdt_memory([na], [n - na])
    fast = need < 0.9 * memory_gb                                  # PySCF has a fast program and one that needs less memory
    if not fast:
        say(f"  using the slower CCSDT program that saves memory; the fast one needs --memory {need / 0.9 + 1:.0f}")
    my = cc.CCSDT(sort_orbitals(m, mf), frozen=m.n_frozen or None, compact_tamps=not fast)
    try:
        import pytblis                                             # noqa: F401   makes the tensor contractions faster
        my.set_einsum_backend("pytblis")
    except ImportError:
        my.set_einsum_backend("pyscf")
    my.conv_tol, my.conv_tol_normt, my.max_cycle = 1e-8, 1e-6, 100
    import triples as T
    my.callback = lambda env: T.progress(f"CCSDT iteration {env['istep'] + 1:3d}")
    with open(log, "w") as fh, contextlib.redirect_stderr(fh):     # the details of the iterations go to the log file
        my.stdout, my.verbose = fh, 4
        my.kernel()
    T.progress_end()
    if not my.converged:
        sys.exit(f"CCSDT did not converge, see {log}")
    return {"E_ccsdt": float(my.e_tot), "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------------------------ the models
def lin_dz(tz, dz):
    """LIN/DZ, the linear expression without a network: dT in cc-pVTZ, kcal/mol.
    tz, dz: dicts with E_corr_mp2, E_corr_ccsd, E_T, E_T4 (Hartree); dz also with E_ccsd(t), E_ccsdt"""
    (M, T, ST), (m, t, st) = ((e["E_corr_mp2"] - e["E_corr_ccsd"], e["E_T"], e["E_T"] - e["E_T4"]) for e in (tz, dz))
    terms = (dz["E_ccsdt"] - dz["E_ccsd(t)"], M, T, ST, T - t, M - m, ST - st)
    return KCAL * float(sum(c * x for c, x in zip(LIN_DZ, terms)))


def network(m, tz, dz=None, model="NN/DZ"):
    """dT = E(CCSDT) - E(CCSD(T)) in cc-pVTZ, kcal/mol.
    tz: result of ccsd_t in cc-pVTZ. dz: dict with E_corr_mp2, E_corr_ccsd, E_T, E_T4, E_ccsd(t), E_ccsdt in cc-pVDZ"""
    import pandas as pd
    import torch
    sys.path.insert(0, os.path.join(HERE, "network"))
    import nn_sc as S
    if model == "NN/DZ" and dz is None:
        raise ValueError("NN/DZ needs the cc-pVDZ results")
    e, el, n = tz["energies"], [a[0] for a in m.atoms], "molecule"      # not the file name: the training code leaves out some names
    row = {c: None for c in pd.read_csv(os.path.join(HERE, "network", "columns.csv")).columns}
    row.update({"name": n, "formula": "".join(f"{x}{el.count(x)}" for x in sorted(set(el))), "n_atoms": len(el),
                "charge": m.charge, "mult": m.mult, "dT_kcal": 0.0, "E_scf": e["E_scf"], "E_corr_mp2": e["E_corr_mp2"],
                "E_corr_ccsd": e["E_corr_ccsd"], "dE_[T]": e["E_T4"], "dE_(T)": e["E_T"], "E5_ST": e["E_T"] - e["E_T4"],
                "n_frozen_core": m.n_frozen, "n_occ_alpha": (m.n_el + m.mult - 1) // 2, "n_occ_beta": (m.n_el - m.mult + 1) // 2})
    z = dz or {**e, "E_ccsdt": e["E_ccsd(t)"]}                    # NN/0 does not use these numbers
    zrow = {"name": n, "dT_dz_kcal": KCAL * (z["E_ccsdt"] - z["E_ccsd(t)"]), "E_corr_mp2": z["E_corr_mp2"], "E_corr_ccsd": z["E_corr_ccsd"],
            "dE_[T]": z["E_T4"], "dE_(T)": z["E_T"], "scf_minus_pyscf": 0.0, "flag": ""}
    at = pd.DataFrame({"name": n, "atom": range(len(el)), "el": el, **tz["atoms"]})
    po = pd.DataFrame({"name": n, "atom": range(len(el)), "el": el, "pop_a": tz["pop_a"], "pop_b": tz["pop_b"]})
    with tempfile.TemporaryDirectory() as w:
        os.mkdir(w + "/data")
        pd.DataFrame([row]).to_csv(w + "/data/dataset_final.csv", index=False)
        json.dump({n: {"geometry": m.atoms}}, open(w + "/data/geometries_final.json", "w"))
        for x, y in (("dz", pd.DataFrame([zrow])), ("at", at), ("po", po)):
            y.to_csv(f"{w}/{x}.csv", index=False)
        D = S.Data(w, w + "/dz.csv", w + "/at.csv", w + "/po.csv", "cpu", 0.0)
    if D.miss:
        sys.exit(f"The network cannot use this molecule: {D.miss}")
    st = torch.load(os.path.join(HERE, "network", MODELS[model] + "_final.pt"), map_location="cpu", weights_only=False)["states"]
    return float(S.evaluate(st, D)[0])
