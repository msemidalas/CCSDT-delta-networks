"""(T) energy per atom with PySCF. Exact: the shares of the atoms add up to the canonical (T) energy.

(T) is a trace over three occupied indices. One occupied index is left open, which gives a matrix E(i,l), and this
matrix is traced with the Lowdin projector of each atom. The result does not depend on a localization method.
[T] is divided in the same way, and E5_ST = (T) - [T].
Memory: about (1 for RHF, 4 for UHF) * o*v^3 * 8 bytes, plus the PySCF CCSD itself.
"""
import itertools
import sys
import time

import numpy as np

PERM3 = list(itertools.permutations(range(3)))
NPROC = 1
LABEL = "(T)"                  # name of the part that is running, for the progress lines


_open = 0                      # length of the progress line that is still open on the screen


def progress(text):
    """progress line: on a screen it is rewritten in place, in a file every one is a new line"""
    global _open
    text = f"  {text}   {time.strftime('%H:%M:%S')}"
    if sys.stdout.isatty():
        print("\r" + text.ljust(_open), end="", flush=True)
        _open = len(text)
    else:
        print(text, flush=True)


def progress_end():
    global _open
    if _open:
        print(flush=True)
        _open = 0


def _progress(parts, nv):
    """collect the results, one per virtual orbital a (largest a first), and print how much of the work is done"""
    out, done, total, shown = [], 0.0, sum((a + 1) ** 2 for a in range(nv)), 0
    for a, part in zip(reversed(range(nv)), parts):
        out.append(part)
        done += (a + 1) ** 2                                      # the work for one a grows about as a^2
        p = int(10 * done / total) * 10
        if p > shown:
            shown = p
            progress(f"{LABEL}: {p:3d}% done")
    progress_end()
    return [sum(x) for x in zip(*out)]


def over_virtuals(work, nv):
    """Sum work(list of a) -> (E, E4) over all a; NPROC forked processes with one BLAS thread each."""
    if NPROC == 1 or nv < 2:
        return _progress((work([a]) for a in reversed(range(nv))), nv)
    import multiprocessing as mp
    from threadpoolctl import threadpool_limits
    global _WORK
    _WORK = work                                                   # inherited by fork: the integrals are not copied
    with threadpool_limits(1), mp.get_context("fork").Pool(NPROC) as pool:
        return _progress(pool.imap(_call, [[a] for a in reversed(range(nv))], chunksize=1), nv)


def _call(avals):
    return _WORK(avals)


def empty(n):
    """[E(I,J,K), then one matrix per index with that index left open] for (T), and the same for [T]"""
    return [np.zeros(n)] + [np.zeros((k, k)) for k in n] + [np.zeros(n)] + [np.zeros((k, k)) for k in n]


def add(out, first, W, R, f=1.0):
    """W, R [c,I,J,K], f = weight or weights per c: add the energies and the open-index matrices sum_cJK W(cIJK) R(cLJK)"""
    X = R * np.reshape(f, (-1, 1, 1, 1))
    out[first] += (W * X).sum(0)
    for ax in (1, 2, 3):
        rest = [k for k in range(4) if k != ax]
        out[first + ax] += np.tensordot(W, X, axes=(rest, rest))


def rotate(x, Ui, Uj, Uk):
    """x[c,i,j,k] -> x[c,I,J,K]"""
    x = np.tensordot(x, Ui, axes=(1, 0))      # c j k I
    x = np.tensordot(x, Uj, axes=(1, 0))      # c k I J
    return np.tensordot(x, Uk, axes=(1, 0))   # c I J K


def rhf_triples(t1, t2, eris, U):
    """E(I,J,K), fully symmetric, for (T) and [T]; closed shell. Formula as in pyscf.cc.ccsd_t_slow."""
    no, nv = t1.shape
    e = eris.mo_energy
    eo, ev = e[:no], e[no:]
    eijk = eo[:, None, None] + eo[None, :, None] + eo[None, None, :]
    vvov = np.asarray(eris.get_ovvv()).transpose(1, 3, 0, 2)       # [a,b,i,f] = (ia|bf)
    vooo = np.asarray(eris.ovoo).transpose(1, 0, 2, 3)
    vvoo = np.asarray(eris.ovov).transpose(1, 3, 0, 2)
    T2, T1 = t2.transpose(2, 3, 0, 1), t1.T

    def w_c(a, b, n):      # w(a,b,c)[i,j,k] for c < n
        w = np.tensordot(vvov[a, b], T2[:n], axes=(1, 1)).transpose(1, 0, 3, 2)
        return w - np.tensordot(vooo[a], T2[b, :n], axes=(2, 1)).transpose(2, 0, 1, 3)

    def w_b(a, c, n):      # w(a,b,c) for b < n
        w = np.tensordot(vvov[a, :n], T2[c], axes=(2, 0)).transpose(0, 1, 3, 2)
        return w - np.tensordot(vooo[a], T2[:n, c], axes=(2, 1)).transpose(2, 0, 1, 3)

    def w_a(b, c, n):      # w(a,b,c) for a < n
        w = np.tensordot(vvov[:n, b], T2[c], axes=(2, 0)).transpose(0, 1, 3, 2)
        return w - np.tensordot(vooo[:n], T2[b, c], axes=(3, 0))

    def work(avals):
        out = empty((no,) * 3)
        for a in avals:
            for b in range(a + 1):
                n = b + 1                                              # c <= b <= a
                W = (w_c(a, b, n) + w_b(a, b, n).transpose(0, 1, 3, 2) + w_c(b, a, n).transpose(0, 2, 1, 3)
                     + w_b(b, a, n).transpose(0, 3, 1, 2) + w_a(a, b, n).transpose(0, 2, 3, 1)
                     + w_a(b, a, n).transpose(0, 3, 2, 1))
                V = (np.einsum("ij,ck->cijk", vvoo[a, b], T1[:n]) + np.einsum("cik,j->cijk", vvoo[a, :n], T1[b])
                     + np.einsum("cjk,i->cijk", vvoo[b, :n], T1[a]))   # = half of the six-fold sum
                D = eijk[None] - ev[a] - ev[b] - ev[:n, None, None, None]
                f = np.full(n, 2.0)                                    # weight of the unique triple a >= b >= c
                if a == b:
                    f[:] = 1.0
                f[b] = 1.0 / 3.0 if a == b else 1.0
                Wl = rotate(W, U, U, U)
                for X, first in ((W + V, 0), (W, 4)):
                    Z = rotate(X / D, U, U, U)
                    R = (4 * Z + Z.transpose(0, 3, 1, 2) + Z.transpose(0, 2, 3, 1)
                         - 2 * Z.transpose(0, 3, 2, 1) - 2 * Z.transpose(0, 1, 3, 2) - 2 * Z.transpose(0, 2, 1, 3))
                    add(out, first, Wl, R, f)
        return out

    out = over_virtuals(work, nv)
    for k in (0, 4):
        out[k] = sum(out[k].transpose(p) for p in PERM3) / 6
    return out


def same_spin_triples(t1, t2, ovvv, ovoo, ovov, eo, ev, U):
    """E(I,J,K) of the aaa (or bbb) triples; t2 antisymmetric, integrals (ia|bc), (ia|jk), (ia|jb)."""
    no, nv = t1.shape
    if no < 3 or nv < 3:
        return empty((no,) * 3)
    eijk = eo[:, None, None] + eo[None, :, None] + eo[None, None, :]
    g = ovov.transpose(0, 2, 1, 3) - ovov.transpose(0, 2, 3, 1)            # <jk||bc>
    h = ovoo.transpose(1, 0, 2, 3) - ovoo.transpose(1, 2, 0, 3)            # h[a,j,k,m] = <am||jk> = -<ma||jk>

    def anti_i(x):         # x[c,i,(jk)] antisymmetric in jk -> P(i/jk)
        return x - x.transpose(0, 2, 1, 3) - x.transpose(0, 3, 2, 1)

    def work(avals):
        out = empty((no,) * 3)
        for a in avals:
            for b in range(a):
                n = b                                                  # c < b < a
                if n == 0:
                    continue
                # <ei||bc> = (ic|eb) - (ib|ec)
                I_bc = ovvv[:, :n, b] - ovvv[:, b, :n]                 # [i,c,e]
                I_ac = ovvv[:, :n, a] - ovvv[:, a, :n]
                I_ab = ovvv[:, b, a] - ovvv[:, a, b]                   # [i,e]
                con = (np.tensordot(I_bc, t2[:, :, a], axes=(2, 2)).transpose(1, 0, 2, 3)
                       - np.tensordot(I_ac, t2[:, :, b], axes=(2, 2)).transpose(1, 0, 2, 3)
                       + np.tensordot(I_ab, t2[:, :, :n], axes=(1, 3)).transpose(3, 0, 1, 2))
                con += (np.tensordot(t2[:, :, b, :n], h[a], axes=(1, 2)).transpose(1, 0, 2, 3)
                        - np.tensordot(t2[:, :, a, :n], h[b], axes=(1, 2)).transpose(1, 0, 2, 3)
                        + np.tensordot(t2[:, :, a, b], h[:n], axes=(1, 3)).transpose(1, 0, 2, 3))
                dis = (np.einsum("i,jkc->cijk", t1[:, a], g[:, :, b, :n]) - np.einsum("i,jkc->cijk", t1[:, b], g[:, :, a, :n])
                       + np.einsum("ic,jk->cijk", t1[:, :n], g[:, :, a, b]))
                W, V = anti_i(con), anti_i(dis)
                D = eijk[None] - ev[a] - ev[b] - ev[:n, None, None, None]
                Wl = rotate(W, U, U, U)
                add(out, 0, Wl, rotate((W + V) / D, U, U, U), 1 / 6)
                add(out, 4, Wl, rotate(W / D, U, U, U), 1 / 6)
        return out

    return over_virtuals(work, nv)


def mixed_triples(t1s, t1p, t2pp, t2ps, I, es, ep, Us, Up):
    """E(I;J,K): one electron of spin s (I,A) and two of spin p (j,k,b,c). t2ps[j,I,b,A].
    I: integrals in chemists' notation, capital = spin s. Terms as in pyscf.cc.uccsd_t_slow (baa)."""
    ns, nvs = t1s.shape
    np_, nvp = t1p.shape
    if ns < 1 or np_ < 2:
        return empty((ns, np_, np_))
    (eO, eV), (eo, ev) = es, ep
    eijk = eO[:, None, None] + eo[None, :, None] + eo[None, None, :]
    ovvv, ovVV, OVvv, ovoo, ovOO, OVoo, ovov, ovOV = [I[k] for k in
                                                      ("ovvv", "ovVV", "OVvv", "ovoo", "ovOO", "OVoo", "ovov", "ovOV")]

    def w0(A, b, c):
        """connected term; exactly one of b, c is a slice. Result [x, I, j, k]"""
        bs = isinstance(b, slice)
        if bs:
            w = 2 * np.tensordot(t2ps[:, :, :, A], ovvv[:, c, :, b], axes=(2, 1)).transpose(3, 1, 0, 2)
            w += 2 * np.tensordot(t2ps[:, :, b], ovVV[:, c, :, A], axes=(3, 1)).transpose(2, 1, 0, 3)
            w += np.tensordot(OVvv[:, A, :, c], t2pp[:, :, b], axes=(1, 3)).transpose(3, 0, 1, 2)
            w -= 2 * np.einsum("mIx,kjm->xIjk", t2ps[:, :, b, A], ovoo[:, c], optimize=True)
            w -= 2 * np.einsum("jMx,kIM->xIjk", t2ps[:, :, b, A], ovOO[:, c], optimize=True)
            w -= np.einsum("jmx,Ikm->xIjk", t2pp[:, :, b, c], OVoo[:, A], optimize=True)
        else:
            w = 2 * np.tensordot(t2ps[:, :, :, A], ovvv[:, c, :, b], axes=(2, 2)).transpose(3, 1, 0, 2)
            w += 2 * np.tensordot(t2ps[:, :, b], ovVV[:, c, :, A], axes=(2, 2)).transpose(3, 1, 0, 2)
            w += np.tensordot(OVvv[:, A, :, c], t2pp[:, :, b], axes=(1, 2)).transpose(1, 0, 2, 3)
            w -= 2 * np.einsum("mI,kxjm->xIjk", t2ps[:, :, b, A], ovoo[:, c], optimize=True)
            w -= 2 * np.einsum("jM,kxIM->xIjk", t2ps[:, :, b, A], ovOO[:, c], optimize=True)
            w -= np.einsum("jmx,Ikm->xIjk", t2pp[:, :, b, c], OVoo[:, A], optimize=True)
        return w

    def v0(A, b, c):
        if isinstance(b, slice):
            v = np.einsum("jxk,I->xIjk", ovov[:, b, :, c], t1s[:, A])
            return v + 2 * np.einsum("kI,jx->xIjk", ovOV[:, c, :, A], t1p[:, b])
        v = np.einsum("jkx,I->xIjk", ovov[:, b, :, c], t1s[:, A])
        return v + 2 * np.einsum("kxI,j->xIjk", ovOV[:, c, :, A], t1p[:, b])

    def anti(x1, x2):      # antisymmetrize in b,c and j,k
        x = x1 - x2
        return 0.5 * (x - x.transpose(0, 1, 3, 2))

    def work(avals):
        out = empty((ns, np_, np_))
        for A in avals:
            for b in range(1, nvp):
                c = slice(0, b)                                        # c < b
                W = anti(w0(A, b, c), w0(A, c, b))
                V = anti(v0(A, b, c), v0(A, c, b))
                D = eijk[None] - eV[A] - ev[b] - ev[c, None, None, None]
                Wl = rotate(W, Us, Up, Up)
                add(out, 0, Wl, rotate((W + V) / D, Us, Up, Up), 0.5)
                add(out, 4, Wl, rotate(W / D, Us, Up, Up), 0.5)
        return out

    return over_virtuals(work, nvs)


def uhf_triples(t1, t2, eris, U):
    """returns dict case -> list as in empty(); cases aaa, bbb, baa (I beta; J,K alpha), abb (I alpha; J,K beta)."""
    (t1a, t1b), (t2aa, t2ab, t2bb) = t1, t2
    na, nb = t1a.shape[0], t1b.shape[0]
    ea, eb = eris.mo_energy
    ea, eb = (ea[:na], ea[na:]), (eb[:nb], eb[nb:])
    A = np.asarray
    I = {"ovvv": A(eris.get_ovvv()), "ovVV": A(eris.get_ovVV()), "OVvv": A(eris.get_OVvv()), "ovoo": A(eris.ovoo),
         "ovOO": A(eris.ovOO), "OVoo": A(eris.OVoo), "ovov": A(eris.ovov), "ovOV": A(eris.ovOV)}
    OVVV, OVOO, OVOV = A(eris.get_OVVV()), A(eris.OVOO), A(eris.OVOV)
    J = {"ovvv": OVVV, "ovVV": I["OVvv"], "OVvv": I["ovVV"], "ovoo": OVOO, "ovOO": I["OVoo"], "OVoo": I["ovOO"],
         "ovov": OVOV, "ovOV": I["ovOV"].transpose(2, 3, 0, 1)}
    global LABEL
    out = {}
    for k, (case, run) in enumerate([
            ("aaa", lambda: same_spin_triples(t1a, t2aa, I["ovvv"], I["ovoo"], I["ovov"], *ea, U[0])),
            ("bbb", lambda: same_spin_triples(t1b, t2bb, OVVV, OVOO, OVOV, *eb, U[1])),
            ("baa", lambda: mixed_triples(t1b, t1a, t2aa, t2ab, I, eb, ea, U[1], U[0])),
            ("abb", lambda: mixed_triples(t1a, t1b, t2bb, t2ab.transpose(1, 0, 3, 2), J, ea, eb, U[0], U[1]))]):
        LABEL = f"(T) part {k + 1} of 4"
        out[case] = run()
    return out


def lowdin_projectors(mol, C):
    """P[A,i,l] = part of <i|l> on atom A in the Lowdin basis; sums to the unit matrix over the atoms."""
    w, v = np.linalg.eigh(mol.intor("int1e_ovlp"))
    X = (v * np.sqrt(w)) @ v.T @ C
    atom = np.array([s[0] for s in mol.ao_labels(fmt=False)])
    return np.array([X[atom == k].T @ X[atom == k] for k in range(mol.natm)])


def robust_eigh():
    """scipy.linalg.eigh sometimes stops with 'Internal Error' in LAPACK's default driver on some machines (seen in the
    CCSD DIIS). Try the other drivers for the same matrix before giving up; results that worked before do not change."""
    import scipy.linalg
    default = scipy.linalg.eigh
    if getattr(default, "robust", False):
        return

    def eigh(a, b=None, **kw):
        try:
            return default(a, b, **kw)
        except np.linalg.LinAlgError as err:
            for driver in (("ev", "evd") if b is None else ("gv", "gvd")):
                try:
                    out = default(a, b, **{**kw, "driver": driver})
                    print(f"eigh: {err} repaired with driver {driver}", flush=True)
                    return out
                except (np.linalg.LinAlgError, ValueError):
                    pass
            raise
    eigh.robust = True
    scipy.linalg.eigh = eigh


def run_ccsd(mycc, eris):
    """CCSD; if DIIS crashes or it does not converge, start again with a shorter DIIS space, then damped without DIIS."""
    tries = [("standard", {}), ("DIIS space 4", {"diis_space": 4}),
             ("no DIIS, damping 0.7", {"diis": False, "iterative_damping": 0.7, "max_cycle": 500})]
    def show(env):
        progress(f"CCSD iteration {env['istep'] + 1:3d}")

    mycc.callback = show
    for k, (label, setting) in enumerate(tries):
        for key, val in setting.items():
            setattr(mycc, key, val)
        try:
            mycc.kernel(eris=eris)
            if mycc.converged:
                break
            print(f"CCSD ({label}) did not converge", flush=True)
        except np.linalg.LinAlgError as err:
            print(f"CCSD ({label}) failed: {err}", flush=True)
            if k == len(tries) - 1:
                raise
    if k:
        print(f"CCSD finished with: {label}", flush=True)
