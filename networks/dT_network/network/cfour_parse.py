#!/usr/bin/env python3
"""Parse CFOUR (v2.1, NCC module) output files into structured records.

Usage:
    python cfour_parse.py out1.out [out2.out ...] -o records.jsonl

Each output becomes one JSON record holding the settings echoed from ZMAT,
SCF / MP2 / CCSD / (T) energies, orbital-energy descriptors, spin
contamination, largest amplitudes and job-health flags. Energies whose
label is not recognised explicitly (e.g. CCSDT, CCSDT-n) are still captured
in record["energies"], keyed by the label CFOUR prints, so CCSDT and
CCSDT-n runs need no parser changes.
"""
import argparse
import json
import re
import sys

FLOAT = r"(-?\d+\.\d+(?:[eEdD][-+]?\d+)?)"


def _f(x):
    return float(x.replace("D", "E").replace("d", "e"))


def _last(pattern, text, cast=_f):
    m = re.findall(pattern, text, flags=re.M)
    return cast(m[-1]) if m else None


def parse_zmat_echo(text):
    """Return title, geometry, keyword dict and basis map from the ZMAT echo."""
    m = re.search(r"\*\s+Input from ZMAT file\s+\*\s*\n\*+\n(.*?)\n\*{20,}", text, re.S)
    if not m:
        return {}
    lines = [l.rstrip() for l in m.group(1).splitlines()]
    title = lines[0].strip()
    geom, i = [], 1
    while i < len(lines) and lines[i].strip():
        parts = lines[i].split()
        if len(parts) == 4:
            geom.append([parts[0], *map(float, parts[1:])])
        i += 1
    kw_text, basis = "", {}
    rest = "\n".join(lines[i:])
    km = re.search(r"\*(?:CFOUR|CRAPS|ACES2)\(", rest, re.I)
    if km:
        depth, j = 1, km.end()
        while j < len(rest) and depth:          # match the closing parenthesis
            depth += {"(": 1, ")": -1}.get(rest[j], 0)
            j += 1
        kw_text = rest[km.end(): j - 1]
        after = rest[j:]
        for l in after.splitlines():
            bm = re.match(r"^\s*([A-Za-z]{1,2}\d*)\s*:\s*(\S+)\s*$", l)
            if bm:
                basis.setdefault(bm.group(1), []).append(bm.group(2))
    keywords = {}
    for tok in re.split(r"[,\n]", kw_text):
        if "=" in tok:
            k, v = tok.split("=", 1)
            keywords[k.strip().upper()] = v.strip()
    return {"title": title, "geometry": geom, "keywords": keywords, "basis": basis}


def parse_control_table(text):
    """Selected values from the 'CFOUR Control Parameters' table."""
    want = ["CALCLEVEL", "REFERENCE", "FROZEN_CORE", "CHARGE", "MULTIPLICTY",
            "CC_PROGRAM", "SCF_CONV", "CC_CONV", "LINEQ_CONV", "SPHERICAL", "BASIS"]
    out = {}
    for name in want:
        m = re.search(rf"^\s+{name}\s+\S+\s+(.+?)\s*(?:\[\s*\d+\]|\s{{3}}).*$", text, re.M)
        if m:
            out[name] = m.group(1).strip()
    return out


def parse_orbitals(text, spin):
    """Occupied/virtual orbital energies printed by xnscf for 'alpha' or 'beta'."""
    m = re.search(rf"Orbital eigenvalues \({spin}.*?\n(.*?)(?:\n\s*\n)", text, re.S)
    if not m:
        return None, None
    occ, vir, after_sep = [], [], False
    for l in m.group(1).splitlines():
        if "+++" in l:
            after_sep = True
            continue
        mm = re.match(r"^\s*\d+\s+\d+\s+" + FLOAT, l)
        if mm:
            (vir if after_sep else occ).append(_f(mm.group(1)))
    return occ, vir


def parse_amplitudes(text):
    """Largest |t1|, |t2|, |t3| from the last 'Final CC... amplitudes' block.

    CFOUR prints only the top amplitudes of each spin block (NTOP_TAMP), so these
    are maxima, not norms.
    """
    hits = list(re.finditer(r"Final (CC\S*) amplitudes:", text))
    if not hits:
        return {}
    block = text[hits[-1].start():]
    end = re.search(r"\n\s*CC\S* correlation energy", block)
    block = block[: end.start()] if end else block
    amps, nidx = {2: [], 4: [], 6: []}, None
    for l in block.splitlines():
        toks = l.split()
        if len(toks) >= 2 and all(re.fullmatch(r"[A-Za-z]", t) for t in toks):
            # header per column: 'A I' (T1), 'A B I J' (T2), 'A B C I J K' (T3)
            nidx = 2 * next(k for k in (1, 2, 3) if toks[k].upper() == "I")
            continue
        if nidx is None or not toks or toks[0].startswith("-"):
            continue
        step = nidx + 1
        if len(toks) % step:
            continue
        for k in range(0, len(toks), step):
            try:
                amps[nidx].append(abs(_f(toks[k + nidx])))
            except ValueError:
                pass
    out = {"amp_source": hits[-1].group(1)}
    for n, name in ((2, "t1"), (4, "t2"), (6, "t3")):
        out[f"max_abs_{name}"] = max(amps[n]) if amps[n] else None
    return out


GENERIC_ENERGY = re.compile(
    r"^\s*((?:Total\s+)?[A-Za-z0-9()\[\]\-+_]+(?:\s+[A-Za-z0-9()\[\]\-+_]+)?)\s+"
    r"(correlation energy|energy|correction)\s*:\s*" + FLOAT + r"\s*$", re.M)


def parse_output(path):
    text = open(path, errors="replace").read()
    rec = {"file": path}
    rec["cfour_git"] = _last(r"Version from Git\s+(\S+)", text, str)
    rec.update(parse_zmat_echo(text))
    rec["control"] = parse_control_table(text)
    rec["point_group"] = _last(r"The full molecular point group is\s+(.+?)\s*\.\s*$", text, str)
    rec["n_basis"] = _last(r"There are\s+(\d+) basis functions", text, int)
    rec["n_frozen_core"] = _last(r"There (?:is|are)\s+(\d+) frozen-core orbital", text, int)

    rec["E_scf"] = _last(r"E\(SCF\)\s*=\s*" + FLOAT, text)
    rec["S2"] = _last(r"expectation value of S\^2 is:\s*" + FLOAT, text)

    for spin in ("alpha", "beta"):
        occ, vir = parse_orbitals(text, spin)
        if occ:
            rec[f"homo_{spin}"] = occ[-1]
            rec[f"n_occ_{spin}"] = len(occ)
        if vir:
            rec[f"lumo_{spin}"] = vir[0]
            rec[f"n_vir_{spin}"] = len(vir)

    rec["E_corr_mp2"] = _last(r"MP2 correlation energy:\s*" + FLOAT, text)
    rec["E_corr_ccsd"] = _last(r"^\s*CCSD correlation energy:\s*" + FLOAT, text)
    rec["E_ccsd"] = _last(r"Total CCSD energy:\s*" + FLOAT, text)
    rec["dE_[T]"] = _last(r"CCSD\[T\] correction:\s*" + FLOAT, text)
    rec["dE_(T)"] = _last(r"CCSD\(T\) correction:\s*" + FLOAT, text)
    rec["E_ccsd(t)"] = _last(r"Total CCSD\(T\) energy:\s*" + FLOAT, text)
    if rec["dE_[T]"] is not None and rec["dE_(T)"] is not None:
        rec["E5_ST"] = rec["dE_(T)"] - rec["dE_[T]"]   # (T) = [T] + E[5]_ST
    rec["n_ccsd_iter"] = _last(r"CCSD iterations converged in\s+(\d+)\s+cycles", text, int)
    rec["E_final"] = _last(r"final electronic energy is\s+" + FLOAT, text)
    rec["walltime_s"] = _last(r"This computation required\s+" + FLOAT + r"\s+seconds", text)

    rec["energies"] = {f"{a.strip()} {b}": _f(c) for a, b, c in GENERIC_ENERGY.findall(text)}
    rec.update(parse_amplitudes(text))
    if "xvcc" in text:
        parse_vcc(text, rec)
    parse_vscf(text, rec)
    parse_ncc_newprint(text, rec)

    statuses = [int(s) for s in re.findall(r"finished with status\s+(-?\d+)", text)]
    rec["ok"] = bool(statuses) and all(s == 0 for s in statuses) and rec["E_final"] is not None \
        and "SCF has converged" in text
    return rec


def parse_vcc(text, rec):
    """VCC module (used for UHF on stock CFOUR 2.1): different print format from NCC.
    MP2: 'E2(TOT) =' ; CCSD: 'E(CCSD) =' ; CCSD[T]: 'E(CCSD + T(CCSD)) =' ; CCSD(T): 'E(CCSD(T)) ='.
    Largest amplitudes: 'Largest T1/T2 amplitudes for spin case XX' blocks (the last set printed is the converged CC one).
    Only fills values the NCC patterns left empty."""
    def put(k, v):
        if rec.get(k) is None and v is not None: rec[k] = v
    put("E_corr_mp2", _last(r"E2\(TOT\)\s*=\s*" + FLOAT, text))
    eccsd = _last(r"E\(CCSD\)\s*=\s*" + FLOAT, text)
    ebt = _last(r"E\(CCSD \+ T\(CCSD\)\)\s*=\s*" + FLOAT, text)
    ept = _last(r"E\(CCSD\(T\)\)\s*=\s*" + FLOAT, text)
    put("E_ccsd", eccsd)
    if eccsd is not None and rec.get("E_scf") is not None: put("E_corr_ccsd", eccsd - rec["E_scf"])
    if eccsd is not None and ebt is not None: put("dE_[T]", ebt - eccsd)
    if eccsd is not None and ept is not None: put("dE_(T)", ept - eccsd)
    put("E_ccsd(t)", ept)
    if rec.get("dE_[T]") is not None and rec.get("dE_(T)") is not None: put("E5_ST", rec["dE_(T)"] - rec["dE_[T]"])
    put("n_ccsd_iter", _last(r"Amplitude equations converged in\s+(\d+)\s*iterations", text, int))
    blocks = {}
    for m in re.finditer(r"Largest (T[123]) amplitudes for spin case (\w+):(.*?)Norm of", text, flags=re.S):
        blocks[(m.group(1), m.group(2))] = m.group(3)          # later blocks overwrite earlier (MP2 guess) ones
    for n in ("t1", "t2", "t3"):
        vals = [abs(_f(v)) for (T, s), b in blocks.items() if T.lower() == n for v in re.findall(r"\]\s*(-?\d+\.\d+)", b)]
        if vals: put(f"max_abs_{n}", max(vals))
    if blocks: put("amp_source", "VCC")


def parse_vscf(text, rec):
    """SCF printed by xvscf ('ORBITAL EIGENVALUES (ALPHA)', 'expectation value of S**2 is') instead of xnscf.
    Only fills orbital/S2 fields still empty."""
    if rec.get("S2") is None:
        rec["S2"] = _last(r"expectation value of S\*\*2 is\s+" + FLOAT, text)
    for spin, lab in (("alpha", "ALPHA"), ("beta", " ?BETA")):
        if rec.get(f"homo_{spin}") is not None:
            continue
        ms = list(re.finditer(rf"ORBITAL EIGENVALUES \({lab}\).*?-{{4}}.*?\n(.*?)\n\s*\n", text, re.S))
        if not ms:
            continue
        occ, vir, after = [], [], False
        for l in ms[-1].group(1).splitlines():
            if "+++" in l: after = True; continue
            mm = re.match(r"^\s*\d+\s+\d+\s+" + FLOAT, l)
            if mm: (vir if after else occ).append(_f(mm.group(1)))
        if occ: rec[f"homo_{spin}"] = occ[-1]; rec[f"n_occ_{spin}"] = len(occ)
        if vir: rec[f"lumo_{spin}"] = vir[0]; rec[f"n_vir_{spin}"] = len(vir)


def parse_ncc_newprint(text, rec):
    """NCC from the newer CFOUR build: prints 'CCSD[T] correlation energy:' and
    'CCSD(T) correlation energy:' (the triples corrections, same quantities as the old 'correction:' lines), no
    'CCSD correlation energy:' and no 'Final CCSD amplitudes' block; amplitude tables (headers 'A I', 'A B I J')
    are printed every few iterations, the last one (a few iterations before convergence) is used for max|t1|, max|t2|.
    Only fills values still empty."""
    def put(k, v):
        if rec.get(k) is None and v is not None: rec[k] = v
    if "CCSD(T) correction:" in text:      # old build (prints 'correction: 0' for <=2 electrons): leave as parsed
        return
    # new build: 'CCSD(T) correlation energy' here is the (T) correction; use the energy difference, which is unambiguous
    if rec.get("E_ccsd(t)") is not None and rec.get("E_ccsd") is not None: put("dE_(T)", rec["E_ccsd(t)"] - rec["E_ccsd"])
    put("dE_[T]", _last(r"CCSD\[T\] correlation energy:\s*" + FLOAT, text))
    if rec.get("dE_[T]") is not None and rec.get("dE_(T)") is not None: put("E5_ST", rec["dE_(T)"] - rec["dE_[T]"])
    if rec.get("E_ccsd") is not None and rec.get("E_scf") is not None: put("E_corr_ccsd", rec["E_ccsd"] - rec["E_scf"])
    for name, hdr, nidx in (("t1", r"^\s*A\s+I(?:\s+A\s+I)*\s*$", 2), ("t2", r"^\s*A\s+B\s+I\s+J(?:\s+A\s+B\s+I\s+J)*\s*$", 4)):
        if rec.get(f"max_abs_{name}") is not None:
            continue
        hs = list(re.finditer(hdr, text, flags=re.M))
        if not hs:
            continue
        vals = []
        for l in text[hs[-1].end():].splitlines()[2:]:
            toks = l.split()
            if not toks or len(toks) % (nidx + 1):
                break
            try:
                vals += [abs(_f(toks[k + nidx])) for k in range(0, len(toks), nidx + 1)]
            except ValueError:
                break
        if vals:
            rec[f"max_abs_{name}"] = max(vals); rec.setdefault("amp_source", "NCC-iter")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outputs", nargs="+")
    ap.add_argument("-o", "--out", default="-")
    a = ap.parse_args()
    fh = sys.stdout if a.out == "-" else open(a.out, "w")
    for p in a.outputs:
        try:
            fh.write(json.dumps(parse_output(p)) + "\n")
        except Exception as e:  # keep going over a large batch
            fh.write(json.dumps({"file": p, "ok": False, "error": repr(e)}) + "\n")


if __name__ == "__main__":
    main()
