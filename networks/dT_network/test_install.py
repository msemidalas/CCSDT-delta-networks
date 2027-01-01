#!/usr/bin/env python3
"""Runs two small molecules and compares dT with the expected values. About one minute."""
import json
import os
import subprocess
import sys
import tempfile

H = os.path.dirname(os.path.abspath(__file__))
TESTS = [("water", [], -0.0541), ("nh2", ["--mult", "2"], -0.2587)]
bad = 0
with tempfile.TemporaryDirectory() as w:
    for name, opt, ref in TESTS:
        r = subprocess.run([sys.executable, H + "/dt_pyscf.py", f"{H}/examples/{name}.xyz", "--out", f"{w}/{name}"] + opt, capture_output=True, text=True)
        if r.returncode:
            print(f"{name}: FAILED\n{r.stdout[-1000:]}{r.stderr[-2000:]}")
            bad += 1
            continue
        x = json.load(open(f"{w}/{name}/result.json"))["dT_TZ_kcal"]
        ok = abs(x - ref) < 0.0005
        bad += not ok
        print(f"{name}: dT = {x:.4f}, expected {ref:.4f} kcal/mol   {'ok' if ok else 'DIFFERENT'}")
print("Everything works." if not bad else "Something is wrong, see above.")
sys.exit(bad)
