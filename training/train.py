#!/usr/bin/env python3
"""Train NN/DZ and NN/0 with the data of the paper.

  python train.py check                      read the data and test the program (about a minute)
  python train.py lin                        the seven coefficients of LIN/DZ
  python train.py fit                        the final networks: all molecules, 5 networks each
  python train.py cv                         the cross-validation: 5 repeats x 5 folds for each model
  python train.py cv --rep 0 --fold 3        one part of it, for example for one job of a queue
  python train.py report                     the errors from the finished folds

Options: --model NN/DZ or NN/0 (default: both), --device cuda or cpu, --threads N (for the CPU), --out FOLDER (default: results),
--epochs N and --n_ens N (short tests only). Finished parts are skipped, so a stopped run can be started again.
The training itself is in scripts/nn_sc.py; this file only calls it."""
import argparse, os, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "data"); MODELS = {"NN/DZ": "sc_dz", "NN/0": "sc_t"}
FILES = ["--data", H, "--dz", D + "/dT_ccpvdz_cfour.csv", "--split", D + "/all_t_atoms.csv", "--pops", D + "/all_pops.csv",
         "--old", D + "/oof_nn_dz.csv", "--old_noccsdt", D + "/oof_noccsdt.csv"]


def lin():
    sys.path.insert(0, H + "/scripts"); import nn_dz as Z, numpy as np
    d = Z.Data(H, D + "/dT_ccpvdz_cfour.csv", "cpu", 0.5); b = Z.linfit(d.X, d.y, d.w); print(f"LIN/DZ, fitted to {d.n} species")
    for t, x in zip(("dT(DZ)", "M", "(T)", "E5_ST", "(T) - (T)(DZ)", "M - M(DZ)", "E5_ST - E5_ST(DZ)"), b): print(f"  {t:20s}{x:9.4f}")
    print(f"mean absolute error of the fit, molecules without the potential curves: {np.abs(d.X @ b - d.y)[~d.scan].mean():.4f} kcal/mol")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("cmd", choices=["check", "lin", "fit", "cv", "report"])
    p.add_argument("--model", choices=list(MODELS)); p.add_argument("--rep", type=int, choices=range(5)); p.add_argument("--fold", type=int, choices=range(5)); p.add_argument("--out", default="results")
    p.add_argument("--device", choices=["cuda", "cpu"]); p.add_argument("--threads", type=int, default=os.cpu_count()); p.add_argument("--epochs", type=int, default=0); p.add_argument("--n_ens", type=int, default=5); a = p.parse_args()
    if a.cmd == "lin": lin(); sys.exit()
    os.makedirs(a.out, exist_ok=True)
    def call(cmd, *x): subprocess.run([sys.executable, "-W", "ignore", H + "/scripts/nn_sc.py", cmd, *FILES, "--out", a.out, "--threads", str(a.threads), *(["--device", a.device] if a.device else []), *x], check=True)
    short = ["--epochs", str(a.epochs), "--n_ens", str(a.n_ens)]
    if a.cmd in ("check", "report"): call(a.cmd)
    for m in [MODELS[a.model]] if a.model else MODELS.values():
        if a.cmd == "fit":
            f = f"{a.out}/{m}_final.pt"
            if os.path.exists(f): print(f, "exists already, skipped", flush=True)
            else: call("fit", "--models", m, *short)
        for r in (range(5) if a.rep is None else [a.rep]) if a.cmd == "cv" else []:
            for k in range(5) if a.fold is None else [a.fold]:
                if os.path.exists(f"{a.out}/{m}_rep_{r}_fold_{k}.csv"): print(m, "repeat", r, "fold", k, "is finished, skipped", flush=True)
                else: call("run", "--models", m, "--rep", str(r), "--fold", str(k), *short)
