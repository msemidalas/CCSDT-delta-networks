# dT network

Predicts dT = E(CCSDT) - E(CCSD(T)) (ΔE_CCSDT in the paper and the manual) in cc-pVTZ (frozen core), in kcal/mol, from smaller calculations.

    pip install -r requirements.txt
    python test_install.py
    python dt_pyscf.py examples/water.xyz              # everything with PySCF
    python dt_cfour.py inputs examples/water.xyz       # CFOUR inputs; then run.sh, then: predict

On Linux, pip also installs NVIDIA packages (nvidia-cublas and others) with PyTorch. They are not needed; manual.pdf, Sect. 3.2, shows how to leave them out.

Models (`--model`): `NN/DZ` (default, most accurate), `NN/0` (no CCSDT needed), `LIN/DZ` (linear expression with seven coefficients, no neural network).

| File | What it is |
|---|---|
| dt_pyscf.py | the whole calculation with PySCF |
| dt_cfour.py | writes CFOUR inputs, reads the outputs, runs the network or LIN/DZ |
| core.py, triples.py | SCF search, CCSD(T) with (T) energy per atom, CCSDT, call of the network, LIN/DZ |
| network/ | the trained networks: sc_dz_final.pt is NN/DZ, sc_t_final.pt is NN/0 |
| GENBAS, basis.json | the basis sets of the training data for CFOUR and PySCF |
| examples/, test_install.py | small molecules and a test |

manual.pdf explains all options, the checks and the limits.

## Licence
Copyright (c) 2027 Emmanouil Semidalas.
Software and trained networks: MIT licence, see `LICENSE`. Manual and README: CC BY 4.0.
The basis sets (`GENBAS`, `basis.json`) belong to their authors and are not relicensed.
