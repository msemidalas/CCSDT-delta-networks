# Training of NN/DZ and NN/0

The data and the program that were used to train the networks of the paper. With them you can repeat the training, or train the networks again with your own
molecules. ΔE_CCSDT = E(CCSDT) - E(CCSD(T)) is called `dT` in the files.

    pip install -r ../requirements.txt
    python train.py check            read the data and test the program (about a minute)
    python train.py lin              the seven coefficients of LIN/DZ (seconds)
    python train.py fit              the final networks, trained on all 6,260 species
    python train.py cv               the cross-validation, 5 repeats x 5 folds for each model
    python train.py report           the errors from the finished folds

`fit` and `cv` train both networks; `--model NN/DZ` or `--model NN/0` selects one. `python train.py -h` shows all options. A GPU is used if there is one.
Finished parts are skipped, so a run that was stopped can be started again. With `--rep` and `--fold`, the folds can be separate jobs of a queue.

**Settings of the paper (the defaults):** five networks per model or fold, 1,000 epochs each, full batch, AdamW with a maximum learning rate of 0.002 and weight decay
0.01, robust (Huber) loss; the 22 potential curves are weighted down. In the folds, species with the same formula are never in both the training and the test set.

**Time:** in the original run, one fold of one model took about 24 minutes, with three of them side by side on one GPU (NVIDIA A16 or A30). On two
CPU cores we estimate two to three hours, from a short test. The whole cross-validation has 50 such parts.

## Files
| File | Content |
|---|---|
| `train.py` | the commands above; it calls `scripts/nn_sc.py` |
| `add_molecule.py` | adds a molecule of your own to the data |
| `scripts/` | the programs, the same files as in `networks/dT_network/network/`: `nn_sc.py` (NN/DZ and NN/0), `nn_dz.py` (LIN/DZ, folds, weights), helper modules |
| `data/dataset_final.csv` | CCSD(T) and CCSDT results in TZ, 6,304 species |
| `data/dT_ccpvdz_cfour.csv` | the same in DZ, 6,265 species |
| `data/geometries_final.json` | geometries (angstrom), charges, multiplicities |
| `data/all_t_atoms.csv` | input of the networks for each atom, TZ: shares of (T) (`T_inv`), [T] (`T4_inv`), E5_ST (`E5_ST_inv`), MP2 (`MP2_inv`) and CCSD (`CCSD_inv`) correlation energy, and squared amplitudes (`t1sq`, `t2sq`). The columns `T`, `T4` and `E5_ST` are from localized orbitals and are not used |
| `data/all_pops.csv` | alpha and beta populations of each atom, correlated electrons only |
| `data/oof_nn_sc.csv` | our cross-validated predictions, for comparison: `sc_dz` = NN/DZ, `sc_t` = NN/0 |
| `data/oof_nn_dz.csv`, `data/oof_noccsdt.csv` | those of LIN/DZ (`lin`) and of the networks that are not size-consistent; `report` prints them too |

Energies are in hartree, `dT_...kcal` in kcal/mol. The names are those of the other files in this repository, but `DIAT_...` and `HET_...` have the prefix `GMTKN55_` here. 44 of the 6,304 species are not used for training: `scripts/nn_dz.py` leaves out those without DZ results
at the time of the training or with another SCF state, and `scripts/nn_sc.py` leaves out `MET_0662_H2HeN`.

The data are the original files of the training. One value was corrected later: E(CCSD(T))/TZ of `GMTKN55_AHB21_16A`. The correct value is in
`energies/total_energies.csv`; it changes ΔE_CCSDT of this species by 0.002 kcal/mol.

## Results to expect
`fit` prints the mean absolute error on the training data: 0.0019 kcal/mol for NN/DZ and 0.0052 for NN/0 in the original run. The full cross-validation gave 0.0063
and 0.0177 kcal/mol for the 5,358 molecules. A new training gives slightly different networks, because the arithmetic of GPUs and program versions differs.

## Adding your own molecules
    python ../networks/dT_network/dt_pyscf.py mol.xyz
    python add_molecule.py mol_dT/steps.json --name MY_mol --ccsdt_tz E_CCSDT --scf_tz E_SCF
    python train.py check
    python train.py fit --out my_networks

The first command calculates everything except the reference value. `E_CCSDT` is the total CCSDT/TZ energy, which you have to calculate with a program of your choice, with
the same geometry, SCF state, frozen orbitals and basis set (`GENBAS` in `networks/dT_network`). `E_SCF` is the SCF energy of that calculation; the program compares it. Copy `data/` before
you add molecules. To predict with your networks, copy `sc_dz_final.pt` and `sc_t_final.pt` from `my_networks` to `networks/dT_network/network/` (keep the old ones).

New elements also have to be added to the lists `ELEMENTS` and `ZN` in the scripts and to `core.py` and the basis set files; we did not test this. For another basis set, all
data have to be calculated again.

## What was tested
In a copy of this repository, with Python 3.13 and the versions in `requirements.txt`, on a CPU:
- `check` and `lin`. `lin` gives the published coefficients.
- `fit`, `cv` and `report` with only a few epochs. The complete training was not repeated with this folder.
- The published networks, applied to the data of this folder, give the training errors above, and the 25 folds contain the same species as in the original run.
- `add_molecule.py` with water, followed by `check`, a short `fit` and a prediction with the new network.
