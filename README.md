# CCSDT-delta-networks

This repository provides neural networks that predict the difference between CCSDT and CCSD(T) energies, ΔE_CCSDT = E(CCSDT) - E(CCSD(T)), in the cc-pVTZ basis set
from smaller calculations. It also contains the geometries, total energies, training data and programs of the paper "How Much of CCSDT − CCSD(T) Must One
Calculate? Δ-Scaling with Neural Networks".

DOI of the data set: https://doi.org/10.5281/zenodo.25881288

## Manual
**The program has a complete manual: [manual.pdf](manual.pdf).** It explains the installation, how to run a molecule with PySCF or with CFOUR, all keywords,
the warnings and error messages, the accuracy and limits, and the time and memory needed.

## Models
Three models can be used for a new molecule:

- **NN/DZ** (default, most accurate): needs CCSD(T) with cc-pVTZ, and CCSD(T) and CCSDT with cc-pVDZ.
- **NN/0**: needs no CCSDT calculation.
- **LIN/DZ**: a linear expression with seven coefficients, without a neural network. It needs the same calculations as NN/DZ.

## How to use the program
To predict ΔE_CCSDT for a molecule, follow these steps:

- Install the Python packages:

```pip install -r requirements.txt```

- Go to the folder of the program and test the installation:

```cd networks/dT_network```

```python test_install.py```

- Prepare the geometry of the molecule as an xyz file, as in `networks/dT_network/examples/`, and run everything with PySCF:

```python dt_pyscf.py examples/water.xyz```

Expected for water: ΔE_CCSDT(DZ), calculated, -0.0814 kcal/mol; NN/DZ, -0.0541 kcal/mol. With CFOUR for the expensive steps: `dt_cfour.py`. All options are in
`manual.pdf`. `network/sc_dz_final.pt` is NN/DZ, `network/sc_t_final.pt` is NN/0.

`--model` selects another model: `NN/0` needs no CCSDT calculation, `LIN/DZ` is the linear expression without a network. For example,
`python dt_pyscf.py examples/water.xyz --model LIN/DZ` gives -0.0366 kcal/mol.

The networks that are not size-consistent need CFOUR outputs: `python networks/notSC_and_LIN/predict_dT.py CCSD_T_TZ.out --dz CCSD_T_DZ.out CCSDT_DZ.out`. In its table `linear`
is LIN/DZ, `dT` is notSC-NN/DZ and `dT_no_ccsdt` is notSC-NN/0 (`nn_dz_final.pt` and `nn_noccsdt.pt`).

LIN/DZ is the sum of coefficient times term in `networks/LIN_DZ_coefficients.csv`, with all terms in kcal/mol: M = E(MP2) - E(CCSD),
(T) = E(CCSD(T)) - E(CCSD), E5_ST as in the table of `energies/total_energies.csv` below. These coefficients were used for the LIN/DZ values of the new molecules in all tables.

## Training the networks
    cd training
    python train.py check
    python train.py fit
    python train.py cv

`check` tests the installation, `fit` trains the final networks on all 6,260 species, and `cv` repeats the cross-validation. `training/README.md` explains the data, the
settings, how to add molecules, and what was tested.

## Definitions and files
ΔE_CCSDT = E(CCSDT) - E(CCSD(T)), also written T̂₃ - (T). In the tables and programs, whose names have only plain characters, it is called `dT`:
`dT_TZ` is ΔE_CCSDT(TZ) and `dT_DZ` is ΔE_CCSDT(DZ).

TZ = cc-pVTZ without d functions on hydrogen. DZ = cc-pVDZ without p functions on hydrogen. Frozen core.

**Weights of the networks:** `networks/weights/`: `NN-DZ.pt`, `NN-0.pt`, `notSC-NN-DZ.pt`, `notSC-NN-0.pt`. They are PyTorch files and copies of the
files that the programs use: `sc_dz_final.pt` and `sc_t_final.pt` in `networks/dT_network/network/`, `nn_dz_final.pt` and `nn_noccsdt.pt` in
`networks/notSC_and_LIN/`. LIN/DZ has no network; its coefficients are in `networks/LIN_DZ_coefficients.csv`.

**Units:** total energies in hartree; ΔE_CCSDT and predictions in kcal/mol (1 hartree = 627.509474 kcal/mol); geometries in angstrom;
wall times in seconds.

| File | Content |
|---|---|
| `ESI_total_energies_and_dT.xlsx` | workbook of the Supporting Information: energies, ΔE_CCSDT, predictions, reactions, mean errors as formulas |
| `manual.pdf` | manual of the program; the same file is in `networks/dT_network/` |
| `geometries/training_6304_species.xyz` | geometries of the training set |
| `geometries/new_molecules_96.xyz` | geometries of the molecules calculated after the training |
| `energies/total_energies.csv` | total energies of all 6,400 species |
| `energies/index_of_outputs.csv` | list of the 25,594 CFOUR calculations with energy, date, wall time and checksum |
| `predictions/predictions.csv` | ΔE_CCSDT from CCSDT and from every model, all species |
| `networks/weights/` | weights of the four networks |
| `networks/dT_network/` | program to predict ΔE_CCSDT for a new molecule, with NN/DZ, NN/0 or LIN/DZ; see `manual.pdf` there |
| `networks/LIN_DZ_coefficients.csv` | coefficients of the linear model LIN/DZ |
| `networks/notSC_and_LIN/` | LIN/DZ and the networks that are not size-consistent, notSC-NN/DZ and notSC-NN/0 |
| `networks/example_44_species/` | inputs and script that reproduce the predictions of 44 species |
| `training/` | data and programs to train NN/DZ and NN/0 as in the paper, or with more molecules; see `README.md` there |
| `networks/dT_network.tgz` | the same program as `networks/dT_network/`, as one package (the file named in the Supporting Information) |
| `requirements.txt` | Python packages and the versions used for the tests |

## Geometries
One block per species: number of atoms, then `name charge=... multiplicity=...`, then element and x, y, z. The names are the same in
all files. Prefix = source: GMTKN55 subset, W4-17, W4-11, ISOC7, SML (small molecules), MET (metals and noble gases),
HET (heteroatom molecules), DIAT (diatomic potential curves; `_r150` = 1.50 angstrom).

## energies/total_energies.csv
| Column | Meaning |
|---|---|
| `species` | name, as in the geometry files |
| `group` | `training set`; `training set, potential curve`; `set A` to `set D` (new molecules); `not used` (new molecules that are also in the training set); `other` (naphthalene) |
| `formula`, `charge`, `multiplicity`, `reference` | reference: RHF or UHF |
| `E_SCF_TZ`, `E_MP2_TZ`, `E_CCSD_TZ`, `E_CCSD(T)_TZ`, `E_CCSDT_TZ` | total energies, TZ |
| `E5_ST_TZ` | fifth-order singles-triples term, E(CCSD(T)) - E(CCSD[T]), in hartree |
| `dT_TZ` | ΔE_CCSDT(TZ) = E(CCSDT) - E(CCSD(T)) in kcal/mol |
| the same with `_DZ` | DZ |
| `program_TZ`, `program_DZ` | program and version |
| `remark` | see below |

**Program:** all energies are from CFOUR 2.1, except the DZ energies of KO2 (`MET_0150_KO2`), PO (`GMTKN55_G21EA_EA_23N`) and the K atom
(`GMTKN55_ALKBDE10_K`), which are from PySCF 2.15.1. The CFOUR calculations used the NCC module; the ECC module was used for the DZ
calculations of 10 atoms and atomic ions with one correlated electron, and for CCSDT/DZ of H2KNO and CCaFNO.

**Missing:** NN/DZ and NN/0 are not available for p-benzoquinone (`BQ_C6H4O2`).

**Remarks:** they mark species whose DZ and TZ energies are not directly comparable, and new molecules that are also in the training set.
Example: for P2+ (`GMTKN55_G21IP_IP_76`) the DZ calculation is a different SCF state.

**Frozen orbitals:** 1s for Li to Ne; 1s2s2p for Na to Ar; 1s to 3p for K and Ca; 1s to 3d for Kr. In the K+ complexes CHB6_24 and CHB6_27, K 3s and 3p are
frozen although they lie above O 2s and the lowest C 2s.

**Basis sets:** in `networks/dT_network` (`GENBAS` for CFOUR, `basis.json` for PySCF).

## energies/index_of_outputs.csv
| Column | Meaning |
|---|---|
| `species`, `basis_set`, `level` | the calculation |
| `E_hartree` | total energy printed by CFOUR |
| `output_file`, `bytes`, `sha256` | name, size and SHA-256 checksum of the output file |
| `program`, `program_revision` | version; revision number, if printed by the program (6,106 files) |
| `date` | as printed in the output |
| `threads`, `wall_time_s` | number of threads, wall time in seconds |

19,488 of the listed files were calculated on the ARIS supercomputer, most of them as repetitions of earlier runs; the other 6,106 are from a second computer
cluster. `E_hartree` is the energy in the listed file. It agrees with `total_energies.csv`, which has the energies used in the paper, within 1 microhartree.

## CFOUR outputs (on Zenodo)
The complete CFOUR outputs are too large for GitHub and are only in the Zenodo archive of the paper, https://doi.org/10.5281/zenodo.25881288:

| Folder on Zenodo | Content |
|---|---|
| `all_outputs/` | outputs of the calculations in `energies/index_of_outputs.csv`, four compressed archives (452 MB) |
| `timed_outputs/` | outputs of the 48 molecules with measured times (344 files), with their own index |
| `naphthalene_outputs/` | outputs of naphthalene, CCSD(T)/TZ and CCSDT/TZ |
| `dimer_outputs/` | data of the table of stacked dimers: 30 outputs, energies, geometries, network input |

The energies, geometries, predictions, networks and training data in this repository are the same as on Zenodo.

Any other material associated with this work is available from the author upon reasonable request.

## predictions/predictions.csv
`dT_TZ_CCSDT` and `dT_DZ_CCSDT` are calculated; the other columns are the models of the paper. `predictions_from`: `cross-validation` (the species
and all others with its formula were left out of the training), `final networks`, or `no triples: zero`. For the 16 training-set species
with `final networks`, notSC-NN/0 is from cross-validation, and for `MET_0662_H2HeN` LIN/DZ and notSC-NN/DZ too. Mean errors in the paper
for new molecules use sets A, B and C only.

## Licences and citation
Copyright (c) 2027 Emmanouil Semidalas.

- **Software and trained networks** (all programs, the weights `*.pt` and the coefficients of LIN/DZ): MIT licence, see `LICENSE`.
- **Data and text** (energies, predictions, the workbook, the indexes, the outputs of the calculations, the manual and the README files): Creative Commons Attribution 4.0
  International (CC BY 4.0), see `LICENSE-DATA.txt`.

**Third-party material is not relicensed here:** the basis sets (`GENBAS`, `basis.json`) belong to their authors, and geometries taken from published sets (for example
GMTKN55, W4-17, W4-11 and ISOC7) remain under the terms of their sources. Please cite those sources if you use them. Programs such as CFOUR and PySCF, and the text that
they print in the outputs, have their own terms.

Emmanouil Semidalas  
National and Kapodistrian University of Athens

**References**

If you use this material, please cite: Semidalas E. How Much of CCSDT − CCSD(T) Must One Calculate? Δ-Scaling with Neural Networks. To be published. Data: https://doi.org/10.5281/zenodo.25881288
