Predicted ΔE_CCSDT(cc-pVTZ) (dT in the files) of the 44 training-set species without predictions (28 December 2026)

python3 predict_missing.py      reads inputs/ and ../dT_network, ../notSC_and_LIN, writes predictions.csv (about 10 s, no GPU)
                                needs python 3 with numpy, pandas, scikit-learn and torch
predictions.csv                 results in kcal/mol; columns "raw ..." = model values before ΔE_CCSDT = 0 is set for species without triples

28 species have two or fewer correlated electrons: no triple excitations, ΔE_CCSDT = 0.
16 species: LIN/DZ, NN/DZ, NN/0 and notSC-NN/DZ from the final models, which were not trained on them.
  notSC-NN/0 was trained on all of them, so its values are from cross-validation (also LIN/DZ and notSC-NN/DZ of MET_0662_H2HeN).
All 44 species have cc-pVDZ values. inputs/ccpvdz.csv says where from: CFOUR, or PySCF for KO2, PO and the K atom.
PO (GMTKN55_G21EA_EA_23N): <S2> is 0.902 in cc-pVDZ and 0.772 in cc-pVTZ. LIN/DZ, NN/DZ and notSC-NN/DZ are uncertain and not in the mean errors.
P2+ (GMTKN55_G21IP_IP_76): cc-pVTZ is the 2Sigma_g+ state, cc-pVDZ another SCF state. Disregard LIN/DZ, NN/DZ and notSC-NN/DZ; they are not in the mean errors.
