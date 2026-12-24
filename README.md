# **LigSolScreen**

Machine-learning models for screening lignin solvents, trained on COSMO-SAC calculations.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Zaheer6134/LigSolScreen/blob/main/notebook/LigSolScreen.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

Lignin is an abundant aromatic biopolymer, but its composition, linkages and molecular weight vary between feedstocks, which makes it hard to choose a solvent for it. Experimental solubility data are scarce. LigSolScreen therefore learns from COSMO-SAC calculations instead of experiments.

For a given lignin and solvent, the models predict the logarithmic activity coefficient of lignin at infinite dilution, $\ln\gamma^{\infty}$. **A lower (more negative) value means a more favourable lignin–solvent interaction.**

## Quick start

1. Open the [Colab notebook](https://colab.research.google.com/github/Zaheer6134/LigSolScreen/blob/main/notebook/LigSolScreen.ipynb). Nothing has to be installed on your computer.
2. Choose *Runtime → Run all* to see an example, which ranks DMSO, GVL, benzene and other common solvents for an example lignin.
3. Choose Model A or Model B from the drop-down list.
4. Enter the lignin's molecular weight, H/G/S composition and linkage fractions (β-O-4, β-5, 5-5, 4-O-5, β-1, α-O-4, β-β).
5. Choose the solvents:
   - by name, from the table of 135 solvents,
   - with your own descriptor values, typed into the notebook, or
   - from an Excel file with many solvents. A template is provided.
6. Rank the solvents, plot the ranking and download the results as a CSV file.

If you give a SMILES code for a solvent, its molar mass and planarity (PBF) are calculated with [RDKit](https://www.rdkit.org). PBF depends on the 3D shape of the molecule. The notebook averages it over 30 conformers, so it can differ from the values in the solvent table, mainly for flexible molecules.

## Repository contents

```
LigSolScreen/
├── models/
│   ├── model_A_kamlet_taft.cbm      CatBoost Model A
│   ├── model_B_sigma_profile.cbm    CatBoost Model B
│   ├── model_info.json              input order, training ranges, parameters and errors
│   └── solvent_descriptors.csv      descriptors of 135 solvents
├── notebook/
│   └── LigSolScreen.ipynb           Google Colab notebook
├── LICENSE
└── README.md
```

## Models

Both models are [CatBoost](https://catboost.ai) regressors.

| | Model A | Model B |
|---|---|---|
| Solvent descriptors | Kamlet–Taft α, β, π* | σ-profile surface fractions and peak positions |
| Lignin models | 273 | 273 |
| Solvents | 67 | 135 |
| Observations | 18,291 | 36,855 |
| Inputs | 17 | 20 |
| Test R² | 0.9957 | 0.9953 |
| Test RMSE | 1.759 | 1.549 |
| Test MAE | 0.805 | 0.734 |
| 5-fold CV RMSE | 2.468 | 1.996 |
| 5-fold CV MAE | 0.978 | 0.838 |

Errors are in units of $\ln\gamma^{\infty}$. The test set is a random 20% of the data, and cross-validation was run on the other 80%. The cross-validated errors are the more conservative estimate. The two models were trained on datasets of different size, so their errors do not show by themselves which descriptor set is better.

**Which model should I use?** Model B covers more solvents. Model A needs only Kamlet–Taft parameters, dipole moment, molar mass and planarity, which is convenient for a new solvent. If both are available, compare them.

### Training data

The models were trained on 273 lignin structures generated with LigninBuilder (birch, *Miscanthus* and spruce), all with a molar mass below 10,000 g/mol. σ-Profiles come from DFT calculations (Gaussian 16, BP86/TZVP, C-PCM). Activity coefficients come from COSMO-SAC-2010, using the open-source implementation of Bell et al. The training dataset is not part of this repository.

## Inputs

These are the column names used inside the models. The notebook uses shorter names, such as `5-5`, `β-O-4`, `dipole_moment` and `PBF`.

### Lignin (both models)

| Column | Meaning |
|---|---|
| `MW` | Molecular weight, g/mol |
| `H_frac`, `G_frac`, `S_frac` | Monolignol fractions, which add up to 1 |
| `beta-O-4_frac`, `beta-5_frac`, `5-5_frac`, `4-O-5_frac`, `beta-1_frac`, `alpha-O-4_frac`, `beta-beta_frac` | Interunit linkage fractions, which add up to 1 |

### Solvent

| Column | Model | Meaning |
|---|---|---|
| `α`, `β`, `π*` | A | Kamlet–Taft parameters |
| `sol_surf_frac_nhb`, `sol_surf_frac_oh`, `sol_surf_frac_ot` | B | Surface fractions of the non-hydrogen-bonding, OH and other hydrogen-bonding parts of the σ-profile |
| `sol_sigma_max_nhb`, `sol_sigma_max_oh`, `sol_sigma_max_ot` | B | Peak position (σ, e/Å²) of each part; `-0.025` is used when the part is absent |
| `sol_dipole_moment_cpcm/D` | A, B | Dipole moment, D |
| `sol_MW` | A, B | Molar mass, g/mol |
| `sol_planarity_PBF` | A, B | Plane of best fit (PBF) planarity descriptor of the whole molecule, including hydrogen atoms; 0 means flat |

`solvent_descriptors.csv` holds these values for 135 solvents, so solvents in the table can be selected by name. The column `KT_reference` gives the source of the Kamlet–Taft parameters. Most come from [Marcus (1993)](https://doi.org/10.1039/cs9932200409). Thirteen solvents, such as phenol, sulfolane and nitrobenzene, use the values compiled in the Supporting Information of [Wojeicchowski et al. (2021)](https://doi.org/10.1021/acssuschemeng.1c02621). The values for solketal, 2-methyltetrahydrofuran, *p*-cymene and triacetin were measured in this work with N,N-diethyl-4-nitroaniline, 4-nitroaniline and Reichardt's dye.

## Use the models in Python

```bash
git clone https://github.com/Zaheer6134/LigSolScreen.git
cd LigSolScreen
pip install catboost pandas
```

```python
import json
import pandas as pd
from catboost import CatBoostRegressor

info = json.load(open("models/model_info.json", encoding="utf-8"))["B"]
model = CatBoostRegressor().load_model("models/" + info["file"])
solvents = pd.read_csv("models/solvent_descriptors.csv", encoding="utf-8-sig").set_index("solvent")

lignin = {"MW": 2000, "H_frac": 0.0, "G_frac": 0.5, "S_frac": 0.5,
          "beta-O-4_frac": 0.6, "beta-5_frac": 0.1, "5-5_frac": 0.05, "4-O-5_frac": 0.05,
          "beta-1_frac": 0.05, "alpha-O-4_frac": 0.05, "beta-beta_frac": 0.1}

row = {**lignin, **solvents.loc["dmso"].to_dict()}
X = pd.DataFrame([row])[info["features"]].astype(float)   # keep this column order
print(model.predict(X))
```

CatBoost also returns a number when a descriptor is missing. Do not use such a prediction. The notebook leaves these cases empty.

## Limitations

- The models reproduce COSMO-SAC at infinite dilution. They do not predict a measured solubility. Differences from experiment also include the error of COSMO-SAC itself and the effect of finite concentration.
- In the random split, every lignin and solvent in the test set also occurs in the training set. Expect larger errors for solvents and lignins that the models have not seen.
- Predictions outside the training ranges in `model_info.json` are extrapolations. The notebook marks them.
- Hexafluoroisopropanol (HFIP) is an outlier that Model A handles poorly. Use the models with caution for solvents with such unusual properties.
- The solvent table also contains compounds that are solid at room temperature.

## Citation

A manuscript that describes these models is in preparation. The citation will be added here when it is available. Until then, please cite this repository.

## License

Released under the [MIT License](LICENSE).

## Contact

Please open an [issue](https://github.com/Zaheer6134/LigSolScreen/issues) for questions or problems.
