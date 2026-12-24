# **LigSolScreen**

Machine-learning models for screening lignin solvents, trained on COSMO-SAC calculations.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Zaheer6134/LigSolScreen/blob/main/notebook/LigSolScreen.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

% Macros as in the manuscript preamble
\newcommand{\lngiinfty}{$\ln{\gamma_i^\infty}$}
\newcommand{\sig}{$\sigma$-profile}

\section*{LigSolScreen}

Choosing a solvent for lignin is slow and expensive. Lignin differs from one feedstock to another in monolignol composition, interunit linkages and molecular weight, and a solvent that works well for one lignin may not suit another. \textbf{LigSolScreen} is a machine-learning framework that ranks solvents for a lignin of your choice in seconds, so the laboratory work can focus on the best candidates.

For a given lignin and solvent, the framework predicts the logarithmic activity coefficient of lignin at infinite dilution, {\lngiinfty}. A lower (more negative) value means a more favourable lignin--solvent interaction.

\subsection*{Why use LigSolScreen?}

\paragraph{Screen solvents without quantum calculations.}
Thermodynamic screening with COSMO-type models normally requires a quantum-chemical calculation for every lignin and every solvent. LigSolScreen replaces this step with a trained surrogate. You provide simple descriptors and get a prediction almost instantly. With Model~A you do not need to run any DFT calculation at all.

\paragraph{Screen before you experiment.}
Evaluate large lists of candidate solvents in one run and exclude clearly unsuitable ones before going to the lab. This reduces the number of experiments, the amount of lignin you consume and the time to a shortlist.

\paragraph{Describe your own lignin.}
Lignin is not treated as one fixed structure. You specify its molecular weight, S, G and H fractions and interunit linkage fractions, for example from NMR and GPC characterisation. The same solvent can therefore be ranked differently for softwood, hardwood or herbaceous lignin.

\paragraph{Two ways to describe a solvent.}
\begin{itemize}
    \item \textbf{Model~A} uses Kamlet--Taft parameters ($\alpha$, $\beta$, $\pi^\ast$) together with the dipole moment, molar mass and a molecular planarity descriptor (PBF). It is the practical choice for solvents with known or measured Kamlet--Taft parameters.
    \item \textbf{Model~B} uses {\sig} descriptors instead of Kamlet--Taft parameters. It is useful when Kamlet--Taft parameters are not available, and it covers a larger set of solvents.
\end{itemize}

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
| Test R² | 0.9957 | 0.9953 |
| Test RMSE | 1.759 | 1.549 |
| Test MAE | 0.805 | 0.734 |


**Which model should I use?** Model B covers more solvents. Model A needs only Kamlet–Taft parameters, dipole moment, molar mass and planarity, which is convenient for a new solvent. If both are available, compare them.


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



## Citation

A manuscript that describes these models is in preparation. The citation will be added here when it is available. Until then, please cite this repository.

## License

Released under the [MIT License](LICENSE).

## Contact

Please open an [issue](https://github.com/Zaheer6134/LigSolScreen/issues) for questions or problems.
