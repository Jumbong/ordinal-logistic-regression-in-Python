# Ordinal Logistic Regression in Python

This project builds and validates an ordinal logistic regression model on a synthetic corporate credit panel. It assigns seven simulated grades from CCC/C (1) to AAA (7).

## Reproduce the analysis

Use Python 3.13. From the repository root, create an environment and launch Jupyter.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

Open `02_CODES/launch.ipynb` and run all cells. The notebook generates 26,620 observations for 2,961 fictional firms with seed `42`, writes them to `01_INPUTS/firms_credit_panel_synthetic.csv` and saves every result in `03_OUTPUTS/`. It uses 1985–2010 for training and testing and reserves 2011–2013 for out-of-time evaluation. [Notebook](02_CODES/launch.ipynb) · [Generator](02_CODES/simulate_firms.py)

## Project structure

- `01_INPUTS/` holds the synthetic panel used to produce the results, with its data license.
- `02_CODES/` holds the notebook and the Python modules. The modules follow the workflow, from `a_data_target_analysis.py` through `k_article_tables.py`; `simulate_firms.py` generates the data.
- `03_OUTPUTS/` holds the figures, the model selection workbook and the article tables.

## Results

- Diagnostics and performance for the 1,023 subsets of the 10 LASSO-selected drivers, written at each run. [Model selection workbook](03_OUTPUTS/ordinal_model_selection.xlsx)
- Mean risk driver values by observed grade. [Risk driver profiles](03_OUTPUTS/risk_driver_profiles.png)
- Validation of the nine-driver model (R6, RSIZE, EXRET, R31, R1, R19, R20.Altman2, R9, MB) on Train, Test and OOT. The model ranks first by penalized Somers’ D among candidates that pass the significance and sign criteria. The proportional-odds and residual-independence tests both reject their null hypotheses for this model. [Confusion matrices](03_OUTPUTS/model_confusion_matrices.png) · [Rating replication tables](03_OUTPUTS/model_signed_replication.png)
- Article tables: [drivers after the multicollinearity screen](03_OUTPUTS/table_retained_drivers.png) · [sense of risk](03_OUTPUTS/table_risk_sense.png) · [best models](03_OUTPUTS/table_best_models.png) · [final model](03_OUTPUTS/table_final_model.png)

## Data & licensing

- Code: MIT License. [License text](LICENSE)
- Synthetic data (`01_INPUTS/firms_credit_panel_synthetic.csv` and any file the generator writes): CC0 1.0 Universal, public domain dedication. Anyone can copy, modify and redistribute it for any purpose, including commercial use. [Data license](01_INPUTS/LICENSE) · [Download the CSV](https://raw.githubusercontent.com/Jumbong/ordinal-logistic-regression-in-Python/main/01_INPUTS/firms_credit_panel_synthetic.csv)

The generator reads no external records. It reuses only the public column names and definitions of the WU Vienna teaching dataset, the 1985–2013 period, and value ranges set from economic bounds. [Schema documentation](https://statmath.wu.ac.at/~hornik/DTM/firms.pdf) The original dataset is not part of this repository and carries no license; readers who want to apply the method to it should check its terms of use first.
