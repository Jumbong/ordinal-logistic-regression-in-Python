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

Open `launch.ipynb` and run all cells. The notebook generates 26,620 observations for 2,961 fictional firms with seed `42` and writes `01_INPUTS/firms_credit_panel_synthetic.csv`. It uses 1985–2010 for training and testing and reserves 2011–2013 for out-of-time evaluation. [Notebook](launch.ipynb) · [Generator](simulate_firms.py)

## Data & licensing

The simulation follows the published column definitions of the WU Vienna teaching dataset. All firm records, financial variables, ratings and defaults are generated independently. [Schema documentation](https://statmath.wu.ac.at/~hornik/DTM/firms.pdf)

The synthetic CSV in `data/` is dedicated to the public domain under CC0 1.0 Universal. Anyone can download, copy, modify and redistribute it for any purpose, including teaching, research and commercial use. [Download the CSV](https://raw.githubusercontent.com/Jumbong/ordinal-logistic-regression-in-Python/main/data/firms_credit_panel_synthetic.csv) · [Data license](data/LICENSE)

## Project structure

- `launch.ipynb` runs the analysis from input preparation through model validation.
- The Python modules at the root follow the workflow, from `a_data_target_analysis.py` through `i_model_validation.py`.
- `01_INPUTS/` is created locally for the dataset and ignored by Git.
- `02_OUTPUTS/` contains the workbook and figures.

## Results

- Diagnostics and performance for the 2,047 subsets of the 11 LASSO-selected drivers. [Model selection workbook](02_OUTPUTS/ordinal_model_selection.xlsx)
- Mean risk driver values by observed grade. [Risk driver profiles](02_OUTPUTS/risk_driver_profiles.png)
- Validation of the nine-driver model on Train, Test and OOT. The model ranks first by penalized Somers’ D among candidates that pass the significance and sign criteria. The proportional-odds and residual-independence tests both reject their null hypotheses for this model. [Confusion matrices](02_OUTPUTS/model_confusion_matrices.png) · [Rating replication tables](02_OUTPUTS/model_signed_replication.png)

## License

The project code is licensed under the MIT License. [License text](LICENSE)
