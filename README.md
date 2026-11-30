# Ordinal Logistic Regression in Python

This project builds and validates an ordinal logistic regression model for corporate credit ratings. The seven grades range from CCC/C (1) to AAA (7).

## Reproduce the analysis

Use Python 3.13 and install R so that `Rscript` is on your PATH for the initial data setup. From the repository root, create an environment and launch Jupyter.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

Open `launch.ipynb` and run all cells. When the input is missing, the notebook downloads the firms dataset and prepares `01_INPUTS/firms_credit_panel.csv`. It uses 1985–2010 for training and testing and reserves 2011–2013 for out-of-time evaluation. [Notebook](launch.ipynb) · [Data source](https://statmath.wu.ac.at/~hornik/DTM/firms.RData)

## Project structure

- `launch.ipynb` runs the analysis from input preparation through model validation.
- The Python modules at the root follow the workflow, from `a_data_target_analysis.py` through `i_model_validation.py`.
- `01_INPUTS/` is created locally for the dataset and ignored by Git.
- `02_OUTPUTS/` contains the workbook and figures.

## Results

- Diagnostics and performance for the 1,023 candidate models. [Model selection workbook](02_OUTPUTS/ordinal_model_selection.xlsx)
- Mean risk driver values by observed grade. [Risk driver profiles](02_OUTPUTS/risk_driver_profiles.png)
- Six-driver model validation on Train, Test, and OOT. [Confusion matrices](02_OUTPUTS/six_driver_confusion_matrices.png) · [Rating replication tables](02_OUTPUTS/six_driver_signed_replication.png)

## License

The project code is licensed under the MIT License. [License text](LICENSE)
