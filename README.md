# Giant Planet Host Prediction

This repository applies supervised machine learning to an imbalanced binary classification problem in astrophysics: predicting whether a star is a known giant-planet host from its stellar elemental abundances.

## Project overview

Using a processed Hypatia-based dataset cross-matched with exoplanet detections, this project compares three classifiers:
- Logistic Regression
- Random Forest
- XGBoost

Because the dataset is strongly imbalanced, the workflow includes several imbalance-aware strategies:
- stratified train/validation/test splitting
- median imputation for missing abundance values
- class weighting
- SMOTE oversampling
- decision-threshold tuning
- PR-AUC, ROC-AUC, precision, recall, and F1 evaluation

The best-performing pipeline was XGBoost with SMOTE and threshold tuning, showing that multielement abundance patterns contain measurable but limited predictive information for giant-planet host classification.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── Physics_C170M.ipynb
├── src/
│   ├── data_loading.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── tuning.py
│   └── evaluation.py
├── data/
├── figures/
└── results/
```

## Dataset

The project uses a processed stellar abundance dataset derived from the Hypatia Catalog and cross-matched with giant exoplanet host labels. In the notebook, the target variable is:
- `Exo = 1`: known giant-planet host
- `Exo = 0`: no currently detected giant planet

To run the notebook locally, place the dataset file in the `data/` folder and update the path in the notebook if needed.

## Main workflow

1. Load the processed stellar abundance dataset
2. Remove non-feature metadata columns
3. Drop high-missingness abundance features
4. Split into train, validation, and test sets using stratification
5. Impute missing values with the training-set median
6. Train baseline Logistic Regression, Random Forest, and XGBoost models
7. Tune models with class weighting, GridSearchCV, SMOTE, and threshold optimization
8. Evaluate final performance on the held-out test set

## Main result

The final XGBoost pipeline achieved the strongest overall performance among the tested models, indicating that abundance-space structure carries real but modest signal for giant-planet host prediction.

## How to run

### Option 1: Jupyter Notebook

Open the notebook:

```bash
jupyter notebook notebooks/Physics_C170M.ipynb
```

### Option 2: Google Colab

Upload the notebook to Colab and update the dataset path so it points to your uploaded CSV instead of a Google Drive-specific location.

## Recommended cleanup before pushing

Before publishing this repository, update the notebook to:
- remove `drive.mount(...)`
- replace Google Drive paths with a relative path like `data/your_file.csv`
- consolidate duplicate imports
- add markdown headers for each major section
- optionally move reusable functions into `src/`

## Future improvements

- move repeated training and evaluation logic into reusable Python modules
- save generated figures to `figures/`
- export final metrics tables to `results/`
- add a smaller demo dataset or instructions for data access

## Acknowledgments

This project uses a processed Hypatia-derived stellar abundance dataset and was developed as part of a physics machine learning course project.
