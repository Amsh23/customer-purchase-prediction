# 🛒 Customer Purchase Prediction

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-006600)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-ready-F9AB00?logo=googlecolab&logoColor=white)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Amsh23/customer-purchase-prediction/blob/main/notebooks/final/Customer_Purchase_Prediction_FINAL.ipynb)

A university team project that predicts whether an online shopping session will end in a purchase.

## Objectives

- Clean and validate the session data.
- Find the behaviours associated with buying.
- Train and compare classical models and a neural network built from scratch in NumPy.
- Evaluate them fairly on an imbalanced target.

## Dataset

Online Shoppers Purchasing Intention data (UCI Machine Learning Repository). Each row is one browsing session.

| Property | Value |
|---|---|
| Sessions | 12,330 |
| Columns | 18 (17 features + `revenue`) |
| Purchases | 1,908 (15.47%) |
| Missing values | 0 |
| Exact duplicate rows | 125, kept because there is no session ID |
| Months present | 10 (no January or April) |

| Feature group | Columns |
|---|---|
| Page visits and time | `administrative`, `informational`, `product_related` and their `_duration` columns |
| Web analytics | `bounce_rates`, `exit_rates`, `page_values` |
| Time | `month`, `special_day`, `weekend` |
| Visitor and technical | `visitor_type`, `operating_systems`, `browser`, `region`, `traffic_type` |

## Technologies

Python, pandas, NumPy, SciPy, Matplotlib, seaborn, scikit-learn, imbalanced-learn (SMOTE), XGBoost, joblib, tabulate, Jupyter / Google Colab.

## Role 1: central configuration (Amir)

`00_config.py` is the shared configuration entry point for the project. It is import-only and has no command-line input or output. It centralizes:

- Random seed, test size, feature-selection count and quick-run switch.
- Data, output, model and report paths resolved from the project root.
- Preprocessing settings in `PREPROCESSING_CONFIG`.
- Neural-network settings in `MODEL_CONFIG`.
- The `project_path(filename)` helper for consistent file access.

The final notebook remains self-contained and unchanged. Future split project scripts should import `00_config.py` instead of duplicating these settings.

The central module sets `EPOCHS = 100` for the split workflow. The existing notebook keeps its embedded 150-epoch setting, so the notebook itself is unchanged by Role 1.

This repository contains the complete project, organized by notebook purpose and team role. Role-specific dataset copies are preserved where the original role notebooks expect local inputs.

### Current run order

1. Import `00_config.py` when using split project scripts.
2. Open the final notebook from the Colab badge above and choose **Runtime → Run all**.
3. Upload `cleaned_customer_purchase_dataset.csv` when prompted if it is not already available in `data/`.

## Workflow

```mermaid
flowchart LR
    A[Cleaning] --> B[EDA and charts] --> C[Stratified 80/20 split]
    C --> D[Scaling, one-hot, SMOTE] --> E[Model training] --> F[Evaluation]
```

Scaling, encoding and SMOTE are learned from training data only. During cross-validation they are refitted inside each fold.

## Models

| Model | Tuning |
|---|---|
| Logistic Regression | Grid search, 5-fold stratified CV, F1 |
| Decision Tree | Grid search, 5-fold stratified CV, F1 |
| Random Forest | Grid search, 5-fold stratified CV, F1 |
| XGBoost | Grid search, 5-fold stratified CV, F1 |
| Custom backpropagation network | 16 ReLU units, sigmoid output, 150 epochs, batch size 64, learning rate 0.01 |

## Evaluation

Accuracy, precision, recall, F1, ROC-AUC, specificity, balanced accuracy, confusion matrices and error-cost scenarios. A baseline that always predicts "no purchase" is included. It reaches 84.5% accuracy while finding no buyers, so accuracy alone is not enough.

## Results

Test set: 2,466 sessions, 382 purchases, random seed 42.

| Model | CV F1 | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Decision Tree | 0.675 | 0.888 | 0.615 | 0.741 | 0.672 | 0.907 |
| Custom Backprop NN | n/a | 0.857 | 0.525 | 0.793 | 0.632 | 0.918 |
| Logistic Regression | 0.665 | 0.865 | 0.548 | 0.741 | 0.630 | 0.871 |
| Random Forest | not yet run | | | | | |
| XGBoost | not yet run | | | | | |

**This comparison is incomplete.** The full Random Forest and XGBoost searches have not been run for the final pipeline, so no overall best model is claimed. Run the notebook with `QUICK_RUN = False` to fill in these rows.

The figures were computed with the notebook's pipeline, parameter grids and folds, using a resumable script (scikit-learn 1.9.1). Other library versions may give slightly different numbers.

## Repository structure

```
.
├── 00_config.py
├── README.md
├── .gitignore
├── data/
│   ├── cleaned_customer_purchase_dataset.csv
│   ├── role6_arian/
│   │   └── cleaned_customer_purchase_dataset.csv
│   └── role8-Ali-Akhondi/
│       └── cleaned_customer_purchase_dataset.csv
├── notebooks/
│   ├── final/
│   │   └── Customer_Purchase_Prediction_FINAL.ipynb
│   ├── master/
│   │   └── Customer_Purchase_Prediction_MASTER.ipynb
│   └── roles/
│       ├── pouria/data_celaning_pouria.ipynb
│       ├── parsa/EDA_parsa.ipynb
│       ├── ali/EDA_charts_ali.ipynb
│       ├── nika/role5-nika.ipynb
│       ├── arian/role6.ipynb
│       ├── arsam/role7-arsam.ipynb
│       └── ali-akhondi/Role8_Ali.ipynb
└── artifacts/
    ├── role6_arian/
    │   ├── *.pkl
    │   └── *.csv
    └── role8-Ali-Akhondi/
        └── *.csv
```

Running the notebook creates `reports/` (tables, findings, figures), `outputs/` (cleaned data, preprocessor, models) and `project_outputs.zip`.

## Run in Google Colab

1. Click the **Open In Colab** badge above. It opens the final notebook directly from this GitHub repository.
2. Choose **Runtime → Run all**.
3. When prompted, upload `cleaned_customer_purchase_dataset.csv` from `data/`, or upload the raw `online_shoppers_intention.csv`.
4. Download `project_outputs.zip` when the run finishes.

The full grid search can take an hour or more. For a fast check, set `QUICK_RUN = True` in the setup section. Quick-run scores should not be reported.

To run locally, keep the data file in `data/` and install:

```bash
pip install numpy pandas scipy matplotlib seaborn scikit-learn imbalanced-learn xgboost tabulate joblib jupyter
```

## Team contributions

| Member | Contribution |
|---|---|
| Pouria | Data cleaning and quality checks |
| Parsa | Exploratory data analysis and statistical tests |
| Ali | EDA charts; final evaluation (Role 8) |
| Nika | Preprocessing pipeline (Role 5) |
| Amir | Central configuration; project categorization, management and full project integration |
| Arian | Preprocessing and classical models (Role 6) |
| Arsam | Model training, custom neural network and model comparison (Role 7) |

## Limitations and future work

- The data has no session ID, so duplicates cannot be confirmed. The reference split has 29 test rows whose features also appear in training.
- SMOTE interpolates one-hot columns. SMOTENC is worth comparing.
- Add PR-AUC and tune the decision threshold on validation data.
- Give the neural network a validation set or cross-validation.
- The data covers only 10 months, so test on newer and full-year data before real use.
