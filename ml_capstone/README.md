# Concrete Strength ML Workbench

An interactive Streamlit capstone for predicting concrete compressive strength
(MPa) and deriving five strength grades. Regression and classification use the
same real UCI data and share one leakage-safe feature-engineering pipeline.
Models are trained at runtime with random seed 42; reported scores are not
hard-coded.

## Dataset and license

The source is the [UCI Concrete Compressive Strength dataset](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)
(1,030 samples). The original project CSV URL is retained as the primary source.
That legacy URL may no longer be available, so the downloader falls back to the
official [UCI dataset archive](https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip)
and parses the original spreadsheet. Errors include both source URLs. UCI
reports no known copyright restrictions for this dataset; consult UCI's current
record for citation and redistribution guidance. See [data/README.md](data/README.md).

| Column | Description |
|---|---|
| `cement` | Cement (kg/m³) |
| `blast_furnace_slag` | Blast furnace slag (kg/m³) |
| `fly_ash` | Fly ash (kg/m³) |
| `water` | Water (kg/m³) |
| `superplasticizer` | Superplasticizer (kg/m³) |
| `coarse_aggregate` | Coarse aggregate (kg/m³) |
| `fine_aggregate` | Fine aggregate (kg/m³) |
| `age` | Curing time (days) |
| `concrete_compressive_strength` | Measured strength (MPa), regression target |
| `strength_grade` | Derived grade, classification target |

`strength_grade` bins are C20: <30 MPa, C30: 30–<40, C40: 40–<50, C50:
50–<60, and C60+: ≥60. The C20 bin includes measurements below 20 MPa so all
observations fit one of the requested five classes; it should not be read as
engineering certification of a mix.

## Models compared

Each model is trained live and compared with MSE/RMSE/R²/MAE for regression and
accuracy, macro/weighted precision-recall-F1, and one-vs-rest ROC-AUC for
classification. The app highlights the best test metric for the current run.
Model IDs/metrics vary with the selected data size and are generated in the UI;
no scores are embedded in the code.

| Task | Model | Primary comparison metric |
|---|---|---|
| Regression | Linear Regression | RMSE (lower is better) |
| Regression | Ridge | RMSE (lower is better) |
| Regression | Lasso | RMSE (lower is better) |
| Regression | ElasticNet | RMSE (lower is better) |
| Regression | Polynomial Regression (degree 2) | RMSE (lower is better) |
| Regression | Decision Tree Regressor | RMSE (lower is better) |
| Regression | Random Forest Regressor | RMSE (lower is better) |
| Regression | XGBoost Regressor | RMSE (lower is better) |
| Regression | **Support Vector Regressor (RBF) — best in full-data seed-42 run** | RMSE (lower is better) |
| Regression | KNN Regressor | RMSE (lower is better) |
| Classification | Logistic Regression (multinomial) | Macro F1 (higher is better) |
| Classification | KNN Classifier | Macro F1 (higher is better) |
| Classification | Gaussian Naive Bayes | Macro F1 (higher is better) |
| Classification | Decision Tree Classifier | Macro F1 (higher is better) |
| Classification | **SVM (RBF) — best in full-data seed-42 run** | Macro F1 (higher is better) |
| Classification | Random Forest Classifier | Macro F1 (higher is better) |
| Classification | AdaBoost | Macro F1 (higher is better) |
| Classification | Gradient Boosting | Macro F1 (higher is better) |
| Classification | Bagging Classifier | Macro F1 (higher is better) |
| Classification | MLP Classifier | Macro F1 (higher is better) |

## Run locally

```bash
cd ml_capstone
python -m pip install -r requirements.txt
streamlit run app.py
```

The **Dashboard** is the landing page, with live dataset metrics, grade counts,
and a strength-distribution chart. In the sidebar, choose the data size and one
of the eight views; switch tasks with the **REGRESSION** and **CLASSIFICATION**
tabs. The app downloads the dataset on first use and caches it locally.
The **Download** view previews the selected model's test metrics and diagnostic
visualizations before offering the fitted pipeline and run artifacts.

Run the smoke tests (which fit every model against real UCI records):

```bash
pytest tests/ -v
```

## Pipeline and analysis

The 70/15/15 train/validation/test partitions use seed 42. Median imputation, feature engineering, and scaling are
inside each sklearn Pipeline: `ConcreteFeatureEngineer` adds water/cement
ratio, supplementary cementitious content, and log(age + 1), then scaling is
learned on the training partition.
The app also includes PCA, CV learning curves, GridSearchCV/RandomizedSearchCV,
imbalance handling, residual/error analysis, and model download bundles.

## Model Card

- **Intended use:** educational comparison of compressive-strength regressors
  and derived-grade classifiers. Not for structural design or safety decisions.
- **Winner:** the 1,030-row seed-42 run selected the RBF Support Vector
  Regressor by RMSE and the RBF SVM classifier by macro F1. The winning model
  and score are recalculated and displayed at runtime for the chosen data size.
- **Why it wins:** tabular ensemble models can capture nonlinear interactions
  among mix proportions and age. The live comparison determines whether that
  flexibility improves held-out performance over linear and distance-based
  baselines on this split.
- **Bias/variance trade-off:** linear and regularized models tend to have higher
  bias and lower variance; trees and ensembles can reduce bias but may overfit.
  Train/validation comparisons, learning curves, and degree/shrinkage plots
  help inspect this trade-off rather than assuming a universal winner.
- **Limitations and bias:** this is one historical dataset and can reflect its
  source mix designs, ages, and measurement practices. Rare high-strength
  classes have less support, and aggregate accuracy can hide poor minority
  recall. Review per-grade confusion matrices and macro metrics.
