# Concrete Strength ML Workbench

An end-to-end machine-learning capstone for exploring concrete mix designs and
predicting compressive strength. The project combines a two-task Streamlit
workbench, reusable scikit-learn pipelines, model evaluation and tuning,
exploratory notebooks, and smoke tests using the real UCI Concrete Compressive
Strength dataset.

> **Educational use only.** Predictions are not structural engineering advice,
> a mix-design specification, or a substitute for laboratory testing or
> professional review.

## What the project does

The app supports two related prediction tasks over the same eight mix-design
measurements:

1. **Regression** predicts measured compressive strength in MPa.
2. **Classification** converts strength into one of five ordered grade labels:
   C20, C30, C40, C50, and C60+.

It trains and compares ten models per task, reports their metrics, visualizes
errors and class behavior, lets users explore preprocessing and tuning, accepts
interactive mix-design inputs, and provides downloadable model and run
artifacts. The dashboard summarizes the selected data sample with live metrics,
grade counts, and a strength-distribution chart.

## Dataset

The app loads the real [UCI Concrete Compressive Strength dataset](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength),
which contains 1,030 observations. It first tries the legacy CSV URL
(`https://archive.ics.uci.edu/ml/machine-learning-databases/concrete/compressive/Concrete_Data.csv`).
If that source is unavailable, it downloads UCI's
[official archive](https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip)
and reads the original spreadsheet. A successful download is cached locally;
download errors identify both URLs.

| Column | Meaning |
|---|---|
| `cement` | Cement (kg/m³) |
| `blast_furnace_slag` | Blast furnace slag (kg/m³) |
| `fly_ash` | Fly ash (kg/m³) |
| `water` | Water (kg/m³) |
| `superplasticizer` | Superplasticizer (kg/m³) |
| `coarse_aggregate` | Coarse aggregate (kg/m³) |
| `fine_aggregate` | Fine aggregate (kg/m³) |
| `age` | Curing age (days) |
| `concrete_compressive_strength` | Measured strength (MPa), regression target |
| `strength_grade` | Derived category, classification target |

The project uses these grade bins:

| Label | Strength range |
|---|---:|
| C20 | <30 MPa |
| C30 | 30 to <40 MPa |
| C40 | 40 to <50 MPa |
| C50 | 50 to <60 MPa |
| C60+ | ≥60 MPa |

**Grade-boundary note:** the source data includes measurements below 20 MPa, but
the requested five labels do not provide a separate category for them. To keep
all 1,030 records in the five-class task, the app groups those observations
under C20. This is a data-binning choice, not an engineering certification.
UCI reports no known copyright restrictions for the dataset; see UCI's current
record for citation and redistribution guidance.

## How it works

### 1. Load, validate, and split

`src/data_loader.py` normalizes UCI column names, converts measurements to
numeric values, derives `strength_grade`, and supports deterministic samples
of 500, 750, or all 1,030 records. Its validation report includes missing
values, duplicate rows, IQR outlier counts, and class distribution.

For training workflows, the data is split into **70% train, 15% validation,
and 15% test** using random seed 42. Classification splits are stratified by
grade. The test set is used for the model comparison metrics; tuning and
diagnostic controls use training and validation data where applicable. Since
the app displays multiple test-set comparisons, treat those rankings as
descriptive rather than as an independent final benchmark.

### 2. Engineer features and prevent preprocessing leakage

The raw eight inputs are extended with:

- `water_cement_ratio` = water ÷ cement
- `supplementary_cementitious` = blast furnace slag + fly ash
- `age_log` = log(age + 1)

Each model is wrapped in an sklearn `Pipeline`. Feature engineering, median
imputation, optional polynomial expansion, and scaling are fitted as part of
that pipeline, so learned preprocessing is not fitted globally before the
training split.

### 3. Train, compare, and interpret models

All scores are calculated from fitted models at runtime; metric values are not
hard-coded. The regression comparison reports MSE, RMSE, R², and MAE. The
classification comparison reports accuracy, macro and weighted precision,
recall, and F1, plus multiclass one-vs-rest ROC-AUC when probabilities are
available. Constant mean and majority-class baselines are included.

The project also provides residual and actual-vs-predicted plots, numeric and
visual confusion matrices, ROC and precision-recall curves, feature
importance/coefficient views, and a worst-error sample table. Feature
coefficients and importances describe model associations, not causal effects.

### 4. Explore training choices

The app and notebooks include:

- PCA retaining 95% of engineered feature variance, with reduced vs. unreduced
  model scores and 2D/3D projections.
- Five-fold GridSearchCV and RandomizedSearchCV for two selected models per
  task.
- Regression polynomial-degree comparisons (1, 2, 3, 5), Ridge/Lasso
  coefficient paths, and learning curves for the three leading models.
- Classification class weighting and an optional Random Forest + SMOTE
  comparison; SMOTE is fitted only on training data.
- KNN macro-F1 comparisons for K=1 through 25 and an SVM C/gamma comparison.
- A two-feature cement/water decision surface and a binary C20 vs. C30-and-above
  threshold demo.
- From-scratch batch, mini-batch, and stochastic gradient descent experiments
  in the regression notebook, including learning-rate and feature-scaling
  comparisons.

## Streamlit app guide

Start from the repository root and change into the app folder:

```bash
cd ml_capstone
python -m pip install -r requirements.txt
streamlit run app.py
```

The sidebar selects a sample size and one of eight views. The **REGRESSION**
and **CLASSIFICATION** tabs share the selected dataset size:

| View | What it shows |
|---|---|
| Dashboard | Live record/strength summaries, grade counts, and strength distribution |
| EDA | Dataset checks, target distributions, feature correlations, and grade box plots |
| Preprocessing | Raw/engineered feature statistics and PCA impact/visualizations |
| Train & Compare | All ten task models, baselines, metrics, and task-specific diagnostics |
| Tuning | Search controls and model sensitivity comparisons |
| Evaluation | Error analysis, confusion/ROC/PR plots, decision surface, and binary threshold |
| Predict | Eight mix-design inputs and a predicted strength and/or grade |
| Download | Preview the selected model's test metrics and diagnostic plots, then download its fitted pipeline (`.joblib`), metrics (`.csv`), and run configuration (`.json`) |

The first run downloads the dataset if it is not already cached. Streamlit caches
data and fitted model results during the app session.

### Regression models

Linear Regression, Ridge, Lasso, ElasticNet, degree-2 Polynomial Regression,
Decision Tree Regressor, Random Forest Regressor, XGBoost Regressor, RBF
Support Vector Regressor, and KNN Regressor.

### Classification models

Multinomial Logistic Regression, KNN Classifier, Gaussian Naive Bayes, Decision
Tree Classifier, RBF SVM, Random Forest Classifier, AdaBoost, Gradient
Boosting, Bagging Classifier, and MLP Classifier.

The default full-data seed-42 comparison previously identified the RBF Support
Vector Regressor and RBF SVM as leading models on their respective primary
metrics. This is a run-specific observation, not a guarantee; the app trains
models live and recalculates metrics for the chosen data size and settings.

## Project structure

```text
ml_capstone/
├── app.py                       # Streamlit interface and dashboard
├── src/
│   ├── data_loader.py           # UCI loading, validation, grades, data splits
│   ├── preprocessing.py         # Feature engineering and sklearn pipelines
│   ├── models_regression.py     # Ten regression model pipelines
│   ├── models_classification.py # Ten classification model pipelines
│   ├── evaluation.py            # Metrics, diagnostics, and plots
│   ├── tuning.py                # Cross-validation searches and learning curves
│   └── deploy.py                # Model serialization and prediction interface
├── notebooks/                   # EDA, modeling, tuning, deployment examples
├── data/README.md               # Dataset source and column notes
├── tests/test_models.py         # Real-data model smoke tests
├── requirements.txt             # Python dependencies
└── Procfile                      # Process command for compatible hosts
```

### Source modules and notebooks

- `src/data_loader.py` retrieves and normalizes UCI records, reports data
  quality, derives grades, and creates reproducible splits.
- `src/preprocessing.py` contains `ConcreteFeatureEngineer` and the reusable
  imputation/scaling/model pipeline builders.
- `src/models_regression.py` and `src/models_classification.py` provide fresh
  estimator factories with seed 42.
- `src/evaluation.py` calculates task metrics and builds diagnostic figures.
- `src/tuning.py` implements five-fold searches, learning curves, polynomial
  degree comparisons, coefficient shrinkage, KNN-K comparisons, and model
  parameter grids.
- `src/deploy.py` saves/loads joblib bundles and exposes a Python prediction
  interface for one or more records.
- `notebooks/01_eda.ipynb` explores the dataset; `02_regression_models.ipynb`
  compares regressors and demonstrates gradient descent; `03_classification_models.ipynb`
  explores class models and imbalance; `04_tuning_and_comparison.ipynb` covers
  tuning and comparison; `05_deployment.ipynb` demonstrates model persistence
  and prediction.

## Tests

Run all smoke tests from the project folder:

```bash
cd ml_capstone
pytest tests/ -v
```

The tests fit every regression and classification pipeline against a real UCI
sample, check predictions, verify the prediction interface, and exercise
in-pipeline missing-value handling.

## Deploying the live app

The repository stores the app source on GitHub; Streamlit Community Cloud runs
the interactive app. To create or update a deployment, connect the repository
at [share.streamlit.io](https://share.streamlit.io/) and select:

- Repository: `Rhiya-Buranpur/RCA-Project`
- Branch: `main`
- Main file: `ml_capstone/app.py`

The app dependencies are in `ml_capstone/requirements.txt`. Once Streamlit
Community Cloud is connected to `main`, new pushes can trigger an app rebuild.
GitHub Pages hosts static sites and does not run a server-backed Streamlit app.

## Model card and limitations

- **Intended use:** educational exploration and model comparison for concrete
  compressive strength and derived strength grades.
- **Data limitations:** one historical dataset; mix proportions, curing ages,
  measurement practice, and represented strengths may not reflect new projects.
- **Class imbalance:** high-strength grades, especially C60+, are less common.
  Accuracy alone can conceal minority-class errors; inspect macro scores and
  per-grade confusion matrices.
- **Model behavior:** simpler linear models generally have higher bias and lower
  variance; flexible tree/ensemble models may capture nonlinear patterns but
  can overfit. Validation comparisons and learning curves help examine this
  trade-off.
- **Not a safety tool:** never use these predictions alone for structural
  design, construction approval, or safety decisions.