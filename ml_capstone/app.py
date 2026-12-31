"""Interactive Streamlit workbench for concrete strength prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import (
    FEATURE_COLUMNS,
    GRADE_COLUMN,
    GRADE_ORDER,
    TARGET_COLUMN,
    load_data,
    split_data,
    validate_data,
)
from src.deploy import model_bytes, predict_endpoint
from src.evaluation import (
    best_feature_importances,
    classification_metrics,
    confusion_matrix_figure,
    correlation_figure,
    feature_importance_figure,
    multiclass_roc_pr_figure,
    regression_diagnostic_figures,
    regression_metrics,
)
from src.models_classification import classification_models, classification_pipeline
from src.models_regression import regression_models, regression_pipeline
from src.preprocessing import ConcreteFeatureEngineer, build_preprocessor, build_model_pipeline
from src.tuning import (
    CLASSIFICATION_SEARCHES,
    REGRESSION_SEARCHES,
    coefficient_shrinkage,
    knn_f1_by_k,
    learning_curve_figure,
    parameterized_models,
    polynomial_degree_comparison,
    search_model,
)

st.set_page_config(page_title="Concrete Strength ML Workbench", page_icon="🏗️", layout="wide")

DATA_SIZES = {"500 samples": 500, "750 samples": 750, "Full dataset (1,030)": 1030}
PAGE_OPTIONS = [
    "Dashboard",
    "EDA",
    "Preprocessing",
    "Train & Compare",
    "Tuning",
    "Evaluation",
    "Predict",
    "Download",
]


@st.cache_data(show_spinner="Loading UCI concrete strength data...")
def cached_data(sample_size: int) -> pd.DataFrame:
    """Load a stable-size sample from the real UCI dataset."""
    return load_data(sample_size=sample_size)


@st.cache_resource(show_spinner="Fitting the ten models on the training partition...")
def cached_training(task: str, sample_size: int, balanced: bool) -> dict[str, Any]:
    """Fit all task models on the 70% training partition and evaluate on test data."""
    frame = cached_data(sample_size)
    target = TARGET_COLUMN if task == "regression" else GRADE_COLUMN
    split = split_data(frame, target)
    if task == "regression":
        models = regression_models()
        baseline = float(split.y_train.mean())
    else:
        models = classification_models(class_weight="balanced" if balanced else None)
        baseline = str(split.y_train.value_counts().idxmax())
    fitted: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}
    probabilities: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    for name, model in models.items():
        model.fit(split.X_train, split.y_train)
        prediction = model.predict(split.X_test)
        fitted[name] = model
        predictions[name] = prediction
        if task == "regression":
            rows.append({"Model": name, **regression_metrics(split.y_test, prediction)})
        else:
            estimator = model.named_steps["model"]
            raw_probabilities = model.predict_proba(split.X_test)
            aligned = np.zeros((len(split.X_test), len(GRADE_ORDER)))
            for class_index, label in enumerate(estimator.classes_):
                aligned[:, GRADE_ORDER.index(str(label))] = raw_probabilities[:, class_index]
            probabilities[name] = aligned
            rows.append(
                {
                    "Model": name,
                    **classification_metrics(
                        split.y_test.astype(str),
                        prediction.astype(str),
                        GRADE_ORDER,
                        aligned,
                    ),
                }
            )
    if task == "regression":
        rows.append(
            {
                "Model": "Mean baseline",
                **regression_metrics(split.y_test, np.full(len(split.y_test), baseline)),
            }
        )
    else:
        rows.append(
            {
                "Model": "Majority-class baseline",
                **classification_metrics(
                    split.y_test.astype(str),
                    np.full(len(split.y_test), baseline),
                    GRADE_ORDER,
                ),
            }
        )
    return {
        "frame": frame,
        "split": split,
        "models": fitted,
        "predictions": predictions,
        "probabilities": probabilities,
        "metrics": pd.DataFrame(rows),
    }


def _show_feature_stats(frame: pd.DataFrame) -> None:
    """Display raw and engineered feature summaries."""
    engineer = ConcreteFeatureEngineer().fit(frame[FEATURE_COLUMNS])
    engineered = engineer.transform(frame[FEATURE_COLUMNS])
    left, right = st.columns(2)
    left.subheader("Before feature engineering")
    left.dataframe(frame[FEATURE_COLUMNS].describe().T, width="stretch")
    right.subheader("After feature engineering")
    right.dataframe(engineered.describe().T, width="stretch")
    st.code("ConcreteFeatureEngineer → StandardScaler → estimator", language="text")
    st.caption(
        "All learned transformations are fitted inside each sklearn Pipeline on training data only. "
        "Engineered inputs: water/cement ratio, supplementary cementitious total, and log(age + 1)."
    )


def _show_dashboard(frame: pd.DataFrame, task: str) -> None:
    """Show a colorful, data-driven overview for the selected prediction task."""
    task_label = "Compressive strength" if task == "regression" else "Strength grade"
    st.markdown(
        f"""
        <div class="dashboard-hero">
            <div class="hero-eyebrow">UCI CONCRETE STRENGTH WORKBENCH</div>
            <h1>{task_label}, made understandable.</h1>
            <p>Explore real mix-design data, compare machine-learning models,
            and turn material measurements into useful predictions.</p>
            <span class="hero-pill">LIVE DATA · RANDOM SEED 42 · {len(frame):,} SAMPLES</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    grade_counts = frame[GRADE_COLUMN].value_counts().reindex(GRADE_ORDER, fill_value=0)
    average_strength = float(frame[TARGET_COLUMN].mean())
    median_strength = float(frame[TARGET_COLUMN].median())
    rare_grade = str(grade_counts.idxmin())

    first, second, third, fourth = st.columns(4)
    first.metric("Concrete records", f"{len(frame):,}", help="Real measurements from the UCI dataset.")
    second.metric("Average strength", f"{average_strength:.1f} MPa")
    third.metric("Median strength", f"{median_strength:.1f} MPa")
    fourth.metric(
        "Strength grades",
        f"{len(GRADE_ORDER)}",
        help=f"Least represented in this sample: {rare_grade}.",
    )

    st.markdown(
        '<div class="section-heading">Your data at a glance</div>',
        unsafe_allow_html=True,
    )
    grade_chart, strength_chart = st.columns([1, 1.25])
    with grade_chart:
        st.markdown(
            '<div class="chart-heading">Mixes by strength grade</div>',
            unsafe_allow_html=True,
        )
        figure, axis = plt.subplots(figsize=(7, 4))
        palette = ["#8b5cf6", "#ec4899", "#f59e0b", "#06b6d4", "#84cc16"]
        bars = axis.bar(grade_counts.index, grade_counts.values, color=palette, width=0.68)
        axis.set_ylabel("Number of records")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)
        axis.set_axisbelow(True)
        axis.bar_label(bars, padding=3, fontsize=9)
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)
    with strength_chart:
        st.markdown(
            '<div class="chart-heading">Compressive-strength distribution</div>',
            unsafe_allow_html=True,
        )
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.hist(
            frame[TARGET_COLUMN],
            bins=28,
            color="#8b5cf6",
            edgecolor="white",
            linewidth=0.8,
        )
        axis.axvline(
            median_strength,
            color="#fb7185",
            linestyle="--",
            linewidth=2,
            label=f"Median {median_strength:.1f} MPa",
        )
        axis.set_xlabel("Compressive strength (MPa)")
        axis.set_ylabel("Number of records")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)
        axis.set_axisbelow(True)
        axis.legend(frameon=False)
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)

    quality = validate_data(frame)
    missing_count = sum(quality["missing_values"].values())
    st.markdown(
        '<div class="section-heading">Pick your next step</div>',
        unsafe_allow_html=True,
    )
    left, right, bottom = st.columns(3)
    left.markdown(
        "**01 · Explore**  \nReview distributions, correlations, data quality, and the grade mix."
    )
    right.markdown(
        "**02 · Compare**  \nTrain ten models, inspect validation tools, and examine prediction errors."
    )
    bottom.markdown(
        "**03 · Predict**  \nEnter a concrete mix design, then download a fitted model and run metrics."
    )
    st.caption(
        f"Data check: {missing_count} missing feature/target values · "
        f"{quality['duplicate_rows']} duplicate rows · Source: UCI Concrete Compressive Strength."
    )


def _show_eda(frame: pd.DataFrame, task: str) -> None:
    """Render dataset quality checks and exploratory plots."""
    st.header("Exploratory data analysis")
    report = validate_data(frame)
    a, b, c = st.columns(3)
    a.metric("Observations", f"{report['rows']:,}")
    b.metric("Duplicate rows", report["duplicate_rows"])
    c.metric("Missing values", sum(report["missing_values"].values()))
    with st.expander("Validation report", expanded=False):
        st.json(report)
    target = st.selectbox(
        "Distribution target", [TARGET_COLUMN, GRADE_COLUMN], key=f"eda_target_{task}"
    )
    if target == GRADE_COLUMN:
        st.bar_chart(frame[target].value_counts().reindex(GRADE_ORDER))
    else:
        fig, axis = plt.subplots(figsize=(8, 4))
        axis.hist(frame[target], bins=30, color="steelblue", edgecolor="white")
        axis.set(xlabel="Strength (MPa)", ylabel="Count", title="Compressive-strength distribution")
        st.pyplot(fig)
        plt.close(fig)
    st.pyplot(correlation_figure(frame[FEATURE_COLUMNS]))
    box_figure, box_axis = plt.subplots(figsize=(9, 4))
    frame.boxplot(column=TARGET_COLUMN, by=GRADE_COLUMN, ax=box_axis, grid=False)
    box_axis.set(title="Strength distribution per grade", xlabel="Strength grade")
    box_figure.suptitle("")
    st.pyplot(box_figure)
    plt.close(box_figure)


def _show_preprocessing(frame: pd.DataFrame, task: str) -> None:
    """Explain preprocessing and measure a PCA-reduced model against its baseline."""
    st.header("Preprocessing and dimensionality reduction")
    _show_feature_stats(frame)
    target = TARGET_COLUMN if task == "regression" else GRADE_COLUMN
    split = split_data(frame, target)
    estimator = (
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
        if task == "classification"
        else regression_pipeline("Ridge").named_steps["model"]
    )
    reduced_model = Pipeline(
        [
            ("preprocessing", build_preprocessor()),
            ("pca", PCA(n_components=0.95, random_state=42)),
            ("model", estimator),
        ]
    )
    reduced_model.fit(split.X_train, split.y_train)
    score = reduced_model.score(split.X_test, split.y_test)
    baseline_model = (
        classification_pipeline("Logistic Regression", class_weight="balanced")
        if task == "classification"
        else regression_pipeline("Ridge")
    )
    baseline_model.fit(split.X_train, split.y_train)
    baseline_score = baseline_model.score(split.X_test, split.y_test)
    components = int(reduced_model.named_steps["pca"].n_components_)
    first, second, third = st.columns(3)
    first.metric("PCA components retained (95% variance)", components)
    second.metric(
        "PCA test score",
        f"{score:.3f}",
        help="R² for regression; accuracy for classification.",
    )
    third.metric(
        "Unreduced test score",
        f"{baseline_score:.3f}",
        delta=f"{score - baseline_score:+.3f} after PCA",
        help="Same estimator, trained with all engineered features.",
    )
    transformed = reduced_model.named_steps["preprocessing"].transform(split.X_test)
    projected = reduced_model.named_steps["pca"].transform(transformed)
    colors = (
        split.y_test.astype("category").cat.codes.to_numpy()
        if task == "classification"
        else split.y_test.to_numpy()
    )
    raw_figure, raw_axis = plt.subplots(figsize=(6, 5))
    raw_scatter = raw_axis.scatter(
        split.X_test["cement"],
        split.X_test["water"],
        c=colors,
        cmap="viridis",
        alpha=0.7,
    )
    raw_figure.colorbar(raw_scatter, ax=raw_axis, label=target)
    raw_axis.set(xlabel="Cement (kg/m³)", ylabel="Water (kg/m³)", title="Before PCA: raw feature slice")
    st.pyplot(raw_figure)
    plt.close(raw_figure)
    if projected.shape[1] >= 2:
        scatter, axis = plt.subplots(figsize=(7, 5))
        points = axis.scatter(projected[:, 0], projected[:, 1], c=colors, cmap="viridis", alpha=0.7)
        scatter.colorbar(points, ax=axis, label=target)
        axis.set(xlabel="Principal component 1", ylabel="Principal component 2",
                 title="Test partition projected into PCA space")
        st.pyplot(scatter)
        plt.close(scatter)
    if projected.shape[1] >= 3:
        import mpl_toolkits.mplot3d

        figure = plt.figure(figsize=(13, 5))
        raw_axis_3d = figure.add_subplot(1, 2, 1, projection="3d")
        raw_axis_3d.scatter(
            split.X_test["cement"],
            split.X_test["water"],
            split.X_test["age"],
            c=colors,
            cmap="viridis",
            alpha=0.7,
        )
        raw_axis_3d.set(title="Before PCA: raw 3D slice", xlabel="Cement", ylabel="Water", zlabel="Age")
        pca_axis_3d = figure.add_subplot(1, 2, 2, projection="3d")
        pca_axis_3d.scatter(
            projected[:, 0], projected[:, 1], projected[:, 2], c=colors, cmap="viridis", alpha=0.7
        )
        pca_axis_3d.set(title="After PCA: first three components", xlabel="PC1", ylabel="PC2", zlabel="PC3")
        st.pyplot(figure)
        plt.close(figure)


def _show_training(task: str, sample_size: int) -> None:
    """Train and compare all ten models, baselines, and imbalance variants."""
    st.header("Train and compare")
    balanced = task == "classification" and st.checkbox(
        "Use class_weight='balanced' where supported", value=True
    )
    result = cached_training(task, sample_size, balanced)
    metrics = result["metrics"]
    st.dataframe(metrics.style.format(precision=3), width="stretch")
    metric_name = "RMSE" if task == "regression" else "F1 (macro)"
    ranked = metrics[metrics["Model"].str.contains("baseline", case=False) == False]
    best_name = (
        ranked.sort_values(metric_name, ascending=(task == "regression")).iloc[0]["Model"]
    )
    st.success(f"Best test {metric_name}: {best_name}")
    st.caption("Model ranking is descriptive; use the validation partition for model selection.")
    if task == "regression":
        _show_regression_train(result, sample_size)
    else:
        _show_classification_train(result)


def _show_regression_train(result: dict[str, Any], sample_size: int) -> None:
    """Show regression diagnostics, coefficient interpretation, and importance."""
    models, split = result["models"], result["split"]
    selected = st.selectbox("Diagnostic model", list(models), key="reg_diagnostic")
    prediction = result["predictions"][selected]
    residual_fig, actual_fig = regression_diagnostic_figures(split.y_test, prediction)
    one, two = st.columns(2)
    one.pyplot(residual_fig)
    two.pyplot(actual_fig)
    plt.close(residual_fig)
    plt.close(actual_fig)
    model = models["Linear Regression"]
    names, values = best_feature_importances(model) or (np.array([]), np.array([]))
    if len(values):
        coefficient_frame = pd.DataFrame({"Feature": names, "Standardized coefficient": values})
        scale = model.named_steps["preprocessing"].named_steps["scaler"].scale_
        coefficient_frame["Coefficient per feature unit (MPa)"] = values / scale
        st.subheader("Linear regression coefficients")
        st.dataframe(coefficient_frame, width="stretch")
        cement_index = list(names).index("cement")
        st.info(
            f"Holding the other engineered inputs fixed, one additional kg/m³ of cement "
            f"has a fitted linear coefficient of {coefficient_frame.iloc[cement_index, 2]:.4f} MPa. "
            "This is an association, not a causal effect."
        )
    for model_name in ("Decision Tree Regressor", "Random Forest Regressor", "Lasso"):
        extracted = best_feature_importances(models[model_name])
        if extracted:
            fig = feature_importance_figure(*extracted, title=f"{model_name} feature effects")
            st.pyplot(fig)
            plt.close(fig)
    errors = pd.DataFrame(
        {
            "Actual (MPa)": split.y_test.to_numpy(),
            "Predicted (MPa)": prediction,
            "Absolute error": np.abs(split.y_test.to_numpy() - prediction),
        },
        index=split.y_test.index,
    ).nlargest(10, "Absolute error")
    st.subheader("Ten worst predictions")
    st.dataframe(errors, width="stretch")
    st.scatter_chart(errors, x="Actual (MPa)", y="Predicted (MPa)")
    forest = result["metrics"].set_index("Model").loc[
        ["Random Forest Regressor", "XGBoost Regressor"], ["RMSE", "MAE", "R2"]
    ]
    st.subheader("Random Forest vs XGBoost")
    st.dataframe(forest, width="stretch")
    if st.checkbox("Plot top-three learning curves", key="reg_learning"):
        top_names = (
            result["metrics"].query("Model != 'Mean baseline'").nsmallest(3, "RMSE")["Model"].tolist()
        )
        for name in top_names:
            fig, curve = learning_curve_figure(
                models[name], split.X_train, split.y_train, task="regression"
            )
            st.write(name)
            st.pyplot(fig)
            st.dataframe(curve, width="stretch")
            plt.close(fig)


def _show_classification_train(result: dict[str, Any]) -> None:
    """Show class-wise confusion matrices, curves, and SMOTE comparison."""
    models, split = result["models"], result["split"]
    selected = st.selectbox("Diagnostic model", list(models), key="class_diagnostic")
    y_true = split.y_test.astype(str)
    y_pred = result["predictions"][selected].astype(str)
    fig, matrix = confusion_matrix_figure(y_true, y_pred, GRADE_ORDER)
    st.pyplot(fig)
    plt.close(fig)
    st.write("Numeric confusion matrix (rows=true, columns=predicted)")
    st.dataframe(pd.DataFrame(matrix, index=GRADE_ORDER, columns=GRADE_ORDER))
    for name in models:
        with st.expander(f"{name} confusion matrix"):
            matrix_fig, values = confusion_matrix_figure(
                y_true, result["predictions"][name].astype(str), GRADE_ORDER
            )
            st.pyplot(matrix_fig)
            st.dataframe(pd.DataFrame(values, index=GRADE_ORDER, columns=GRADE_ORDER))
            plt.close(matrix_fig)
    roc_figure, aucs = multiclass_roc_pr_figure(
        y_true, result["probabilities"][selected], GRADE_ORDER
    )
    st.pyplot(roc_figure)
    st.write("One-vs-rest AUC by grade:", aucs)
    plt.close(roc_figure)
    if st.checkbox("Compare Random Forest with SMOTE", value=False):
        comparison: dict[str, dict[str, float]] = {}
        for weight in (None, "balanced"):
            weighted_model = classification_pipeline(
                "Random Forest Classifier", class_weight=weight
            )
            weighted_model.fit(split.X_train, split.y_train)
            label = "Unweighted" if weight is None else "class_weight='balanced'"
            comparison[label] = classification_metrics(
                y_true, weighted_model.predict(split.X_test).astype(str), GRADE_ORDER
            )
        smote_model = ImbalancedPipeline(
            [
                ("features", ConcreteFeatureEngineer()),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=42)),
                ("model", RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=-1)),
            ]
        )
        smote_model.fit(split.X_train, split.y_train)
        smote_pred = smote_model.predict(split.X_test)
        comparison["Random Forest + SMOTE"] = classification_metrics(
            y_true, smote_pred.astype(str), GRADE_ORDER
        )
        st.dataframe(
            pd.DataFrame(comparison).T,
            width="stretch",
        )
        st.caption("SMOTE is applied only within the training pipeline, never to validation/test data.")


def _show_tuning(task: str, sample_size: int) -> None:
    """Run selected grid/random searches and display task-specific sensitivity curves."""
    st.header("Model tuning")
    frame = cached_data(sample_size)
    split = split_data(frame, TARGET_COLUMN if task == "regression" else GRADE_COLUMN)
    models = parameterized_models(task)
    grids = REGRESSION_SEARCHES if task == "regression" else CLASSIFICATION_SEARCHES
    selected = st.selectbox("Model to tune", list(models), key=f"tuning_model_{task}")
    method = st.radio(
        "Search strategy", ["grid", "random"], horizontal=True, key=f"search_strategy_{task}"
    )
    if st.button("Run five-fold search", key=f"run_search_{task}"):
        with st.spinner("Searching parameters..."):
            search = search_model(
                models[selected],
                grids[selected],
                split.X_train,
                split.y_train,
                task=task,
                method=method,
            )
        st.json({"best_params": search.best_params_, "best_cv_score": search.best_score_})
    if task == "regression":
        if st.button("Compare polynomial degrees", key="compare_polynomial_degrees"):
            degree_table = polynomial_degree_comparison(
                split.X_train, split.y_train, split.X_val, split.y_val
            )
            st.subheader("Polynomial degree: fit vs validation")
            st.dataframe(degree_table, width="stretch")
            st.line_chart(degree_table.set_index("Degree"))
        if st.checkbox("Show Ridge/Lasso coefficient paths", key="show_shrinkage_paths"):
            with st.spinner("Calculating coefficient paths..."):
                shrinkage = coefficient_shrinkage(split.X_train, split.y_train)
            chosen = st.selectbox("Shrinkage model", ["Ridge", "Lasso"], key="shrinkage_kind")
            st.line_chart(
                shrinkage[shrinkage["Model"] == chosen].pivot(
                    index="Alpha", columns="Feature", values="Coefficient"
                ),
                x=None,
            )
    else:
        if st.button("Evaluate KNN for K=1..25", key="evaluate_knn_k"):
            with st.spinner("Evaluating K=1..25..."):
                knn = knn_f1_by_k(split.X_train, split.y_train, split.X_val, split.y_val)
            st.subheader("KNN macro F1 by K")
            st.line_chart(knn.set_index("K"))
        svm_gamma = st.selectbox(
            "SVM gamma", ["scale", "auto", 0.01, 0.1, 1.0], key="svm_gamma"
        )
        if st.button("Compare SVM C values", key="compare_svm_c"):
            svm_scores = []
            for svm_c in [0.1, 1, 10, 100]:
                svm = classification_pipeline("SVM (RBF)")
                svm.set_params(
                    model__estimator__C=svm_c,
                    model__estimator__gamma=svm_gamma,
                )
                svm.fit(split.X_train, split.y_train)
                svm_scores.append(
                    {
                        "C": svm_c,
                        "Gamma": svm_gamma,
                        "Validation macro F1": f1_score(
                            split.y_val, svm.predict(split.X_val), average="macro"
                        ),
                    }
                )
            st.dataframe(pd.DataFrame(svm_scores), width="stretch")
            st.line_chart(pd.DataFrame(svm_scores).set_index("C")["Validation macro F1"])


def _show_evaluation(task: str, sample_size: int) -> None:
    """Render validation scores, errors, diagnostics, and reduced-feature decision views."""
    st.header("Evaluation and error analysis")
    result = cached_training(task, sample_size, task == "classification")
    split = result["split"]
    if task == "regression":
        selected = st.selectbox("Model", list(result["models"]), key="eval_reg_model")
        pred = result["predictions"][selected]
        worst = pd.DataFrame(
            {
                "Actual": split.y_test.to_numpy(),
                "Predicted": pred,
                "Absolute error": np.abs(split.y_test.to_numpy() - pred),
            }
        ).nlargest(10, "Absolute error")
        st.dataframe(worst, width="stretch")
        residual, actual = regression_diagnostic_figures(split.y_test, pred)
        left, right = st.columns(2)
        left.pyplot(residual)
        right.pyplot(actual)
        plt.close(residual)
        plt.close(actual)
        for model_name in (
            "Decision Tree Regressor",
            "Random Forest Regressor",
            "Lasso",
        ):
            importance = best_feature_importances(result["models"][model_name])
            if importance:
                importance_fig = feature_importance_figure(
                    *importance, title=f"{model_name} feature effects"
                )
                st.pyplot(importance_fig)
                plt.close(importance_fig)
    else:
        selected = st.selectbox(
            "Classification evaluation model",
            list(result["models"]),
            key="eval_class_model",
        )
        class_prediction = result["predictions"][selected].astype(str)
        class_figure, class_matrix = confusion_matrix_figure(
            split.y_test.astype(str), class_prediction, GRADE_ORDER
        )
        st.pyplot(class_figure)
        st.dataframe(
            pd.DataFrame(class_matrix, index=GRADE_ORDER, columns=GRADE_ORDER)
        )
        plt.close(class_figure)
        roc_figure, aucs = multiclass_roc_pr_figure(
            split.y_test.astype(str), result["probabilities"][selected], GRADE_ORDER
        )
        st.pyplot(roc_figure)
        st.write("One-vs-rest AUC by grade:", aucs)
        plt.close(roc_figure)
        for model_name in ("Decision Tree Classifier", "Random Forest Classifier"):
            importance = best_feature_importances(result["models"][model_name])
            if importance:
                importance_fig = feature_importance_figure(
                    *importance, title=f"{model_name} feature importance"
                )
                st.pyplot(importance_fig)
                plt.close(importance_fig)
        st.subheader("Two-feature decision surface (cement vs water)")
        max_rows = min(1500, len(split.X_train))
        train = split.X_train.iloc[:max_rows]
        estimator = Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", RandomForestClassifier(n_estimators=80, max_depth=10, random_state=42)),
            ]
        )
        estimator.fit(train[["cement", "water"]], split.y_train.loc[train.index])
        cement_grid = np.linspace(float(train["cement"].min()), float(train["cement"].max()), 120)
        water_grid = np.linspace(float(train["water"].min()), float(train["water"].max()), 120)
        xx, yy = np.meshgrid(cement_grid, water_grid)
        zz = estimator.predict(pd.DataFrame({"cement": xx.ravel(), "water": yy.ravel()}))
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.contourf(xx, yy, pd.Categorical(zz, categories=GRADE_ORDER).codes.reshape(xx.shape),
                      alpha=0.25, cmap="viridis")
        sample = split.X_test.iloc[:200]
        axis.scatter(sample["cement"], sample["water"],
                     c=pd.Categorical(split.y_test.loc[sample.index], categories=GRADE_ORDER).codes,
                     s=15, cmap="viridis")
        axis.set(xlabel="Cement (kg/m³)", ylabel="Water (kg/m³)", title="Decision regions; test points overlay")
        st.pyplot(fig)
        plt.close(fig)
        threshold = st.slider("C30-or-above probability threshold", 0.1, 0.9, 0.5, 0.05)
        binary_train = (split.y_train != "C20").astype(int)
        binary_test = (split.y_test != "C20").astype(int)
        binary_model = Pipeline(
            [("preprocessing", build_preprocessor()), ("model", LogisticRegression(max_iter=2000))]
        )
        binary_model.fit(split.X_train, binary_train)
        positive = binary_model.predict_proba(split.X_test)[:, 1]
        binary_prediction = (positive >= threshold).astype(int)
        st.metric("Below-C30 vs C30-and-above accuracy", f"{(binary_prediction == binary_test).mean():.3f}")


def _show_predict(task: str, sample_size: int) -> None:
    """Collect a concrete mix design and predict its strength or grade."""
    st.header("Predict from a concrete mix design")
    result = cached_training(task, sample_size, task == "classification")
    selected = st.selectbox("Fitted model", list(result["models"]), key=f"predict_{task}")
    defaults = result["frame"][FEATURE_COLUMNS].median()
    with st.form(f"prediction_form_{task}"):
        columns = st.columns(2)
        payload: dict[str, float] = {}
        for index, name in enumerate(FEATURE_COLUMNS):
            payload[name] = columns[index % 2].number_input(
                name.replace("_", " ").title(),
                min_value=0.0,
                value=float(defaults[name]),
                step=1.0,
            )
        submitted = st.form_submit_button("Predict")
    if submitted:
        output = predict_endpoint(
            {"model": result["models"][selected], "task": task}, payload
        )
        if task == "regression":
            st.markdown(
                f"""
                <div class="prediction-result">
                    <div class="prediction-label">Predicted compressive strength</div>
                    <div class="prediction-value">
                        {output['predicted_strength_mpa']:.2f}
                        <span class="prediction-unit">MPa</span>
                    </div>
                    <div class="prediction-grade">
                        Derived strength grade:
                        <span class="grade-chip">{output['strength_grade']}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="prediction-result">
                    <div class="prediction-label">Predicted concrete grade</div>
                    <div class="prediction-value">{output['strength_grade']}</div>
                    <div class="prediction-grade">
                        Grade inferred from the selected model's classification.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _show_download(task: str, sample_size: int) -> None:
    """Offer fitted model, metrics, and reproducibility configuration downloads."""
    st.header("Download artifacts")
    result = cached_training(task, sample_size, task == "classification")
    selected = st.selectbox("Model artifact", list(result["models"]), key=f"download_{task}")
    selected_metrics = result["metrics"].loc[
        result["metrics"]["Model"] == selected
    ].drop(columns="Model")
    st.subheader(f"Preview: {selected}")
    st.caption("These metrics and plots preview the selected fitted model on the held-out test split.")
    st.dataframe(selected_metrics.style.format(precision=3), width="stretch")

    split = result["split"]
    if task == "regression":
        prediction = result["predictions"][selected]
        residual_figure, actual_figure = regression_diagnostic_figures(
            split.y_test, prediction
        )
        residual_column, actual_column = st.columns(2)
        residual_column.pyplot(residual_figure)
        actual_column.pyplot(actual_figure)
        plt.close(residual_figure)
        plt.close(actual_figure)
    else:
        y_true = split.y_test.astype(str)
        prediction = result["predictions"][selected].astype(str)
        matrix_figure, matrix = confusion_matrix_figure(y_true, prediction, GRADE_ORDER)
        st.pyplot(matrix_figure)
        st.dataframe(pd.DataFrame(matrix, index=GRADE_ORDER, columns=GRADE_ORDER))
        plt.close(matrix_figure)
        curve_figure, aucs = multiclass_roc_pr_figure(
            y_true, result["probabilities"][selected], GRADE_ORDER
        )
        st.pyplot(curve_figure)
        st.write("One-vs-rest AUC by grade:", aucs)
        plt.close(curve_figure)

    importance = best_feature_importances(result["models"][selected])
    if importance:
        importance_figure = feature_importance_figure(
            *importance, title=f"{selected} feature importance"
        )
        st.pyplot(importance_figure)
        plt.close(importance_figure)

    st.caption(
        "The model bundle contains the fitted pipeline and run metadata. "
        "Metrics and configuration are available as separate downloads below."
    )
    st.subheader("Download")
    st.download_button(
        "Download fitted pipeline (.joblib)",
        data=model_bytes(result["models"][selected], task, {"model_name": selected, "seed": 42}),
        file_name=f"{task}_{selected.lower().replace(' ', '_')}.joblib",
        mime="application/octet-stream",
    )
    st.download_button(
        "Download model metrics (.csv)",
        data=result["metrics"].to_csv(index=False).encode(),
        file_name=f"{task}_metrics.csv",
        mime="text/csv",
    )
    config = {
        "task": task,
        "selected_model": selected,
        "dataset": "UCI Concrete Compressive Strength",
        "sample_size": sample_size,
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "random_state": 42,
        "target": TARGET_COLUMN if task == "regression" else GRADE_COLUMN,
    }
    st.download_button(
        "Download run configuration (.json)",
        data=json.dumps(config, indent=2),
        file_name=f"{task}_run_config.json",
        mime="application/json",
    )


def render_task(task: str, sample_size: int, page: str) -> None:
    """Render the selected workbench page for one prediction task."""
    frame = cached_data(sample_size)
    st.caption(f"Using {len(frame):,} real UCI dataset rows; random seed 42.")
    if page == "Dashboard":
        _show_dashboard(frame, task)
    elif page == "EDA":
        _show_eda(frame, task)
    elif page == "Preprocessing":
        _show_preprocessing(frame, task)
    elif page == "Train & Compare":
        _show_training(task, sample_size)
    elif page == "Tuning":
        _show_tuning(task, sample_size)
    elif page == "Evaluation":
        _show_evaluation(task, sample_size)
    elif page == "Predict":
        _show_predict(task, sample_size)
    else:
        _show_download(task, sample_size)


def main() -> None:
    """Build and run the two-tab Streamlit application."""
    st.markdown(
        """
        <style>
        html {
            color-scheme: light;
            --primary-color: #7e22ce;
            --background-color: #ffffff;
            --secondary-background-color: #f1eafa;
            --text-color: #241b35;
        }
        .stApp { color: #241b35 !important; }
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(145deg, #ffffff 0%, #fbf8ff 56%, #fffaf4 100%);
            color: #241b35 !important;
        }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stSidebar"] {
            background: #f1eafa;
            border-right: 1px solid #dfccef;
        }
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #2e1065 !important;
        }
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] h1,
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] h2,
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] h3,
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] li,
        [data-testid="stAppViewContainer"] label,
        [data-testid="stAppViewContainer"] summary,
        [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] p,
        [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p {
            color: #302445 !important;
        }
        .block-container { max-width: 1440px; padding-top: 1.8rem; }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #dfccef;
            border-radius: 16px;
            padding: 15px 18px;
            box-shadow: 0 8px 22px rgba(76, 29, 149, 0.08);
        }
        [data-testid="stMetricLabel"] p { color: #514663 !important; }
        [data-testid="stMetricValue"] { color: #241b35 !important; }
        [data-testid="stTabs"] button { color: #4c1d95 !important; }
        [data-testid="stTabs"] button[aria-selected="true"] {
            color: #6d28d9 !important;
            border-bottom-color: #7e22ce !important;
        }
        .prediction-result {
            background: linear-gradient(115deg, #312e81 0%, #7e22ce 58%, #c026d3 100%);
            border: 1px solid #6b21a8;
            border-radius: 20px;
            box-shadow: 0 14px 32px rgba(91, 33, 182, 0.2);
            margin: 20px 0;
            padding: 24px 30px;
        }
        .prediction-label {
            color: #fde68a !important;
            font-size: 0.78rem;
            font-weight: 750;
            letter-spacing: 0.1em;
            text-transform: uppercase;
        }
        .prediction-value {
            color: #ffffff !important;
            font-size: 2.5rem;
            font-weight: 800;
            line-height: 1.25;
            margin: 8px 0;
        }
        .prediction-unit {
            color: #f3e8ff !important;
            font-size: 1.15rem;
            font-weight: 600;
        }
        .prediction-grade {
            color: #ffffff !important;
            font-size: 1rem;
            margin-top: 10px;
        }
        .grade-chip {
            background: #fde68a;
            border-radius: 999px;
            color: #3b0764 !important;
            display: inline-block;
            font-weight: 800;
            margin-left: 8px;
            padding: 5px 12px;
        }
        .dashboard-hero {
            background: linear-gradient(115deg, #312e81 0%, #7e22ce 55%, #c026d3 100%);
            color: #ffffff;
            border-radius: 24px;
            padding: 34px 38px;
            margin: 8px 0 24px 0;
            box-shadow: 0 18px 40px rgba(91, 33, 182, 0.2);
        }
        [data-testid="stAppViewContainer"] .dashboard-hero h1 {
            color: #ffffff !important;
            margin: 8px 0 10px 0;
            font-size: 2.25rem;
        }
        [data-testid="stAppViewContainer"] .dashboard-hero p {
            color: #ffffff !important;
            font-size: 1.05rem;
            max-width: 780px;
        }
        .hero-eyebrow { color: #fde68a; font-size: 0.76rem; font-weight: 700; letter-spacing: 0.14em; }
        .hero-pill {
            display: inline-block; margin-top: 10px; padding: 7px 12px;
            border: 1px solid rgba(255,255,255,0.3); border-radius: 999px;
            color: #fff1f2; font-size: 0.72rem; letter-spacing: 0.06em;
        }
        .section-heading { color: #3b0764; font-size: 1.35rem; font-weight: 750; margin: 26px 0 12px 0; }
        .chart-heading { color: #6b21a8; font-size: 1.02rem; font-weight: 700; margin: 0 0 5px 4px; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Concrete Strength ML Workbench")
    st.markdown(
        "Explore, compare, tune, evaluate, and deploy models trained on the "
        "UCI Concrete Compressive Strength dataset."
    )
    st.sidebar.header("Workbench")
    page = st.sidebar.radio("View", PAGE_OPTIONS)
    size_label = st.sidebar.selectbox("Data size", list(DATA_SIZES))
    sample_size = DATA_SIZES[size_label]
    regression_tab, classification_tab = st.tabs(["REGRESSION", "CLASSIFICATION"])
    with regression_tab:
        render_task("regression", sample_size, page)
    with classification_tab:
        render_task("classification", sample_size, page)


if __name__ == "__main__":
    main()
