"""
model_training.py
-----------------
Phase 6: Machine Learning.

4 regression models train karke compare karta hai:
    Linear Regression, Decision Tree, Random Forest, Gradient Boosting

DATA LEAKAGE se bachav:
    * final_marks (target) aur usse bane columns (performance_category, result,
      marks_improvement) features mein NAHI hain.
    * Preprocessing (scaling / encoding) Pipeline ke andar hai, isliye wo sirf
      training data se seekhti hai (test data ki information leak nahi hoti).
    * Best model ka selection cross-validation score se hota hai, test set se nahi.

Chalane ka tareeka:
    python -m src.model_training
"""

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    CATEGORICAL_FEATURES, CHART_DIR, CLEAN_DATA_PATH, DEPARTMENTS, FEATURES, MODEL_INFO_PATH,
    MODEL_PATH, NUMERIC_FEATURES, RANDOM_STATE, REPORT_DIR, TARGET, ensure_dirs,
)


def assert_no_leakage():
    """Safety check: target ya usse bane columns features mein na hon."""
    forbidden = {"final_marks", "performance_category", "result", "marks_improvement"}
    leaked = forbidden.intersection(FEATURES)
    if leaked:
        raise ValueError(f"Data leakage! Ye columns features mein nahi hone chahiye: {leaked}")


def build_preprocessor():
    """Numeric -> StandardScaler, Categorical -> OneHotEncoder."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE),
    }


def evaluate(y_true, y_pred):
    """MAE, MSE, RMSE aur R2 return karta hai."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }


def plot_model_comparison(results):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, metric, better in zip(axes, ["R2", "RMSE", "MAE"], ["higher is better", "lower is better", "lower is better"]):
        sns.barplot(data=results, x="Model", y=metric, hue="Model", palette="Set2", legend=False, ax=ax)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", padding=2)
        ax.set_title(f"{metric} ({better})")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle("Model Comparison on Test Data (Synthetic dataset)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "11_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_actual_vs_predicted(y_test, y_pred, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].scatter(y_test, y_pred, alpha=0.6, color="#4c72b0", s=35)
    lims = [min(y_test.min(), y_pred.min()) - 2, max(y_test.max(), y_pred.max()) + 2]
    axes[0].plot(lims, lims, "r--", label="Perfect prediction")
    axes[0].set_xlabel("Actual Final Marks")
    axes[0].set_ylabel("Predicted Final Marks")
    axes[0].set_title(f"Actual vs Predicted - {model_name}")
    axes[0].legend()

    residuals = y_test - y_pred
    sns.histplot(residuals, bins=25, kde=True, color="#55a868", ax=axes[1])
    axes[1].axvline(0, color="red", linestyle="--")
    axes[1].set_xlabel("Residual (Actual - Predicted)")
    axes[1].set_title("Error (Residual) Distribution")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "12_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_and_compare(df):
    """Poora ML workflow. Return: (best_pipeline, results_df, importance_df, info_dict)."""
    assert_no_leakage()

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)

    rows, fitted = [], {}
    for name, model in get_models().items():
        pipe = Pipeline([("preprocess", build_preprocessor()), ("model", model)])
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2").mean()
        pipe.fit(X_train, y_train)
        test_scores = evaluate(y_test, pipe.predict(X_test))
        train_r2 = r2_score(y_train, pipe.predict(X_train))
        rows.append({"Model": name, **test_scores, "Train_R2": train_r2, "CV_R2": cv_r2})
        fitted[name] = pipe
        print(f"  {name:<18} R2={test_scores['R2']:.3f}  RMSE={test_scores['RMSE']:.2f}  "
              f"MAE={test_scores['MAE']:.2f}  CV_R2={cv_r2:.3f}")

    results = pd.DataFrame(rows).sort_values("CV_R2", ascending=False).reset_index(drop=True)
    best_name = results.loc[0, "Model"]       # selection: cross-validation se (test se nahi)
    best = fitted[best_name]
    best_row = results.loc[0]

    y_pred = best.predict(X_test)
    plot_model_comparison(results)
    plot_actual_vs_predicted(y_test, y_pred, best_name)

    # Feature importance (permutation): original columns ke naam par, har model ke saath chalta hai
    perm = permutation_importance(best, X_test, y_test, n_repeats=10,
                                  random_state=RANDOM_STATE, scoring="r2")
    importance = pd.DataFrame({"feature": FEATURES, "importance": perm.importances_mean,
                               "std": perm.importances_std}).sort_values("importance", ascending=False)

    info = {
        "best_model": best_name,
        "features": FEATURES,
        "target": TARGET,
        "metrics": {k: round(float(best_row[k]), 4) for k in ["MAE", "MSE", "RMSE", "R2", "CV_R2"]},
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "sklearn_version": sklearn.__version__,
        "departments": sorted(df["department"].unique().tolist()) or DEPARTMENTS,
        "input_ranges": {c: [float(df[c].min()), float(df[c].max())] for c in NUMERIC_FEATURES},
        "data_note": "Trained on SYNTHETIC data only.",
    }
    return best, results, importance, info


def main():
    ensure_dirs()
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError("Pehle chalao:  python -m src.data_cleaning")
    df = pd.read_csv(CLEAN_DATA_PATH)

    print("Models train ho rahe hain (thoda time lag sakta hai)...")
    best, results, importance, info = train_and_compare(df)

    joblib.dump(best, MODEL_PATH)
    MODEL_INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")
    results.round(4).to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    importance.round(4).to_csv(REPORT_DIR / "feature_importance.csv", index=False)

    print("\nMODEL COMPARISON (test data par; CV_R2 se sort):")
    print(results.round(3).to_string(index=False))
    print(f"\nBEST MODEL: {info['best_model']}")
    print(f"Metrics   : {info['metrics']}")
    print("\nTOP FEATURES:")
    print(importance.head(6).round(4).to_string(index=False))
    print(f"\nSaved model : {MODEL_PATH}")
    print(f"Saved info  : {MODEL_INFO_PATH}")
    print(f"Saved charts: 11_model_comparison.png, 12_actual_vs_predicted.png")


if __name__ == "__main__":
    main()
