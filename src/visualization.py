"""
visualization.py
----------------
Phase 5: Data Visualization (Matplotlib + Seaborn).

10 professional charts banata hai aur outputs/charts/ mein save karta hai.

Chalane ka tareeka:
    python -m src.visualization
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from src.config import (
    CATEGORY_COLORS, CATEGORY_ORDER, CHART_DIR, CLEAN_DATA_PATH, FEATURES, NUMERIC_COLS,
    RANDOM_STATE, REPORT_DIR, TARGET, ensure_dirs,
)

SUBTITLE = "Synthetic dataset - not real student data"


def _setup_style():
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update({"axes.titlesize": 14, "axes.titleweight": "bold", "axes.labelsize": 11})


def _save(fig, filename):
    path = CHART_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _title(ax, text):
    ax.set_title(f"{text}\n", loc="left")
    ax.text(0, 1.01, SUBTITLE, transform=ax.transAxes, fontsize=8, color="gray")


# ---------------------------------------------------------------------------
# 10 charts
# ---------------------------------------------------------------------------
def chart_marks_distribution(df):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.histplot(df["final_marks"], bins=25, kde=True, color="#4c72b0", ax=ax)
    ax.axvline(df["final_marks"].mean(), color="red", linestyle="--", label=f"Mean = {df['final_marks'].mean():.1f}")
    ax.axvline(df["final_marks"].median(), color="green", linestyle=":", label=f"Median = {df['final_marks'].median():.1f}")
    ax.axvline(40, color="black", linestyle="-", alpha=0.6, label="Pass mark = 40")
    ax.set_xlabel("Final Marks")
    ax.set_ylabel("Number of Students")
    ax.legend()
    _title(ax, "Distribution of Final Marks")
    return _save(fig, "01_marks_distribution.png")


def chart_study_vs_marks(df):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.scatterplot(data=df, x="study_hours", y="final_marks", hue="performance_category",
                    hue_order=CATEGORY_ORDER, palette=CATEGORY_COLORS, alpha=0.75, s=45, ax=ax)
    r = df["study_hours"].corr(df["final_marks"])
    ax.text(0.02, 0.95, f"Correlation r = {r:.2f}", transform=ax.transAxes,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    ax.set_xlabel("Study Hours (per day)")
    ax.set_ylabel("Final Marks")
    ax.legend(title="Category", loc="lower right")
    _title(ax, "Study Hours vs Final Marks")
    return _save(fig, "02_study_hours_vs_marks.png")


def chart_attendance_regression(df):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.regplot(data=df, x="attendance", y="final_marks",
                scatter_kws={"alpha": 0.45, "s": 30, "color": "#4c72b0"},
                line_kws={"color": "red", "linewidth": 2}, ax=ax)
    r = df["attendance"].corr(df["final_marks"])
    ax.text(0.02, 0.95, f"Correlation r = {r:.2f}", transform=ax.transAxes,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    ax.set_xlabel("Attendance (%)")
    ax.set_ylabel("Final Marks")
    _title(ax, "Attendance vs Final Marks (Regression)")
    return _save(fig, "03_attendance_vs_marks_regression.png")


def chart_correlation_heatmap(df):
    corr = df[NUMERIC_COLS].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
    _title(ax, "Correlation Heatmap")
    return _save(fig, "04_correlation_heatmap.png")


def chart_department_performance(df):
    order = df.groupby("department")["final_marks"].mean().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.barplot(data=df, x="department", y="final_marks", order=order, hue="department",
                hue_order=order, palette="viridis", errorbar=None, legend=False, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=3)
    ax.axhline(df["final_marks"].mean(), color="red", linestyle="--", label="Overall average")
    ax.set_xlabel("Department")
    ax.set_ylabel("Average Final Marks")
    ax.legend()
    _title(ax, "Department-wise Average Performance")
    return _save(fig, "05_department_performance.png")


def chart_gender_performance(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    sns.boxplot(data=df, x="gender", y="final_marks", hue="gender", palette="Set2", legend=False, ax=axes[0])
    axes[0].set_title("Marks spread by gender")
    avg = df.groupby("gender")["final_marks"].mean().reset_index()
    sns.barplot(data=avg, x="gender", y="final_marks", hue="gender", palette="Set2", legend=False, ax=axes[1])
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.2f", padding=3)
    axes[1].set_title("Average marks by gender")
    for ax in axes:
        ax.set_xlabel("Gender")
        ax.set_ylabel("Final Marks")
    fig.suptitle("Gender-wise Performance (Synthetic data)", fontsize=14, fontweight="bold")
    return _save(fig, "06_gender_performance.png")


def chart_performance_categories(df):
    counts = df["performance_category"].value_counts().reindex(CATEGORY_ORDER).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(counts.index, counts.values, color=[CATEGORY_COLORS[c] for c in counts.index])
    total = counts.sum()
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                f"{value}\n({value / total * 100:.1f}%)", ha="center", fontsize=10)
    ax.set_xlabel("Performance Category")
    ax.set_ylabel("Number of Students")
    ax.set_ylim(0, counts.max() * 1.18)
    _title(ax, "Students by Performance Category")
    return _save(fig, "07_performance_categories.png")


def chart_boxplot_outliers(df):
    cols = ["study_hours", "attendance", "assignment_score", "internal_marks",
            "previous_marks", "sleep_hours", "final_marks", "age"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), cols):
        sns.boxplot(y=df[col], ax=ax, color="#8fb8de", flierprops={"markerfacecolor": "red", "markersize": 4})
        ax.set_title(col)
        ax.set_ylabel("")
    fig.suptitle("Box Plots for Outlier Detection (red dots = outliers) - Synthetic data",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "08_boxplot_outliers.png")


def _importance_table(df):
    """Feature importance table. Pehle model_training ki CSV dhundta hai, warna quick RF banata hai."""
    path = REPORT_DIR / "feature_importance.csv"
    if path.exists():
        return pd.read_csv(path), "Best model (permutation importance)"
    X = pd.get_dummies(df[FEATURES], columns=["gender", "internet_access", "department"], dtype=int)
    X_train, X_test, y_train, y_test = train_test_split(X, df[TARGET], test_size=0.2, random_state=RANDOM_STATE)
    rf = RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE).fit(X_train, y_train)
    imp = permutation_importance(rf, X_test, y_test, n_repeats=5, random_state=RANDOM_STATE)
    table = pd.DataFrame({"feature": X.columns, "importance": imp.importances_mean})
    return table.sort_values("importance", ascending=False), "Quick Random Forest"


def chart_feature_importance(df):
    table, source = _importance_table(df)
    table = table.sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(table["feature"], table["importance"], color=sns.color_palette("viridis", len(table)))
    ax.set_xlabel("Importance (drop in R2 when feature is shuffled)")
    _title(ax, f"Feature Importance - {source}")
    return _save(fig, "09_feature_importance.png")


def chart_performance_comparison(df):
    cols = {"previous_marks": "Previous", "assignment_score": "Assignment",
            "internal_marks": "Internal", "final_marks": "Final"}
    avg = df.groupby("department")[list(cols)].mean().rename(columns=cols)
    long = avg.reset_index().melt(id_vars="department", var_name="Assessment", value_name="Average Score")
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=long, x="department", y="Average Score", hue="Assessment", palette="Set2", ax=ax)
    ax.set_xlabel("Department")
    ax.set_ylim(0, 80)
    ax.legend(title="Assessment", ncol=4, loc="upper center")
    _title(ax, "Academic Performance Comparison (Previous vs Assignment vs Internal vs Final)")
    return _save(fig, "10_academic_performance_comparison.png")


def generate_all_charts(df):
    ensure_dirs()
    _setup_style()
    funcs = [
        chart_marks_distribution, chart_study_vs_marks, chart_attendance_regression,
        chart_correlation_heatmap, chart_department_performance, chart_gender_performance,
        chart_performance_categories, chart_boxplot_outliers, chart_feature_importance,
        chart_performance_comparison,
    ]
    paths = []
    for func in funcs:
        path = func(df)
        print(f"  [OK] {path.name}")
        paths.append(path)
    return paths


def main():
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError("Pehle chalao:  python -m src.data_cleaning")
    df = pd.read_csv(CLEAN_DATA_PATH)
    print("Charts ban rahe hain...")
    paths = generate_all_charts(df)
    print(f"\n{len(paths)} charts save hue: {CHART_DIR}")


if __name__ == "__main__":
    main()
