"""
eda.py
------
Phase 4: Exploratory Data Analysis (EDA) - Pandas + NumPy se.

Ye file cleaned data padhkar statistics nikalti hai aur
outputs/reports/ mein CSV tables + ek text report save karti hai.

Chalane ka tareeka:
    python -m src.eda
"""

import numpy as np
import pandas as pd

from src.config import (
    CATEGORY_ORDER, CLEAN_DATA_PATH, NUMERIC_COLS, PASS_MARK, REPORT_DIR, ensure_dirs,
)


def load_clean_data(path=CLEAN_DATA_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} nahi mila. Pehle ye chalao:  python -m src.data_cleaning"
        )
    return pd.read_csv(path)


def descriptive_statistics(df):
    """Mean, median, mode, std, min, max - har numeric column ke liye."""
    rows = []
    for col in NUMERIC_COLS:
        rows.append({
            "column": col,
            "mean": df[col].mean(),
            "median": df[col].median(),
            "mode": df[col].mode().iloc[0],
            "std_dev": df[col].std(),
            "min": df[col].min(),
            "max": df[col].max(),
        })
    return pd.DataFrame(rows).round(2)


def group_summary(df, column):
    """Kisi bhi column (department, gender, semester) ke hisaab se performance summary."""
    summary = df.groupby(column).agg(
        students=("student_id", "count"),
        avg_marks=("final_marks", "mean"),
        median_marks=("final_marks", "median"),
        max_marks=("final_marks", "max"),
        min_marks=("final_marks", "min"),
        avg_attendance=("attendance", "mean"),
        avg_study_hours=("study_hours", "mean"),
        pass_percent=("final_marks", lambda s: (s >= PASS_MARK).mean() * 100),
    ).round(2)
    return summary


def category_distribution(df):
    """Performance category ke hisaab se students ki ginti aur percentage."""
    counts = df["performance_category"].value_counts().reindex(CATEGORY_ORDER).fillna(0).astype(int)
    out = pd.DataFrame({"students": counts, "percent": (counts / counts.sum() * 100).round(2)})
    return out


def correlation_analysis(df):
    """Numeric columns ka Pearson correlation matrix + final_marks ke saath ranking."""
    corr = df[NUMERIC_COLS].corr().round(3)
    with_target = corr["final_marks"].drop("final_marks").sort_values(ascending=False)
    return corr, with_target


def binned_relationship(df, column, bins, labels):
    """Study hours / attendance ko groups mein baant kar average marks nikalta hai."""
    group = pd.cut(df[column], bins=bins, labels=labels, include_lowest=True)
    out = df.groupby(group, observed=True).agg(
        students=("student_id", "count"), avg_marks=("final_marks", "mean")
    ).round(2)
    return out


def run_eda(df):
    """Poora EDA chalata hai, files save karta hai aur report text return karta hai."""
    ensure_dirs()
    lines = []
    add = lines.append

    add("EXPLORATORY DATA ANALYSIS REPORT (Synthetic Dataset)")
    add("=" * 62)
    add(f"Students analysed: {len(df)}")

    # 1. Descriptive statistics
    stats = descriptive_statistics(df)
    stats.to_csv(REPORT_DIR / "descriptive_statistics.csv", index=False)
    add("\n[1] DESCRIPTIVE STATISTICS")
    add(stats.to_string(index=False))

    add("\n[2] MARKS & ATTENDANCE SUMMARY")
    add(f"Highest final marks : {df['final_marks'].max():.1f}")
    add(f"Lowest final marks  : {df['final_marks'].min():.1f}")
    add(f"Average final marks : {df['final_marks'].mean():.2f}")
    add(f"Average attendance  : {df['attendance'].mean():.2f}%")
    add(f"Pass percentage     : {(df['final_marks'] >= PASS_MARK).mean() * 100:.2f}%")

    # 2. Group-wise
    for name, col in [("DEPARTMENT-WISE", "department"), ("GENDER-WISE", "gender"),
                      ("SEMESTER-WISE", "semester")]:
        table = group_summary(df, col)
        table.to_csv(REPORT_DIR / f"{col}_summary.csv")
        add(f"\n[3] {name} PERFORMANCE")
        add(table.to_string())

    # 3. Categories
    cats = category_distribution(df)
    cats.to_csv(REPORT_DIR / "performance_categories.csv")
    add("\n[4] PERFORMANCE CATEGORIES")
    add(cats.to_string())

    # 4. Study hours / attendance vs marks
    study = binned_relationship(df, "study_hours", [0, 2, 3, 4, 5, 20],
                                ["<2h", "2-3h", "3-4h", "4-5h", ">5h"])
    att = binned_relationship(df, "attendance", [0, 60, 70, 80, 90, 100],
                              ["<60%", "60-70%", "70-80%", "80-90%", ">90%"])
    add("\n[5] STUDY HOURS vs AVERAGE MARKS")
    add(study.to_string())
    add("\n[6] ATTENDANCE vs AVERAGE MARKS")
    add(att.to_string())

    # 5. Correlation
    corr, with_target = correlation_analysis(df)
    corr.to_csv(REPORT_DIR / "correlation_matrix.csv")
    add("\n[7] CORRELATION WITH final_marks (high -> low)")
    add(with_target.to_string())
    r_att = df["attendance"].corr(df["final_marks"])
    r_study = df["study_hours"].corr(df["final_marks"])
    add(f"\nAttendance vs Marks  : r = {r_att:.3f}")
    add(f"Study hours vs Marks : r = {r_study:.3f}")
    add("Note: correlation ka matlab causation (kaaran) nahi hota.")

    # 6. Top / bottom students
    cols = ["student_id", "student_name", "department", "semester", "final_marks", "attendance"]
    add("\n[8] TOP 10 STUDENTS")
    add(df.nlargest(10, "final_marks")[cols].to_string(index=False))
    add("\n[9] BOTTOM 10 STUDENTS (need academic support)")
    add(df.nsmallest(10, "final_marks")[cols].to_string(index=False))

    # NumPy ka ek example: percentiles
    p = np.percentile(df["final_marks"], [10, 25, 50, 75, 90])
    add("\n[10] FINAL MARKS PERCENTILES (NumPy)")
    add("10th: {:.1f} | 25th: {:.1f} | 50th: {:.1f} | 75th: {:.1f} | 90th: {:.1f}".format(*p))

    report = "\n".join(lines)
    (REPORT_DIR / "eda_report.txt").write_text(report, encoding="utf-8")
    return report


def main():
    df = load_clean_data()
    report = run_eda(df)
    print(report)
    print(f"\nSaved: {REPORT_DIR / 'eda_report.txt'} (aur CSV tables bhi)")


if __name__ == "__main__":
    main()
