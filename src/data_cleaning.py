"""
data_cleaning.py
----------------
Phase 3: Data Cleaning aur Preprocessing.

Steps (is order mein):
    1. Raw CSV load karna
    2. Data types theek karna (text clean, numbers convert)
    3. Duplicate rows hatana
    4. Incorrect (impossible) values detect karke missing banana
    5. Target (final_marks) missing wali rows hatana
    6. Missing values bharna (median / mode)
    7. Outliers detect karna (IQR) + visualization + capping
    8. Feature engineering
    9. Categorical encoding
   10. Data validation
   11. Cleaned data + report save karna

Chalane ka tareeka:
    python -m src.data_cleaning
"""

import matplotlib

matplotlib.use("Agg")  # Agg = bina window ke chart file mein save karna
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    CATEGORICAL_COLS, CHART_DIR, CLEAN_DATA_PATH, ENCODED_DATA_PATH, NUMERIC_COLS,
    PASS_MARK, RAW_DATA_PATH, REPORT_DIR, VALID_RANGES, categorize_marks, ensure_dirs,
)

# Outliers ko sirf in columns mein "cap" karenge. Marks aur attendance mein low
# values asli at-risk students ho sakte hain, unhe hide nahi karna chahiye.
CAP_COLUMNS = ["study_hours", "sleep_hours", "age"]


# ---------------------------------------------------------------------------
# Step 1: Load
# ---------------------------------------------------------------------------
def load_raw_data(path=RAW_DATA_PATH):
    """CSV file ko pandas DataFrame mein padhta hai."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} nahi mila. Pehle ye chalao:  python -m src.generate_dataset"
        )
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Step 2: Data type conversion
# ---------------------------------------------------------------------------
def convert_data_types(df):
    """Text ko clean karta hai aur number columns ko numeric banata hai."""
    df = df.copy()

    # Text columns: extra space hatao, Title Case karo (male -> Male)
    for col in ["student_id", "student_name", "gender", "internet_access", "department"]:
        df[col] = df[col].astype("string").str.strip()
    df["student_id"] = df["student_id"].str.upper()
    df["gender"] = df["gender"].str.title()
    df["internet_access"] = df["internet_access"].str.title()

    # Numeric columns: agar koi text aa gaya to NaN ban jayega (errors="coerce")
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Normal python object type par wapas (Streamlit/sklearn ke liye safe)
    for col in ["student_id", "student_name", "gender", "internet_access", "department"]:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    return df


# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------
def missing_value_report(df):
    """Har column mein kitne values missing hain (count + percentage)."""
    report = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percent": (df.isna().mean() * 100).round(2),
    })
    return report[report["missing_count"] > 0].sort_values("missing_count", ascending=False)


def find_incorrect_values(df):
    """VALID_RANGES se bahar ki values ginta hai. Return: {column: count}."""
    problems = {}
    for col, (low, high) in VALID_RANGES.items():
        bad = df[col].notna() & ((df[col] < low) | (df[col] > high))
        if bad.sum() > 0:
            problems[col] = int(bad.sum())
    return problems


def iqr_outlier_report(df, columns):
    """
    IQR method se outliers dhundta hai.

        Q1 = 25th percentile, Q3 = 75th percentile
        IQR = Q3 - Q1
        Lower fence = Q1 - 1.5 * IQR
        Upper fence = Q3 + 1.5 * IQR
        Fence ke bahar ki value = outlier
    """
    rows = []
    for col in columns:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((df[col] < lower) | (df[col] > upper)).sum())
        rows.append({
            "column": col, "Q1": round(q1, 2), "Q3": round(q3, 2), "IQR": round(iqr, 2),
            "lower_fence": round(lower, 2), "upper_fence": round(upper, 2),
            "outlier_count": n_out,
        })
    return pd.DataFrame(rows)


def cap_outliers(df, columns):
    """Outliers ko fence ki value par 'cap' (winsorize) karta hai."""
    df = df.copy()
    for col in columns:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        df[col] = df[col].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)
    return df


def plot_outliers(before, after, columns, path):
    """Capping se pehle aur baad ke box plots ek image mein save karta hai."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, len(columns), figsize=(4.5 * len(columns), 8))
    for i, col in enumerate(columns):
        sns.boxplot(y=before[col], ax=axes[0, i], color="#e57373")
        axes[0, i].set_title(f"{col} - BEFORE capping")
        sns.boxplot(y=after[col], ax=axes[1, i], color="#81c784")
        axes[1, i].set_title(f"{col} - AFTER capping")
    fig.suptitle("Outlier Visualization (IQR method) - Synthetic Data", fontsize=14, y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Feature engineering + encoding
# ---------------------------------------------------------------------------
def engineer_features(df):
    """
    Naye useful columns banata hai.

    ML ke liye safe (final_marks use nahi hota):
        engagement_score, sleep_category, attendance_band
    Sirf analysis ke liye (final_marks se bane, ML mein MAT use karo):
        performance_category, result, marks_improvement
    """
    df = df.copy()
    df["engagement_score"] = ((df["attendance"] + df["assignment_score"] + df["internal_marks"]) / 3).round(2)
    df["sleep_category"] = pd.cut(
        df["sleep_hours"], bins=[0, 6, 8, 24], labels=["Low (<6h)", "Normal (6-8h)", "High (>8h)"],
        right=False,
    ).astype(object)
    df["attendance_band"] = pd.cut(
        df["attendance"], bins=[0, 60, 75, 101], labels=["Low (<60%)", "Moderate (60-75%)", "Good (>=75%)"],
        right=False,
    ).astype(object)

    # ---- Target se bane columns (analysis only) ----
    df["performance_category"] = categorize_marks(df["final_marks"])
    df["result"] = np.where(df["final_marks"] >= PASS_MARK, "Pass", "Fail")
    df["marks_improvement"] = (df["final_marks"] - df["previous_marks"]).round(2)
    return df


def encode_categorical(df):
    """
    ML-friendly encoded copy banata hai:
        gender          -> gender_code (Male=1, Female=0)
        internet_access -> internet_code (Yes=1, No=0)
        department      -> one-hot columns (dept_BCA, dept_BBA ...)
    """
    enc = df.copy()
    enc["gender_code"] = (enc["gender"] == "Male").astype(int)
    enc["internet_code"] = (enc["internet_access"] == "Yes").astype(int)
    dummies = pd.get_dummies(enc["department"], prefix="dept", dtype=int)
    enc = pd.concat([enc, dummies], axis=1)
    return enc


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_data(df):
    """Cleaned data par final checks. Problems ki list return karta hai (khali = sab theek)."""
    problems = []
    if df.isna().sum().sum() > 0:
        problems.append("Missing values abhi bhi hain.")
    if df.duplicated().sum() > 0:
        problems.append("Duplicate rows abhi bhi hain.")
    if df["student_id"].duplicated().sum() > 0:
        problems.append("Duplicate student_id mile.")
    bad = find_incorrect_values(df)
    if bad:
        problems.append(f"Out-of-range values: {bad}")
    if not set(df["gender"].unique()) <= {"Male", "Female"}:
        problems.append("Gender mein unexpected value hai.")
    if not set(df["internet_access"].unique()) <= {"Yes", "No"}:
        problems.append("internet_access mein unexpected value hai.")
    return problems


# ---------------------------------------------------------------------------
# Main cleaning pipeline
# ---------------------------------------------------------------------------
def clean_data(raw_df):
    """Poora cleaning pipeline chalata hai. Return: (clean_df, report_text)."""
    log = []
    add = log.append

    add("DATA CLEANING REPORT (Synthetic Dataset)")
    add("=" * 60)
    add(f"Raw shape: {raw_df.shape[0]} rows x {raw_df.shape[1]} columns")

    # 2. Types
    df = convert_data_types(raw_df)

    # Initial detection
    add("\n[1] MISSING VALUES (cleaning se pehle)")
    add(missing_value_report(df).to_string())
    add("\n[2] INCORRECT VALUES (valid range se bahar)")
    incorrect = find_incorrect_values(df)
    add(str(incorrect) if incorrect else "Koi nahi")

    # 3. Duplicates
    exact_dups = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    id_dups = int(df["student_id"].duplicated().sum())
    df = df.drop_duplicates(subset="student_id", keep="first").reset_index(drop=True)
    add(f"\n[3] DUPLICATES: {exact_dups} exact duplicate rows aur {id_dups} duplicate student_id hataye.")

    # 4. Incorrect -> NaN
    for col, (low, high) in VALID_RANGES.items():
        bad = df[col].notna() & ((df[col] < low) | (df[col] > high))
        df.loc[bad, col] = np.nan
    add("[4] Incorrect values ko NaN bana diya (aage impute honge).")

    # 5. Target missing -> rows drop
    n_before = len(df)
    df = df.dropna(subset=["final_marks"]).reset_index(drop=True)
    add(f"[5] final_marks missing/invalid wali {n_before - len(df)} rows drop ki "
        "(target ko kabhi impute nahi karte).")

    # 6. Impute
    add("\n[6] MISSING VALUE TREATMENT")
    for col in [c for c in NUMERIC_COLS if c != "final_marks"]:
        n_missing = int(df[col].isna().sum())
        if n_missing:
            median = df[col].median()
            df[col] = df[col].fillna(median)
            add(f"   {col:<18}: {n_missing:>3} missing -> median ({median:.2f}) se bhare")
    for col in CATEGORICAL_COLS:
        n_missing = int(df[col].isna().sum())
        if n_missing:
            mode = df[col].mode()[0]
            df[col] = df[col].fillna(mode)
            add(f"   {col:<18}: {n_missing:>3} missing -> mode ({mode}) se bhare")

    # Integer columns ko int type do
    df["age"] = df["age"].round().astype(int)
    df["semester"] = df["semester"].round().astype(int)

    # 7. Outliers
    numeric_for_iqr = [c for c in NUMERIC_COLS if c not in ("semester",)]
    outliers = iqr_outlier_report(df, numeric_for_iqr)
    add("\n[7] OUTLIER REPORT (IQR method, capping se pehle)")
    add(outliers.to_string(index=False))
    capped = cap_outliers(df, CAP_COLUMNS)
    capped["age"] = capped["age"].round().astype(int)
    plot_outliers(df, capped, CAP_COLUMNS, CHART_DIR / "00_outliers_before_after.png")
    add(f"\nCapping sirf in columns par ki: {CAP_COLUMNS}")
    add("Chart saved: outputs/charts/00_outliers_before_after.png")
    df = capped

    # 8. Features
    df = engineer_features(df)
    add("\n[8] FEATURE ENGINEERING: engagement_score, sleep_category, attendance_band, "
        "performance_category, result, marks_improvement")

    # 10. Validation (encoding save karne se pehle)
    problems = validate_data(df)
    add("\n[10] DATA VALIDATION")
    if problems:
        add("   FAIL: " + " | ".join(problems))
        raise ValueError("Validation fail: " + " | ".join(problems))
    add("   PASS: koi missing, duplicate ya out-of-range value nahi bachi.")

    add(f"\nFinal cleaned shape: {df.shape[0]} rows x {df.shape[1]} columns")
    return df, "\n".join(log)


def main():
    ensure_dirs()
    raw = load_raw_data()
    clean, report = clean_data(raw)

    clean.to_csv(CLEAN_DATA_PATH, index=False)
    clean.to_excel(REPORT_DIR / "student_data_cleaned.xlsx", index=False)   # Excel copy
    encode_categorical(clean).to_csv(ENCODED_DATA_PATH, index=False)         # 9. Encoding
    (REPORT_DIR / "cleaning_report.txt").write_text(report, encoding="utf-8")

    print(report)
    print(f"\nSaved: {CLEAN_DATA_PATH}")
    print(f"Saved: {ENCODED_DATA_PATH}")
    print(f"Saved: {REPORT_DIR / 'cleaning_report.txt'}")
    return clean


if __name__ == "__main__":
    main()
