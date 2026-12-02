"""
config.py
---------
Is file mein project ke saare paths, constants aur chhote helper functions hain.
Baaki saari files yahin se import karti hain, taaki ek jagah change karo to
poore project mein change ho jaye.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Folder aur file paths
# ---------------------------------------------------------------------------
# __file__ = ye file (src/config.py). parent.parent = project ka root folder.
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"
REPORT_DIR = OUTPUT_DIR / "reports"
MODEL_DIR = BASE_DIR / "models"

RAW_DATA_PATH = DATASET_DIR / "student_data.csv"            # synthetic raw data
CLEAN_DATA_PATH = DATASET_DIR / "student_data_cleaned.csv"  # cleaned data
ENCODED_DATA_PATH = DATASET_DIR / "student_data_encoded.csv"  # encoded data
MODEL_PATH = MODEL_DIR / "best_model.pkl"
MODEL_INFO_PATH = MODEL_DIR / "model_info.json"

# ---------------------------------------------------------------------------
# 2. General constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42       # same random state = har baar same result (reproducible)
PASS_MARK = 40          # 40 se kam final marks = Fail
SYNTHETIC_NOTE = (
    "This dataset is entirely SYNTHETIC (computer-generated). "
    "It contains no data from real students."
)

DEPARTMENTS = ["BCA", "BBA", "B.Com", "B.Sc IT", "BA"]

# ---------------------------------------------------------------------------
# 3. Columns ki lists
# ---------------------------------------------------------------------------
NUMERIC_COLS = [
    "age", "semester", "study_hours", "attendance", "assignment_score",
    "internal_marks", "previous_marks", "sleep_hours", "final_marks",
]
CATEGORICAL_COLS = ["gender", "internet_access", "department"]

# Valid range (min, max). Isse bahar ki value "incorrect data" maani jayegi.
VALID_RANGES = {
    "age": (16, 40),
    "semester": (1, 8),
    "study_hours": (0, 16),
    "attendance": (0, 100),
    "assignment_score": (0, 100),
    "internal_marks": (0, 100),
    "previous_marks": (0, 100),
    "sleep_hours": (2, 14),
    "final_marks": (0, 100),
}

# ---------------------------------------------------------------------------
# 4. Machine Learning ke features (DATA LEAKAGE se bachne ke liye)
# ---------------------------------------------------------------------------
# final_marks target hai. Isse bani koi bhi cheez (performance_category,
# result, marks_improvement) yahan allowed NAHI hai.
TARGET = "final_marks"
NUMERIC_FEATURES = [
    "age", "semester", "study_hours", "attendance",
    "assignment_score", "internal_marks", "previous_marks", "sleep_hours",
]
CATEGORICAL_FEATURES = ["gender", "internet_access", "department"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ---------------------------------------------------------------------------
# 5. Performance categories
# ---------------------------------------------------------------------------
CATEGORY_ORDER = ["Poor", "Below Average", "Average", "Good", "Excellent"]
CATEGORY_COLORS = {
    "Poor": "#d62728",
    "Below Average": "#ff7f0e",
    "Average": "#f2c200",
    "Good": "#2ca02c",
    "Excellent": "#1f77b4",
}


def categorize_marks(marks):
    """
    Marks (0-100) ko category mein badalta hai.

        < 40        -> Poor
        40 - 49.99  -> Below Average
        50 - 59.99  -> Average
        60 - 74.99  -> Good
        >= 75       -> Excellent

    Single number ya pandas Series dono chalte hain.
    """
    is_scalar = np.isscalar(marks)
    series = pd.Series([marks]) if is_scalar else pd.Series(marks)
    result = pd.cut(
        series,
        bins=[-np.inf, 40, 50, 60, 75, np.inf],
        labels=CATEGORY_ORDER,
        right=False,
    ).astype(object)
    if is_scalar:
        return result.iloc[0]
    return result


def ensure_dirs():
    """Zaroori folders bana deta hai (agar pehle se nahi hain)."""
    for folder in (DATASET_DIR, CHART_DIR, REPORT_DIR, MODEL_DIR):
        folder.mkdir(parents=True, exist_ok=True)
