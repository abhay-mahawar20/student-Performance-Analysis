"""
generate_dataset.py
-------------------
SYNTHETIC (nakli) student dataset banata hai.

Dataset mein jaan-boojh kar ye problems daali gayi hain, taaki Data Cleaning
practice ho sake:
    * Missing values (kuch cells khali)
    * Duplicate rows
    * Incorrect values (jaise attendance 120%, negative study hours)
    * Kuch statistical outliers (jaise study_hours = 13)

Chalane ka tareeka (project root se):
    python -m src.generate_dataset
"""

import numpy as np
import pandas as pd

from src.config import DEPARTMENTS, RANDOM_STATE, RAW_DATA_PATH, SYNTHETIC_NOTE, ensure_dirs

# Fictional naam. Ye sirf random combinations hain, real students se koi link nahi.
MALE_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Arjun", "Rohan", "Karan", "Rahul", "Aman",
    "Nikhil", "Siddharth", "Harsh", "Vikram", "Manish", "Deepak", "Ankit",
    "Kunal", "Yash", "Pranav", "Sahil", "Mohit",
]
FEMALE_NAMES = [
    "Ananya", "Diya", "Isha", "Kavya", "Meera", "Neha", "Pooja", "Riya",
    "Sneha", "Tanvi", "Priya", "Aditi", "Simran", "Nisha", "Sakshi",
    "Kritika", "Shreya", "Anjali", "Divya", "Komal",
]
SURNAMES = [
    "Sharma", "Verma", "Gupta", "Singh", "Patel", "Mehta", "Joshi", "Yadav",
    "Reddy", "Nair", "Iyer", "Khan", "Das", "Mishra", "Chauhan", "Kapoor",
    "Malhotra", "Bansal", "Agarwal", "Saxena", "Pandey", "Rao", "Jain", "Thakur",
]

# Har department ka halka sa "difficulty offset" (final marks par asar)
DEPARTMENT_EFFECT = {"BCA": 1.0, "BBA": 0.0, "B.Com": -1.0, "B.Sc IT": 2.0, "BA": -1.5}


def _clip_round(values, low, high, decimals=1):
    """Values ko [low, high] ke beech rakhta hai aur round karta hai."""
    return np.round(np.clip(values, low, high), decimals)


def generate_clean_students(n_students, rng):
    """Pehle bilkul saaf (clean) synthetic students banata hai."""
    # --- Basic info ---------------------------------------------------------
    gender = rng.choice(["Male", "Female"], size=n_students, p=[0.52, 0.48])
    first_names = [
        rng.choice(MALE_NAMES) if g == "Male" else rng.choice(FEMALE_NAMES)
        for g in gender
    ]
    last_names = rng.choice(SURNAMES, size=n_students)
    names = [f"{f} {l}" for f, l in zip(first_names, last_names)]

    department = rng.choice(DEPARTMENTS, size=n_students, p=[0.28, 0.22, 0.18, 0.20, 0.12])
    semester = rng.integers(1, 7, size=n_students)               # 1 se 6
    age = 18 + (semester - 1) // 2 + rng.integers(0, 3, size=n_students)

    # --- Habits -------------------------------------------------------------
    study_hours = _clip_round(rng.normal(3.5, 1.4, n_students), 0.5, 9.0)
    attendance = _clip_round(rng.normal(76, 12, n_students), 35, 100)
    sleep_hours = _clip_round(rng.normal(6.9, 1.0, n_students), 4.0, 9.5)
    internet_access = rng.choice(["Yes", "No"], size=n_students, p=[0.85, 0.15])

    # --- Academic scores ----------------------------------------------------
    # "ability" ek hidden factor hai: smart/hardworking students ke sab scores achhe.
    ability = rng.normal(0, 1, n_students)

    previous_marks = _clip_round(62 + 13 * ability + rng.normal(0, 4, n_students), 20, 98)
    assignment_score = _clip_round(
        52 + 9 * ability + 1.8 * (study_hours - 3.5) + 0.15 * (attendance - 76)
        + rng.normal(0, 7, n_students),
        10, 100,
    )
    internal_marks = _clip_round(
        3 + 0.5 * previous_marks + 0.2 * assignment_score + 0.15 * attendance
        + 1.0 * study_hours + rng.normal(0, 5, n_students),
        10, 100,
    )

    # --- Final marks (target) -------------------------------------------------
    dept_effect = np.array([DEPARTMENT_EFFECT[d] for d in department])
    sleep_penalty = -1.2 * np.abs(sleep_hours - 7.5)       # 7.5 ghante ideal maane
    internet_bonus = np.where(internet_access == "Yes", 1.5, 0.0)

    final_marks = _clip_round(
        4
        + 0.30 * previous_marks
        + 0.22 * internal_marks
        + 0.10 * assignment_score
        + 0.10 * attendance
        + 1.6 * study_hours
        + sleep_penalty
        + internet_bonus
        + dept_effect
        + rng.normal(0, 5, n_students),
        5, 100,
    )

    df = pd.DataFrame({
        "student_id": [f"STU{i:04d}" for i in range(1, n_students + 1)],
        "student_name": names,
        "gender": gender,
        "age": age,
        "study_hours": study_hours,
        "attendance": attendance,
        "assignment_score": assignment_score,
        "internal_marks": internal_marks,
        "previous_marks": previous_marks,
        "sleep_hours": sleep_hours,
        "internet_access": internet_access,
        "final_marks": final_marks,
        "department": department,
        "semester": semester,
    })
    return df


def inject_data_problems(df, rng):
    """Dataset ko 'gandha' banata hai (cleaning practice ke liye)."""
    df = df.copy()
    n = len(df)

    # 1) Random missing values (~3% har column mein)
    missing_cols = [
        "gender", "age", "study_hours", "attendance", "assignment_score",
        "internal_marks", "previous_marks", "sleep_hours", "internet_access",
    ]
    for col in missing_cols:
        idx = rng.choice(df.index, size=int(0.03 * n), replace=False)
        df.loc[idx, col] = np.nan

    # 2) final_marks (target) mein bhi kuch missing
    idx = rng.choice(df.index, size=6, replace=False)
    df.loc[idx, "final_marks"] = np.nan

    # 3) Incorrect (impossible) values
    idx = rng.choice(df.index, size=5, replace=False)
    df.loc[idx, "attendance"] = [105.0, 110.0, 120.0, 135.0, 108.0]       # >100%
    idx = rng.choice(df.index, size=3, replace=False)
    df.loc[idx, "study_hours"] = [-2.0, -1.5, -3.0]                       # negative
    idx = rng.choice(df.index, size=3, replace=False)
    df.loc[idx, "final_marks"] = [105.0, 120.0, 150.0]                    # >100
    idx = rng.choice(df.index, size=2, replace=False)
    df.loc[idx, "age"] = [5.0, 99.0]                                      # impossible age
    idx = rng.choice(df.index, size=2, replace=False)
    df.loc[idx, "sleep_hours"] = [18.0, 20.0]                             # >24h ke paas

    # 4) Valid lekin extreme (outlier) values
    idx = rng.choice(df.index, size=4, replace=False)
    df.loc[idx, "study_hours"] = [12.0, 13.0, 14.0, 12.5]
    idx = rng.choice(df.index, size=3, replace=False)
    df.loc[idx, "sleep_hours"] = [11.0, 11.5, 12.0]

    # 5) Duplicate rows (exact copies)
    duplicates = df.sample(25, random_state=RANDOM_STATE)
    df = pd.concat([df, duplicates], ignore_index=True)
    df = df.sort_values("student_id", kind="stable").reset_index(drop=True)
    return df


def generate_dataset(n_students=800, seed=RANDOM_STATE):
    """Poora synthetic dataset (problems ke saath) return karta hai."""
    rng = np.random.default_rng(seed)
    clean = generate_clean_students(n_students, rng)
    return inject_data_problems(clean, rng)


def main():
    ensure_dirs()
    df = generate_dataset()
    df.to_csv(RAW_DATA_PATH, index=False)

    print("=" * 70)
    print("PHASE 2: SYNTHETIC DATASET GENERATION")
    print("=" * 70)
    print(SYNTHETIC_NOTE)
    print(f"\nFile save hui : {RAW_DATA_PATH}")
    print(f"Total rows    : {len(df)}  (800 unique students + 25 duplicate rows)")
    print(f"Total columns : {df.shape[1]}")
    print("\nPehli 5 rows:")
    print(df.head().to_string(index=False))
    print("\nMissing values (column-wise):")
    print(df.isna().sum().to_string())
    print(f"\nExact duplicate rows: {df.duplicated().sum()}")
    return df


if __name__ == "__main__":
    main()
