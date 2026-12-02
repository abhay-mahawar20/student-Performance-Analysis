"""
prediction.py
-------------
Saved ML model (models/best_model.pkl) ko load karke ek student ke
estimated final marks predict karta hai.

Chalane ka tareeka (demo):
    python -m src.prediction
"""

import json

import joblib
import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES, FEATURES, MODEL_INFO_PATH, MODEL_PATH, NUMERIC_FEATURES,
    VALID_RANGES, categorize_marks,
)

MODEL_LIMITATIONS = [
    "The model was trained on SYNTHETIC data, not data from real students.",
    "This prediction is only an estimate. Actual results depend on factors such as motivation, "
    "health, and teaching quality that are not included in the data.",
    "The model's error may vary for each student (see the likely range below).",
    "Do not use this estimate to make final decisions about any student.",
]


def model_exists():
    return MODEL_PATH.exists() and MODEL_INFO_PATH.exists()


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Train it first with: python -m src.model_training")
    return joblib.load(MODEL_PATH)


def load_model_info():
    if not MODEL_INFO_PATH.exists():
        raise FileNotFoundError("model_info.json not found. Train the model first.")
    return json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8"))


def validate_student_input(student):
    """Input check karta hai. Galat ho to ValueError raise karta hai."""
    missing = [f for f in FEATURES if f not in student]
    if missing:
        raise ValueError(f"Ye fields missing hain: {missing}")
    for col in NUMERIC_FEATURES:
        low, high = VALID_RANGES[col]
        try:
            value = float(student[col])
        except (TypeError, ValueError):
            raise ValueError(f"{col} ek number hona chahiye (mila: {student[col]!r}).")
        if not (low <= value <= high):
            raise ValueError(f"{col} {low} aur {high} ke beech hona chahiye (mila: {value}).")
    if student["gender"] not in ("Male", "Female"):
        raise ValueError("gender 'Male' ya 'Female' hona chahiye.")
    if student["internet_access"] not in ("Yes", "No"):
        raise ValueError("internet_access 'Yes' ya 'No' hona chahiye.")


def predict_marks(student, model=None, info=None):
    """
    Ek student (dict) ke liye estimated final marks.

    Return dict:
        predicted_marks, lower, upper (likely range +- RMSE), category
    """
    validate_student_input(student)
    model = model or load_model()
    info = info or load_model_info()

    row = pd.DataFrame([{col: student[col] for col in FEATURES}])
    raw = float(model.predict(row)[0])
    predicted = min(max(raw, 0.0), 100.0)          # marks 0-100 ke beech
    rmse = info["metrics"]["RMSE"]
    return {
        "predicted_marks": round(predicted, 1),
        "lower": round(max(predicted - rmse, 0.0), 1),
        "upper": round(min(predicted + rmse, 100.0), 1),
        "category": categorize_marks(predicted),
        "model": info["best_model"],
        "rmse": rmse,
    }


def main():
    sample = {
        "gender": "Female", "age": 20, "department": "BCA", "semester": 4,
        "study_hours": 4.5, "attendance": 82.0, "assignment_score": 65.0,
        "internal_marks": 66.0, "previous_marks": 68.0, "sleep_hours": 7.0,
        "internet_access": "Yes",
    }
    result = predict_marks(sample)
    print("Sample student:", sample)
    print(f"\nEstimated final marks : {result['predicted_marks']}")
    print(f"Likely range          : {result['lower']} - {result['upper']}  (+-RMSE {result['rmse']:.2f})")
    print(f"Category              : {result['category']}")
    print(f"Model                 : {result['model']}")
    print("\nLimitations:")
    for line in MODEL_LIMITATIONS:
        print(" -", line)


if __name__ == "__main__":
    main()
