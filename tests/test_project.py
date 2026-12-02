"""
test_project.py
---------------
Phase 9: Testing. Major features ke automated tests.

Chalane ka tareeka (project root se):
    python -m unittest discover tests -v

Note: Tests chalane se pehle `python main.py` ek baar chala lo.
"""

import unittest

import pandas as pd

from src.config import (
    CLEAN_DATA_PATH, FEATURES, MODEL_PATH, PASS_MARK, RAW_DATA_PATH, VALID_RANGES, categorize_marks,
)
from src.data_cleaning import clean_data, find_incorrect_values, iqr_outlier_report, validate_data
from src.generate_dataset import generate_dataset
from src.model_training import assert_no_leakage
from src.prediction import predict_marks, validate_student_input
from src.risk_detection import calculate_risk

EXPECTED_COLUMNS = [
    "student_id", "student_name", "gender", "age", "study_hours", "attendance",
    "assignment_score", "internal_marks", "previous_marks", "sleep_hours",
    "internet_access", "final_marks", "department", "semester",
]

SAMPLE_STUDENT = {
    "gender": "Male", "age": 21, "department": "BCA", "semester": 5, "study_hours": 4.0,
    "attendance": 80.0, "assignment_score": 60.0, "internal_marks": 62.0,
    "previous_marks": 65.0, "sleep_hours": 7.0, "internet_access": "Yes",
}


class TestDatasetGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = generate_dataset(n_students=600, seed=1)

    def test_columns_and_size(self):
        self.assertEqual(list(self.raw.columns), EXPECTED_COLUMNS)
        self.assertGreaterEqual(len(self.raw), 500)

    def test_has_problems_for_cleaning_practice(self):
        self.assertGreater(self.raw.isna().sum().sum(), 0, "Missing values hone chahiye")
        self.assertGreater(self.raw.duplicated().sum(), 0, "Duplicates hone chahiye")
        self.assertGreater(len(find_incorrect_values(self.raw)), 0, "Incorrect values hone chahiye")

    def test_reproducible(self):
        again = generate_dataset(n_students=600, seed=1)
        pd.testing.assert_frame_equal(self.raw, again)


class TestCleaning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = generate_dataset(n_students=600, seed=2)
        cls.clean, cls.report = clean_data(raw)

    def test_no_missing_or_duplicates(self):
        self.assertEqual(self.clean.isna().sum().sum(), 0)
        self.assertEqual(self.clean.duplicated().sum(), 0)
        self.assertEqual(self.clean["student_id"].duplicated().sum(), 0)

    def test_values_in_valid_range(self):
        for col, (low, high) in VALID_RANGES.items():
            self.assertTrue(self.clean[col].between(low, high).all(), f"{col} out of range")

    def test_validation_passes(self):
        self.assertEqual(validate_data(self.clean), [])

    def test_engineered_columns_exist(self):
        for col in ["engagement_score", "performance_category", "result", "marks_improvement"]:
            self.assertIn(col, self.clean.columns)

    def test_iqr_report_structure(self):
        report = iqr_outlier_report(self.clean, ["study_hours", "attendance"])
        self.assertEqual(len(report), 2)
        self.assertIn("outlier_count", report.columns)


class TestCategories(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(categorize_marks(39.9), "Poor")
        self.assertEqual(categorize_marks(40), "Below Average")
        self.assertEqual(categorize_marks(50), "Average")
        self.assertEqual(categorize_marks(60), "Good")
        self.assertEqual(categorize_marks(75), "Excellent")

    def test_series(self):
        result = categorize_marks(pd.Series([10, 55, 90]))
        self.assertEqual(list(result), ["Poor", "Average", "Excellent"])


class TestRiskDetection(unittest.TestCase):
    def test_levels(self):
        df = pd.DataFrame({
            "attendance": [90, 50, 70],
            "final_marks": [80, 30, 45],
            "internal_marks": [75, 30, 60],
            "previous_marks": [80, 35, 60],
        })
        out = calculate_risk(df)
        self.assertEqual(list(out["risk_level"]), ["Low Risk", "High Risk", "Medium Risk"])
        self.assertIn("Attendance below 60%", out.loc[1, "risk_reasons"])

    def test_on_real_data_levels_valid(self):
        if not CLEAN_DATA_PATH.exists():
            self.skipTest("Pehle python main.py chalao")
        out = calculate_risk(pd.read_csv(CLEAN_DATA_PATH))
        self.assertTrue(set(out["risk_level"]) <= {"Low Risk", "Medium Risk", "High Risk"})
        self.assertEqual(len(out), len(out.dropna(subset=["risk_level"])))


class TestMachineLearning(unittest.TestCase):
    def test_no_data_leakage(self):
        assert_no_leakage()
        for forbidden in ["final_marks", "performance_category", "result", "marks_improvement"]:
            self.assertNotIn(forbidden, FEATURES)

    def test_prediction_in_range(self):
        if not MODEL_PATH.exists():
            self.skipTest("Pehle python main.py chalao")
        result = predict_marks(SAMPLE_STUDENT)
        self.assertGreaterEqual(result["predicted_marks"], 0)
        self.assertLessEqual(result["predicted_marks"], 100)
        self.assertLessEqual(result["lower"], result["predicted_marks"])
        self.assertGreaterEqual(result["upper"], result["predicted_marks"])

    def test_better_inputs_give_higher_prediction(self):
        if not MODEL_PATH.exists():
            self.skipTest("Pehle python main.py chalao")
        weak = dict(SAMPLE_STUDENT, study_hours=1.0, attendance=50.0, previous_marks=40.0,
                    internal_marks=40.0, assignment_score=35.0)
        strong = dict(SAMPLE_STUDENT, study_hours=6.0, attendance=95.0, previous_marks=85.0,
                      internal_marks=80.0, assignment_score=75.0)
        self.assertGreater(predict_marks(strong)["predicted_marks"], predict_marks(weak)["predicted_marks"])

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            validate_student_input(dict(SAMPLE_STUDENT, attendance=150))
        with self.assertRaises(ValueError):
            validate_student_input(dict(SAMPLE_STUDENT, gender="Other"))
        bad = dict(SAMPLE_STUDENT)
        bad.pop("age")
        with self.assertRaises(ValueError):
            validate_student_input(bad)


class TestFilesExist(unittest.TestCase):
    def test_pipeline_outputs(self):
        if not RAW_DATA_PATH.exists():
            self.skipTest("Pehle python main.py chalao")
        self.assertTrue(CLEAN_DATA_PATH.exists())
        self.assertTrue(MODEL_PATH.exists())

    def test_pass_mark_constant(self):
        self.assertEqual(PASS_MARK, 40)


if __name__ == "__main__":
    unittest.main()
