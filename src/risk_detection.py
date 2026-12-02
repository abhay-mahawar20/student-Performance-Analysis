"""
risk_detection.py
-----------------
Phase 7: Rule-based Academic Risk Detection.

Har rule ke points hain. Total points se risk level milta hai:

    Rule                                         Points
    -------------------------------------------  ------
    Attendance < 60%                                2
    Attendance 60% - 74.99%                         1
    Final marks < 40 (fail)                         3
    Final marks 40 - 49.99                          1
    Internal marks < 40                             2
    Internal marks 40 - 49.99                       1
    Internal AND previous marks both < 50           1   (consistently low)

    Total points 0-1 -> Low Risk
    Total points 2-3 -> Medium Risk
    Total points >= 4 -> High Risk

IMPORTANT: Ye rules transparent hain (har decision ka reason dikhta hai).
Ye 'academic support indicators' hain, kisi student ke future ki
definitive prediction NAHI.

Chalane ka tareeka:
    python -m src.risk_detection
"""

import pandas as pd

from src.config import CLEAN_DATA_PATH, REPORT_DIR, ensure_dirs

RISK_DISCLAIMER = (
    "These risk levels are academic SUPPORT INDICATORS based on simple, transparent rules. "
    "They are NOT definitive predictions about any student's future. A student flagged "
    "'High Risk' needs timely guidance and support, not a label. Data used here is synthetic."
)

RISK_ORDER = ["Low Risk", "Medium Risk", "High Risk"]
RISK_COLORS = {"Low Risk": "#2ca02c", "Medium Risk": "#ff9800", "High Risk": "#d62728"}

# (rule ka naam, points)
RULE_TABLE = pd.DataFrame([
    ("Attendance below 60%", 2),
    ("Attendance between 60% and 75%", 1),
    ("Final marks below 40 (fail)", 3),
    ("Final marks between 40 and 50", 1),
    ("Internal marks below 40", 2),
    ("Internal marks between 40 and 50", 1),
    ("Internal and previous marks both below 50 (consistently low)", 1),
], columns=["rule", "points"])


def _level_from_score(score):
    if score >= 4:
        return "High Risk"
    if score >= 2:
        return "Medium Risk"
    return "Low Risk"


def calculate_risk(df):
    """
    DataFrame mein 3 naye columns jodta hai:
        risk_score, risk_level, risk_reasons
    """
    df = df.copy()

    att, fin = df["attendance"], df["final_marks"]
    internal, prev = df["internal_marks"], df["previous_marks"]

    rules = [
        (att < 60, 2, "Attendance below 60%"),
        ((att >= 60) & (att < 75), 1, "Attendance between 60% and 75%"),
        (fin < 40, 3, "Final marks below 40 (fail)"),
        ((fin >= 40) & (fin < 50), 1, "Final marks between 40 and 50"),
        (internal < 40, 2, "Internal marks below 40"),
        ((internal >= 40) & (internal < 50), 1, "Internal marks between 40 and 50"),
        ((internal < 50) & (prev < 50), 1, "Consistently low internal and previous marks"),
    ]

    score = pd.Series(0, index=df.index)
    for mask, points, _ in rules:
        score = score + mask.astype(int) * points

    mask_lists = [m.tolist() for m, _, _ in rules]
    texts = [t for _, _, t in rules]
    reasons = [
        "; ".join(t for t, hit in zip(texts, hits) if hit) or "No risk indicators"
        for hits in zip(*mask_lists)
    ]

    df["risk_score"] = score
    df["risk_level"] = score.apply(_level_from_score)
    df["risk_reasons"] = reasons
    return df


def risk_summary(df):
    """Risk level ke hisaab se count aur percentage."""
    counts = df["risk_level"].value_counts().reindex(RISK_ORDER).fillna(0).astype(int)
    return pd.DataFrame({"students": counts, "percent": (counts / counts.sum() * 100).round(2)})


def save_risk_reports(df):
    """Risk reports CSV mein save karta hai (all, high, medium, low)."""
    ensure_dirs()
    cols = ["student_id", "student_name", "department", "semester", "attendance",
            "internal_marks", "previous_marks", "final_marks", "risk_score",
            "risk_level", "risk_reasons"]
    ordered = df.sort_values("risk_score", ascending=False)
    paths = {}
    for label, sub in [("all", ordered),
                       ("high", ordered[ordered["risk_level"] == "High Risk"]),
                       ("medium", ordered[ordered["risk_level"] == "Medium Risk"]),
                       ("low", ordered[ordered["risk_level"] == "Low Risk"])]:
        path = REPORT_DIR / f"risk_report_{label}.csv"
        sub[cols].to_csv(path, index=False)
        paths[label] = path
    summary_text = (
        "ACADEMIC RISK SUMMARY (Synthetic Data)\n" + "=" * 40 + "\n"
        + risk_summary(df).to_string() + "\n\nRULES:\n" + RULE_TABLE.to_string(index=False)
        + "\n\nDISCLAIMER:\n" + RISK_DISCLAIMER + "\n"
    )
    (REPORT_DIR / "risk_summary.txt").write_text(summary_text, encoding="utf-8")
    return paths, summary_text


def main():
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError("Pehle chalao:  python -m src.data_cleaning")
    df = calculate_risk(pd.read_csv(CLEAN_DATA_PATH))
    paths, summary = save_risk_reports(df)
    print(summary)
    print("Top 5 highest-risk students:")
    cols = ["student_id", "student_name", "attendance", "final_marks", "risk_score", "risk_level"]
    print(df.sort_values("risk_score", ascending=False).head(5)[cols].to_string(index=False))
    for label, path in paths.items():
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
