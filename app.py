"""
app.py
------
Phase 8: Interactive Streamlit Dashboard.

Run from the project root:
    streamlit run app.py

Pages:
    1. Overview            2. Student Analysis    3. Department Analysis
    4. Prediction          5. Risk Analysis

Run `python main.py` first to generate the data and train the model.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.config import (
    CATEGORY_COLORS, CATEGORY_ORDER, CHART_DIR, CLEAN_DATA_PATH, PASS_MARK, REPORT_DIR,
    SYNTHETIC_NOTE,
)
from src.prediction import MODEL_LIMITATIONS, load_model, load_model_info, model_exists, predict_marks
from src.risk_detection import RISK_COLORS, RISK_DISCLAIMER, RISK_ORDER, RULE_TABLE, calculate_risk

# ---------------------------------------------------------------------------
# Page setup + CSS (responsive + professional look)
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Student Performance Analysis", page_icon="🎓", layout="wide")

CUSTOM_CSS = """
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1250px;}
.stApp {
    background: linear-gradient(145deg, #f7fafc 0%, #eef5f4 100%);
}
[data-testid="stSidebar"] {
    background: #12343b;
    border-right: 1px solid #1d4d56;
}
[data-testid="stSidebar"] * {color: #f4fbfa;}
[data-testid="stSidebar"] hr {border-color: rgba(255,255,255,0.14);}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color: #d7e9e7;}
.stButton > button, .stDownloadButton > button {
    border-radius: 10px;
    border: 1px solid #1e6e78;
    color: #12343b;
    background: #ffffff;
}
.stButton > button[kind="primary"] {
    background: #0f766e;
    color: #ffffff;
    border: none;
}
.stTabs [data-baseweb="tab-list"] {gap: 8px;}
.stTabs [data-baseweb="tab"] {
    background: #e6f2ef;
    border-radius: 8px 8px 0 0;
    color: #31575d;
}
.stTabs [aria-selected="true"] {
    background: #d3e9e5;
    color: #0f766e;
    border-bottom: 3px solid #0f766e;
}
.hero {
    background: linear-gradient(120deg, #12343b 0%, #1e6e78 65%, #2a9d8f 100%);
    padding: 1.2rem 1.6rem; border-radius: 14px; color: #ffffff; margin-bottom: 1rem;
    box-shadow: 0 8px 24px rgba(18, 52, 59, 0.12);
}
.hero h1 {margin: 0; font-size: 1.9rem; color: #ffffff;}
.hero p {margin: 0.3rem 0 0 0; opacity: 0.92; font-size: 0.95rem;}
div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid #d7e7e4;
    border-top: 3px solid #2a9d8f;
    padding: 14px 16px; border-radius: 12px;
    box-shadow: 0 4px 14px rgba(18, 52, 59, 0.06);
}
.badge {display: inline-block; padding: 4px 14px; border-radius: 20px; color: #fff; font-weight: 600;}
.synthetic-tag {
    background: #fff6df; color: #805b16; border: 1px solid #efd79a;
    padding: 6px 12px; border-radius: 8px; font-size: 0.85rem; margin-bottom: 0.8rem;
}
@media (max-width: 768px) {
    .hero h1 {font-size: 1.35rem;}
    .hero p {font-size: 0.85rem;}
    .block-container {padding-left: 0.8rem; padding-right: 0.8rem;}
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
sns.set_theme(style="whitegrid", palette=["#2a9d8f", "#e9c46a", "#e76f51", "#264653", "#457b9d"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    """Load cleaned data and add risk columns; cache the result for faster access."""
    return calculate_risk(pd.read_csv(CLEAN_DATA_PATH))


@st.cache_resource
def get_model():
    return load_model(), load_model_info()


def show(fig):
    """Matplotlib figure dikhata hai aur memory free karta hai."""
    st.pyplot(fig)
    plt.close(fig)


def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def badge(text, color):
    return f'<span class="badge" style="background:{color};">{text}</span>'


def header(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="synthetic-tag">⚠️ {SYNTHETIC_NOTE}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 1: Overview
# ---------------------------------------------------------------------------
def page_overview(df):
    header("📊 Overview", "A quick summary of the filtered dataset")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Students", f"{len(df):,}")
    c2.metric("Average Marks", f"{df['final_marks'].mean():.1f}")
    c3.metric("Average Attendance", f"{df['attendance'].mean():.1f}%")
    c4.metric("Pass Percentage", f"{(df['final_marks'] >= PASS_MARK).mean() * 100:.1f}%")
    c5.metric("High-Risk Students", f"{(df['risk_level'] == 'High Risk').sum():,}")

    left, right = st.columns(2)
    with left:
        st.subheader("Performance Distribution")
        counts = df["performance_category"].value_counts().reindex(CATEGORY_ORDER).fillna(0)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(counts.index, counts.values, color=[CATEGORY_COLORS[c] for c in counts.index])
        for i, v in enumerate(counts.values):
            ax.text(i, v + 2, int(v), ha="center", fontsize=9)
        ax.set_ylabel("Students")
        ax.tick_params(axis="x", rotation=20)
        show(fig)
    with right:
        st.subheader("Final Marks Histogram")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(df["final_marks"], bins=20, kde=True, color="#3a7bd5", ax=ax)
        ax.axvline(PASS_MARK, color="red", linestyle="--", label=f"Pass mark = {PASS_MARK}")
        ax.set_xlabel("Final Marks")
        ax.legend()
        show(fig)

    st.subheader("🏆 Top 10 Students")
    cols = ["student_id", "student_name", "department", "semester", "attendance", "final_marks", "performance_category"]
    st.dataframe(df.nlargest(10, "final_marks")[cols], hide_index=True)

    st.download_button("⬇️ Download filtered data (CSV)", to_csv_bytes(df),
                       file_name="filtered_students.csv", mime="text/csv")


# ---------------------------------------------------------------------------
# Page 2: Student Analysis
# ---------------------------------------------------------------------------
def page_student(df):
    header("🔎 Student Analysis", "View a student's full performance by student ID")

    sid = st.text_input("Enter Student ID", value="STU0001", placeholder="e.g. STU0123").strip().upper()
    match = df[df["student_id"] == sid]

    with st.expander("View the list of valid student IDs"):
        st.dataframe(df[["student_id", "student_name", "department", "semester"]], hide_index=True)

    if match.empty:
        st.warning(f"No student found with ID '{sid}'. Example format: {df['student_id'].iloc[0]}")
        return

    s = match.iloc[0]
    st.subheader(f"{s['student_name']}  ({s['student_id']})")
    st.caption(f"{s['department']} | Semester {int(s['semester'])} | {s['gender']} | Age {int(s['age'])}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final Marks", f"{s['final_marks']:.1f}")
    c2.metric("Attendance", f"{s['attendance']:.1f}%")
    c3.metric("Study Hours / day", f"{s['study_hours']:.1f}")
    c4.metric("Sleep Hours", f"{s['sleep_hours']:.1f}")

    st.markdown(
        "**Performance Category:** " + badge(s["performance_category"], CATEGORY_COLORS[s["performance_category"]])
        + "&nbsp;&nbsp; **Risk Level:** " + badge(s["risk_level"], RISK_COLORS[s["risk_level"]]),
        unsafe_allow_html=True,
    )
    st.write("")
    st.write("Attendance")
    st.progress(float(min(max(s["attendance"] / 100, 0), 1)))

    dept_df = df[df["department"] == s["department"]]
    rank_pct = (dept_df["final_marks"] < s["final_marks"]).mean() * 100
    st.write(f"This student ranks higher than **{rank_pct:.0f}%** of students in the department.")

    metrics = ["previous_marks", "assignment_score", "internal_marks", "final_marks"]
    compare = pd.DataFrame({
        "Student": [s[m] for m in metrics],
        "Department average": [dept_df[m].mean() for m in metrics],
    }, index=["Previous", "Assignment", "Internal", "Final"])
    fig, ax = plt.subplots(figsize=(8, 4))
    compare.plot(kind="bar", ax=ax, color=["#3a7bd5", "#b0b8c8"], rot=0)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 100)
    ax.set_title("Student vs Department Average")
    show(fig)

    st.info(f"**Risk indicators:** {s['risk_reasons']}  (score = {int(s['risk_score'])})")
    st.caption("These are academic support indicators, not predictions about a student's future.")


# ---------------------------------------------------------------------------
# Page 3: Department Analysis
# ---------------------------------------------------------------------------
def page_department(df):
    header("🏫 Department & Semester Analysis", "Compare performance across departments and semesters")

    def summarize(col):
        return df.groupby(col).agg(
            students=("student_id", "count"),
            avg_marks=("final_marks", "mean"),
            avg_attendance=("attendance", "mean"),
            avg_study_hours=("study_hours", "mean"),
            pass_percent=("final_marks", lambda s: (s >= PASS_MARK).mean() * 100),
        ).round(2)

    tab1, tab2, tab3 = st.tabs(["Department-wise", "Semester-wise", "Heatmap & Categories"])

    with tab1:
        dept = summarize("department")
        st.dataframe(dept)
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4))
            order = dept["avg_marks"].sort_values(ascending=False).index
            sns.barplot(x=dept.loc[order].index, y=dept.loc[order, "avg_marks"], hue=dept.loc[order].index,
                        palette="viridis", legend=False, ax=ax)
            for cont in ax.containers:
                ax.bar_label(cont, fmt="%.1f", padding=2)
            ax.set_xlabel("Department")
            ax.set_ylabel("Average Final Marks")
            ax.set_title("Average marks by department")
            show(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.boxplot(data=df, x="department", y="final_marks", hue="department", palette="Set2",
                        legend=False, ax=ax)
            ax.set_xlabel("Department")
            ax.set_ylabel("Final Marks")
            ax.set_title("Marks spread by department")
            show(fig)

    with tab2:
        sem = summarize("semester")
        st.dataframe(sem)
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(sem.index, sem["avg_marks"], marker="o", color="#3a7bd5")
            ax.set_xlabel("Semester")
            ax.set_ylabel("Average Marks")
            ax.set_title("Average marks by semester")
            show(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(sem.index.astype(str), sem["pass_percent"], color="#2ca02c")
            ax.set_xlabel("Semester")
            ax.set_ylabel("Pass %")
            ax.set_ylim(0, 105)
            ax.set_title("Pass percentage by semester")
            show(fig)

    with tab3:
        pivot = df.pivot_table(index="department", columns="semester", values="final_marks", aggfunc="mean")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax)
        ax.set_title("Average marks: Department x Semester")
        show(fig)

        cat = pd.crosstab(df["department"], df["performance_category"], normalize="index") * 100
        cat = cat.reindex(columns=[c for c in CATEGORY_ORDER if c in cat.columns])
        fig, ax = plt.subplots(figsize=(8, 4.5))
        cat.plot(kind="bar", stacked=True, ax=ax, color=[CATEGORY_COLORS[c] for c in cat.columns], rot=0)
        ax.set_ylabel("% of students")
        ax.set_title("Performance categories by department")
        ax.legend(title="Category", bbox_to_anchor=(1.02, 1), loc="upper left")
        show(fig)


# ---------------------------------------------------------------------------
# Page 4: Prediction
# ---------------------------------------------------------------------------
def page_prediction():
    header("🤖 Marks Prediction", "Enter student details to estimate final marks")

    if not model_exists():
        st.error("Trained model not found. Run `python main.py` (or `python -m src.model_training`) in the terminal.")
        return

    model, info = get_model()

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            department = st.selectbox("Department", info["departments"])
            semester = st.selectbox("Semester", [1, 2, 3, 4, 5, 6], index=3)
            age = st.number_input("Age", min_value=16, max_value=40, value=20)
        with c2:
            study_hours = st.slider("Study hours per day", 0.0, 12.0, 3.5, 0.5)
            attendance = st.slider("Attendance (%)", 0.0, 100.0, 75.0, 1.0)
            sleep_hours = st.slider("Sleep hours per day", 3.0, 12.0, 7.0, 0.5)
            internet_access = st.selectbox("Internet access", ["Yes", "No"])
        with c3:
            assignment_score = st.slider("Assignment score (0-100)", 0.0, 100.0, 55.0, 1.0)
            internal_marks = st.slider("Internal marks (0-100)", 0.0, 100.0, 60.0, 1.0)
            previous_marks = st.slider("Previous marks (0-100)", 0.0, 100.0, 62.0, 1.0)
        submitted = st.form_submit_button("Predict Marks", type="primary")

    if submitted:
        student = {
            "gender": gender, "age": int(age), "department": department, "semester": int(semester),
            "study_hours": float(study_hours), "attendance": float(attendance),
            "assignment_score": float(assignment_score), "internal_marks": float(internal_marks),
            "previous_marks": float(previous_marks), "sleep_hours": float(sleep_hours),
            "internet_access": internet_access,
        }
        try:
            result = predict_marks(student, model=model, info=info)
        except ValueError as err:
            st.error(str(err))
            return
        c1, c2, c3 = st.columns(3)
        c1.metric("Estimated Final Marks", f"{result['predicted_marks']}")
        c2.metric("Likely Range", f"{result['lower']} - {result['upper']}")
        c3.metric("Predicted Category", result["category"])
        st.progress(float(result["predicted_marks"] / 100))
        st.caption(f"Model: {result['model']} | Range = prediction ± RMSE ({result['rmse']:.2f})")

    st.subheader("⚠️ Model Limitations")
    for line in MODEL_LIMITATIONS:
        st.warning(line)

    m = info["metrics"]
    st.subheader("Model Performance (test data)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Model", info["best_model"])
    c2.metric("R² Score", f"{m['R2']:.3f}")
    c3.metric("MAE", f"{m['MAE']:.2f}")
    c4.metric("RMSE", f"{m['RMSE']:.2f}")

    comparison_path = REPORT_DIR / "model_comparison.csv"
    if comparison_path.exists():
        with st.expander("Compare all models"):
            st.dataframe(pd.read_csv(comparison_path), hide_index=True)
    fi_path = CHART_DIR / "09_feature_importance.png"
    if fi_path.exists():
        with st.expander("Which factors are most important?"):
            st.image(str(fi_path))


# ---------------------------------------------------------------------------
# Page 5: Risk Analysis
# ---------------------------------------------------------------------------
def page_risk(df):
    header("🚨 Academic Risk Analysis", "Rule-based support indicators (transparent criteria)")
    st.info(RISK_DISCLAIMER)

    counts = df["risk_level"].value_counts().reindex(RISK_ORDER).fillna(0).astype(int)
    c1, c2, c3 = st.columns(3)
    c1.metric("🔴 High Risk", int(counts["High Risk"]))
    c2.metric("🟠 Medium Risk", int(counts["Medium Risk"]))
    c3.metric("🟢 Low Risk", int(counts["Low Risk"]))

    left, right = st.columns([1, 1])
    with left:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90,
               colors=[RISK_COLORS[r] for r in counts.index])
        ax.set_title("Risk level distribution")
        show(fig)
    with right:
        with st.expander("Risk rules (how risk levels are determined)", expanded=True):
            st.dataframe(RULE_TABLE, hide_index=True)
            st.write("**0-1 points:** Low | **2-3 points:** Medium | **4+ points:** High")

    st.subheader("Student list")
    level = st.selectbox("Select risk level", ["All", "High Risk", "Medium Risk", "Low Risk"], index=1)
    min_score = st.slider("Minimum risk score", 0, int(df["risk_score"].max()), 0)
    view = df if level == "All" else df[df["risk_level"] == level]
    view = view[view["risk_score"] >= min_score].sort_values("risk_score", ascending=False)

    cols = ["student_id", "student_name", "department", "semester", "attendance",
            "internal_marks", "final_marks", "risk_score", "risk_level", "risk_reasons"]
    st.write(f"Showing **{len(view)}** students")
    st.dataframe(view[cols], hide_index=True)

    st.subheader("⬇️ Downloadable reports")
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("Current view (CSV)", to_csv_bytes(view[cols]), "risk_current_view.csv", "text/csv")
    for col, lvl in zip([d2, d3, d4], RISK_ORDER[::-1]):
        sub = df[df["risk_level"] == lvl].sort_values("risk_score", ascending=False)[cols]
        col.download_button(f"{lvl} (CSV)", to_csv_bytes(sub), f"{lvl.lower().replace(' ', '_')}_students.csv", "text/csv")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if not CLEAN_DATA_PATH.exists():
        st.error("Cleaned data not found. Run `python main.py` in the terminal first.")
        st.stop()

    data = load_data()

    st.sidebar.title("🎓 Student Performance")
    page = st.sidebar.radio("Select a page", ["Overview", "Student Analysis", "Department Analysis",
                                           "Prediction", "Risk Analysis"])

    st.sidebar.markdown("---")
    st.sidebar.subheader("Filters")
    departments = st.sidebar.multiselect("Department", sorted(data["department"].unique()),
                                         default=sorted(data["department"].unique()))
    semesters = st.sidebar.multiselect("Semester", sorted(data["semester"].unique()),
                                       default=sorted(data["semester"].unique()))
    genders = st.sidebar.multiselect("Gender", sorted(data["gender"].unique()),
                                     default=sorted(data["gender"].unique()))
    st.sidebar.markdown("---")
    st.sidebar.caption("Synthetic dataset | BCA Final Year Project")

    filtered = data[data["department"].isin(departments) & data["semester"].isin(semesters)
                    & data["gender"].isin(genders)]

    # Student search and prediction do not need filters.
    if page == "Student Analysis":
        page_student(data)
    elif page == "Prediction":
        page_prediction()
    elif filtered.empty:
        st.warning("No students match the selected filters. Adjust the filters in the sidebar.")
    elif page == "Overview":
        page_overview(filtered)
    elif page == "Department Analysis":
        page_department(filtered)
    elif page == "Risk Analysis":
        page_risk(filtered)


main()
