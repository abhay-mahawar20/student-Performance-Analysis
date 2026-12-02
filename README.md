# 🎓 Student Performance Analysis System

> **BCA Final Year Project** | Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Streamlit
>
> ⚠️ **Important:** Is project ka poora dataset **SYNTHETIC (computer-generated)** hai. Isme koi real student ka data nahi hai. Saare results is nakli data ke hain, real-world ke nahi.

---
**live link**
https://student-performance-analysis-gxjhbzzhnovxk58czqjp2h.streamlit.app/

## 1. Project Introduction

Ye ek end-to-end **data analytics + machine learning** system hai jo students ki academic performance ko analyse karta hai. Isme data generation se lekar cleaning, EDA, visualization, ML prediction, rule-based risk detection aur interactive Streamlit dashboard tak sab kuch hai.

## 2. Problem Statement

Colleges ke paas attendance, internal marks, assignments jaisa bahut data hota hai, lekin usse samajh kar **kaun se students ko support chahiye** ye pata lagana manual aur der se hota hai. Ye project data ke through:

- performance patterns dhundta hai,
- final marks ka estimate deta hai,
- aur academic support ki zaroorat wale students ko samay par flag karta hai.

## 3. Objectives

1. High-performing aur low-performing students identify karna.
2. Attendance aur study hours ka marks se relationship samajhna.
3. Performance ko affect karne wale important factors dhundna.
4. 4 ML models compare karke best model save karna.
5. Transparent rules se academically at-risk students flag karna.
6. Sab kuch ek interactive dashboard mein dikhana.

## 4. Technologies Used

| Technology | Kaam |
|---|---|
| Python 3.10+ | Main programming language |
| Pandas, NumPy | Data handling, statistics |
| Matplotlib, Seaborn | Charts |
| Scikit-learn | Machine learning |
| Joblib | Model save/load |
| Streamlit | Interactive dashboard |
| openpyxl | Excel export |
| VS Code | Development |

## 5. Dataset Description (Synthetic)

800 unique students + 25 duplicate rows = **825 raw rows**, 14 columns. Cleaning ke baad **791 rows**.

| Column | Type | Meaning |
|---|---|---|
| `student_id` | text | Unique ID (STU0001...) |
| `student_name` | text | Fictional naam |
| `gender` | category | Male / Female |
| `age` | int | Umar (18-22 approx.) |
| `study_hours` | float | Roz ke padhai ke ghante |
| `attendance` | float | Attendance % (0-100) |
| `assignment_score` | float | Assignment score (0-100) |
| `internal_marks` | float | Internal exam marks (0-100) |
| `previous_marks` | float | Pichle semester ke marks (0-100) |
| `sleep_hours` | float | Roz ki neend ke ghante |
| `internet_access` | category | Yes / No |
| `final_marks` | float | **Target:** final marks (0-100) |
| `department` | category | BCA, BBA, B.Com, B.Sc IT, BA |
| `semester` | int | 1 se 6 |

Jaan-boojh kar daali gayi problems (cleaning practice ke liye): ~3% missing values, 25 duplicate rows, impossible values (attendance > 100, negative study hours, age 5/99), aur kuch extreme outliers.

Cleaning ke baad naye columns: `engagement_score`, `sleep_category`, `attendance_band`, `performance_category`, `result`, `marks_improvement`.

## 6. Project Structure

```
Student_Performance_Analysis/
├── dataset/            student_data.csv (raw), student_data_cleaned.csv, student_data_encoded.csv
├── outputs/charts/     13 PNG charts
├── outputs/reports/    EDA, cleaning, risk, model reports (CSV/TXT/XLSX)
├── models/             best_model.pkl, model_info.json
├── src/                generate_dataset, data_cleaning, eda, visualization,
│                       model_training, risk_detection, prediction, config
├── tests/              automated tests
├── docs/               guides, viva Q&A, presentation, GitHub steps
├── app.py              Streamlit dashboard
├── main.py             Poori pipeline ek command mein
├── requirements.txt
└── README.md
```

## 7. Installation

```bash
# 1. Project folder mein jao
cd Student_Performance_Analysis

# 2. Virtual environment banao aur activate karo
python -m venv venv
venv\Scripts\Activate.ps1          # Windows PowerShell
# source venv/bin/activate         # Mac / Linux

# 3. Libraries install karo
pip install -r requirements.txt
```

## 8. How to Run

```bash
python main.py              # data banata hai, clean karta hai, EDA, model, charts, risk reports
streamlit run app.py        # dashboard kholta hai (browser mein http://localhost:8501)
python -m unittest discover tests -v    # tests
```

Alag-alag step chalane ke liye: `python main.py --step clean` (options: generate, clean, eda, train, visualize, risk).

## 9. Screenshots

Dashboard chalane ke baad apne screenshots `screenshots/` folder mein save karo aur yahan add karo:

```markdown
![Overview](screenshots/overview.png)
![Student Analysis](screenshots/student_analysis.png)
![Prediction](screenshots/prediction.png)
![Risk Analysis](screenshots/risk_analysis.png)
```

Generated charts ke examples:

| | |
|---|---|
| ![Marks](outputs/charts/01_marks_distribution.png) | ![Heatmap](outputs/charts/04_correlation_heatmap.png) |
| ![Dept](outputs/charts/05_department_performance.png) | ![Importance](outputs/charts/09_feature_importance.png) |

## 10. Machine Learning Methodology

1. **Target:** `final_marks` (regression problem).
2. **Features (11):** age, semester, study_hours, attendance, assignment_score, internal_marks, previous_marks, sleep_hours, gender, internet_access, department.
3. **Data leakage se bachav:** `final_marks`, `performance_category`, `result`, `marks_improvement` features mein nahi hain (code mein `assert_no_leakage()` check hai).
4. **Preprocessing (Pipeline ke andar):** numeric → `StandardScaler`, categorical → `OneHotEncoder`. Pipeline ki wajah se test data ki information training mein leak nahi hoti.
5. **Split:** 80% train / 20% test (`random_state=42`).
6. **Models:** Linear Regression, Decision Tree, Random Forest, Gradient Boosting.
7. **Selection:** 5-fold cross-validation R² se best model chuna gaya (test set se nahi, taaki test set "unseen" rahe).
8. **Metrics:** MAE, MSE, RMSE, R².
9. **Feature importance:** Permutation importance (test set par).
10. **Save:** `joblib.dump()` se `models/best_model.pkl`.

## 11. Results and Limitations

### Model comparison (test data, synthetic dataset)

| Model | MAE | RMSE | R² | CV R² |
|---|---|---|---|---|
| **Linear Regression** | **4.29** | **5.47** | **0.643** | **0.686** |
| Random Forest | 4.56 | 5.76 | 0.604 | 0.638 |
| Gradient Boosting | 4.60 | 5.71 | 0.610 | 0.632 |
| Decision Tree | 5.21 | 6.52 | 0.494 | 0.501 |

> *Tumhare run mein numbers thode alag ho sakte hain (library versions ke karan).*

**Linear Regression kyun jeeta?** Synthetic data mostly linear relationships se bana hai, isliye simple model sabse achha chala. Real data par complex models (Random Forest / Gradient Boosting) bhi achha kar sakte hain. Tree models ka train R² (0.84-0.86) test R² se kaafi zyada hai = thoda overfitting.

### EDA ke main findings (synthetic data par)

- Average final marks ≈ 54.5, pass percentage ≈ 93%.
- `final_marks` ke saath correlation: internal marks (0.74), previous marks (0.71), assignment (0.71), study hours (0.28), attendance (0.20).
- Risk levels: Low 70%, Medium 19%, High 11%.

### Limitations

- Data synthetic hai: patterns wahi hain jo generator mein daale gaye, real duniya ke nahi. Isliye findings real students par generalize **nahi** hote.
- Prediction sirf estimate hai (±RMSE ≈ 5.5 marks error normal hai).
- Motivation, health, teaching quality jaise factors dataset mein nahi hain.
- Risk detection simple rules par based hai. Ye **academic support indicators** hain, kisi student ke future ki prediction nahi.
- Correlation ≠ causation.

## 12. Future Scope

- Real (anonymised, consent ke saath) college data se train karna.
- Hyperparameter tuning (GridSearchCV), XGBoost / LightGBM.
- Classification model (pass/fail) aur SHAP explanations.
- Login system (teacher / student), database (SQLite / PostgreSQL).
- Email alerts at-risk students ke liye.
- Dashboard ko Streamlit Cloud par deploy karna.

## 13. Ethics & Privacy

Student data sensitive hota hai. Real data use karte waqt permission, anonymisation aur data protection rules follow karo. Risk labels ko kabhi punishment ya labelling ke liye use mat karo, sirf madad ke liye.

## License

Educational use ke liye. Dataset synthetic hai.
"# student-Performance-Analysis" 
