# 📘 Hinglish Guide: Project ko Samjho aur Chalao

Ye guide beginner ke liye hai. Pehle chalao, phir samjho.

---

## Phase 1: VS Code Setup

1. **Python install:** python.org se Python 3.10+ download karo. Installer mein **"Add Python to PATH"** tick karna zaroori hai.
2. **VS Code install:** code.visualstudio.com
3. VS Code extensions: **Python** aur **Pylance** (Microsoft).
4. Terminal kholo: `Ctrl + ~` aur check karo:
   ```
   python --version
   ```
   Expected: `Python 3.10.x` ya upar.
5. VS Code mein **File → Open Folder → Student_Performance_Analysis**.
6. Virtual environment (project ke liye alag "dabba"):
   ```
   python -m venv venv
   venv\Scripts\Activate.ps1        (Windows PowerShell)
   source venv/bin/activate         (Mac / Linux)
   ```
   Expected: terminal ke aage `(venv)` dikhega.
   - PowerShell error "running scripts is disabled" aaye to chalao:
     `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`
7. `Ctrl + Shift + P` → **Python: Select Interpreter** → `venv` wala chuno.
8. Libraries install:
   ```
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   Expected: aakhir mein `Successfully installed ...` (2-5 minute).

## Poora project chalao (sabse aasan tareeka)

```
python main.py
```

Ye sab kuch karega: dataset → cleaning → EDA → ML training → 10+ charts → risk reports.
Expected: aakhir mein `Done! Total time: ... seconds` aur `Ab dashboard chalao: streamlit run app.py`.

Phir dashboard:

```
streamlit run app.py
```

Browser automatically khulega (`http://localhost:8501`). Band karne ke liye terminal mein `Ctrl + C`.

---

## Phase-wise: Har file kya karti hai

### Phase 2: Dataset Creation → `src/generate_dataset.py`
```
python -m src.generate_dataset
```
- `numpy.random.default_rng(seed)`: random numbers banata hai. **seed** same rakhne se har baar same data banta hai (reproducible).
- `rng.normal(mean, std, size)`: bell-curve (normal distribution) wale numbers.
- `np.clip(values, low, high)`: values ko range ke andar rakhta hai (jaise attendance 100 se zyada nahi).
- Relationships: final_marks ek formula se bana hai jisme previous marks, internal marks, study hours, attendance, sleep (7.5h ideal) aur thoda random noise hai.
- Phir jaan-boojh kar missing values, duplicates, galat values daali gayi hain.
- Output: `dataset/student_data.csv` (825 rows).

### Phase 3: Data Cleaning → `src/data_cleaning.py`
```
python -m src.data_cleaning
```
| Step | Function | Kya hota hai |
|---|---|---|
| Type conversion | `convert_data_types` | `pd.to_numeric(errors="coerce")` text ko number banata hai |
| Missing detection | `missing_value_report` | `df.isna().sum()` har column ke missing gine |
| Duplicates | `df.drop_duplicates()` | Same rows hatata hai |
| Incorrect data | `find_incorrect_values` | VALID_RANGES se bahar ki value dhundta hai |
| Missing treatment | `fillna(median / mode)` | Numbers ko **median**, text ko **mode** se bharta hai |
| Outliers | `iqr_outlier_report` | IQR rule: `Q1 - 1.5×IQR` se neeche ya `Q3 + 1.5×IQR` se upar = outlier |
| Features | `engineer_features` | Naye columns (engagement_score etc.) |
| Encoding | `encode_categorical` | Text ko numbers (Male=1, Yes=1, one-hot department) |
| Validation | `validate_data` | Final checks, fail hua to error |

**Median kyun?** Mean outliers se bigad jata hai, median nahi.
**final_marks missing wali rows delete kyun?** Target ko guess karke bharna model ko jhootha banata hai.

Output: `dataset/student_data_cleaned.csv`, `outputs/reports/cleaning_report.txt`, `outputs/charts/00_outliers_before_after.png`.

### Phase 4: EDA → `src/eda.py`
```
python -m src.eda
```
- `df.groupby("department").agg(...)`: group-wise average, count, etc.
- `df.corr()`: correlation (-1 se +1). +1 = saath badhte hain, 0 = koi relation nahi.
- Output: `outputs/reports/eda_report.txt` + CSV tables.

### Phase 5: Visualization → `src/visualization.py`
```
python -m src.visualization
```
10 charts `outputs/charts/` mein. Seaborn function ek line mein sundar chart bana deta hai (`sns.histplot`, `sns.regplot`, `sns.heatmap`, `sns.boxplot`).

### Phase 6: Machine Learning → `src/model_training.py`
```
python -m src.model_training
```
- `train_test_split`: data ko train (80%) aur test (20%) mein todta hai. Model ko test data **training mein nahi** dikhate.
- `Pipeline`: preprocessing + model ek saath. Data leakage rokta hai.
- `StandardScaler`: numbers ko same scale par laata hai. `OneHotEncoder`: text categories ko 0/1 columns mein.
- Metrics:
  - **MAE** = average error (marks mein).
  - **RMSE** = bade errors ko zyada penalty.
  - **R²** = model data ka kitna % variation samjha (1 = perfect).
- `cross_val_score(cv=5)`: data 5 hisson mein baant kar 5 baar test, taaki result bharosemand ho.
- `joblib.dump(model, path)`: trained model file mein save.

### Phase 7: Risk Detection → `src/risk_detection.py`
```
python -m src.risk_detection
```
Points system (attendance, final marks, internal marks). 0-1 = Low, 2-3 = Medium, 4+ = High. Har student ke saath **reason** bhi dikhta hai (transparent).

### Phase 8: Dashboard → `app.py`
```
streamlit run app.py
```
5 pages: Overview, Student Analysis, Department Analysis, Prediction, Risk Analysis. Sidebar mein filters (department, semester, gender). `@st.cache_data` data ko ek baar load karke yaad rakhta hai (fast).

### Phase 9: Testing
```
python -m unittest discover tests -v
```
Expected: `Ran 18 tests ... OK`.

### Phase 10: Documentation, GitHub, Presentation
`README.md`, `docs/GITHUB_UPLOAD.md`, `docs/PRESENTATION_OUTLINE.md`, `docs/VIVA_QA.md`, `docs/RESUME_DESCRIPTION.md`.

---

## Common Errors aur Solution

| Error | Matlab | Solution |
|---|---|---|
| `'python' is not recognized` | Python PATH mein nahi | Python dobara install karo, "Add to PATH" tick karo; VS Code restart |
| `ModuleNotFoundError: No module named 'pandas'` | Libraries install nahi / venv active nahi | `(venv)` check karo, phir `pip install -r requirements.txt` |
| `ModuleNotFoundError: No module named 'src'` | Galat folder se chalaya | Terminal project root mein ho; `python main.py` ya `python -m src.xyz` use karo (`python src/xyz.py` nahi) |
| `FileNotFoundError: ... student_data_cleaned.csv` | Pipeline nahi chali | Pehle `python main.py` |
| `streamlit : not recognized` | venv active nahi | `venv` activate karo; ya `python -m streamlit run app.py` |
| Dashboard mein "Trained model nahi mila" | Model train nahi hua | `python main.py --step train` |
| Model load warning / error (version mismatch) | Dusre scikit-learn version mein save hua model | `python main.py --step train` se model apne system par dobara banao |
| MatplotlibDeprecationWarning | Library version warning | Ignore karo, kaam par asar nahi |
| Port already in use | Streamlit pehle se chal raha | `streamlit run app.py --server.port 8502` |

Koi error aaye to **poora error text ya screenshot** share karo, hum step by step fix karenge.
