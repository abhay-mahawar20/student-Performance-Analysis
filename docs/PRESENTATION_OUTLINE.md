# 🖥️ BCA Final Year Project: Presentation Outline

**Total:** 16 slides | **Time:** ~12-15 minutes + 5 minutes demo/Q&A

| # | Slide | Content | Visual |
|---|---|---|---|
| 1 | **Title** | Student Performance Analysis System using Python & Machine Learning. Naam, roll no, guide, college, year | Project logo / dashboard screenshot |
| 2 | **Agenda** | Problem → Solution → Data → Analysis → ML → Risk → Dashboard → Results → Future | Simple list |
| 3 | **Problem Statement** | Students ka data hai par support ki zaroorat wale students der se pata chalte hain | Icon / short stat |
| 4 | **Objectives** | 6 objectives (README se) | Numbered list |
| 5 | **Technology Stack** | Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Streamlit, VS Code | Logos |
| 6 | **System Architecture** | Data Generation → Cleaning → EDA → Visualization → ML → Risk → Dashboard | Flow diagram |
| 7 | **Dataset** | 825 raw rows, 14 columns, **synthetic**; kyun synthetic (privacy) | Column table |
| 8 | **Data Cleaning** | Missing values, 25 duplicates, incorrect values, IQR outliers, 825 → 791 rows | `00_outliers_before_after.png` |
| 9 | **EDA Findings** | Avg marks 54.5, pass 93%, correlations (internal 0.74, previous 0.71, study 0.28, attendance 0.20) | `04_correlation_heatmap.png` |
| 10 | **Visualizations** | Department chart, attendance regression, performance categories | 2-3 charts |
| 11 | **ML Methodology** | Train/test split, Pipeline, 4 models, data leakage prevention, cross-validation | Pipeline diagram |
| 12 | **ML Results** | Comparison table (R², MAE, RMSE), best = Linear Regression | `11_model_comparison.png`, `12_actual_vs_predicted.png` |
| 13 | **Risk Detection** | Points rules, Low/Medium/High, disclaimer (support indicator, not prediction) | Rules table + pie chart |
| 14 | **Live Demo** | Dashboard: Overview → Student search → Prediction → Risk download | Live / screen recording |
| 15 | **Limitations & Ethics** | Synthetic data, estimate only, privacy, bias, correlation ≠ causation | Bullet points |
| 16 | **Future Scope & Thank You** | Real data, tuning, SHAP, database, login, cloud deploy; Q&A | GitHub link / QR |

## Demo Script (3-4 minute)

1. `streamlit run app.py` (pehle se chalta hua rakho).
2. **Overview:** metrics aur filters dikhao (department = BCA).
3. **Student Analysis:** `STU0001` search karo, comparison chart dikhao.
4. **Prediction:** study hours badha ke dobara predict karo, "limitations" dikhao.
5. **Risk Analysis:** High Risk chuno, CSV download karo.

## Tips

- Demo ka backup: screen recording ya screenshots rakho (internet / laptop problem ke liye).
- Har chart ke baad ek line bolo: "Isse pata chalta hai ki..."
- Hamesha clearly bolo: **"Ye data synthetic hai."**
- Viva ke liye `docs/VIVA_QA.md` revise karo.
