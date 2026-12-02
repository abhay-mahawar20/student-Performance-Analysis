# 🎤 Viva Questions and Answers

*(Answers simple Hinglish mein, apne shabdon mein bolna better rehta hai.)*

## A. Project Basics

**Q1. Aapka project kya hai?**
Ye ek Student Performance Analysis System hai. Ye students ke data (attendance, study hours, marks) ko analyse karta hai, final marks predict karta hai aur at-risk students ko flag karta hai. Dashboard Streamlit mein bana hai.

**Q2. Is project ki zaroorat kyun hai?**
Teachers ko manually pata lagana mushkil hota hai ki kis student ko support chahiye. Ye system data se jaldi pattern dikhata hai taaki samay par madad mil sake.

**Q3. Aapne synthetic data kyun use kiya?**
Real student data sensitive hota hai (privacy). Synthetic data se hum bina privacy risk ke poora system bana aur test kar sakte hain. Limitation ye hai ki results real duniya par generalize nahi hote.

**Q4. Dataset mein kitne records aur columns hain?**
800 unique students + 25 duplicates = 825 raw rows, 14 columns. Cleaning ke baad 791 rows.

## B. Data Cleaning

**Q5. Missing values kaise handle kiye?**
Numeric columns mein **median**, categorical mein **mode**. Target (`final_marks`) missing hone par row delete ki.

**Q6. Median kyun, mean kyun nahi?**
Mean outliers se prabhavit hota hai, median nahi. Isliye skewed ya outlier wale data mein median safe hai.

**Q7. Target ko impute kyun nahi kiya?**
Target ko guess karke bharenge to model nakli answers seekhega. Isliye us row ko hata dena behtar hai.

**Q8. IQR method kya hai?**
IQR = Q3 − Q1. Lower fence = Q1 − 1.5×IQR, upper fence = Q3 + 1.5×IQR. Inke bahar ki values outliers hain.

**Q9. Outliers ko delete kyun nahi kiya?**
Study hours aur sleep hours ko fence par **cap** kiya. Marks aur attendance mein low values asli at-risk students ho sakte hain, unhe chhupana galat hota.

**Q10. Encoding kya hoti hai?**
ML models numbers samajhte hain, text nahi. Isliye Male/Female ko 0/1 aur department ko one-hot columns mein badalte hain.

## C. EDA aur Visualization

**Q11. Correlation kya batata hai?**
Do variables ka linear relation (−1 se +1). Hamare data mein internal marks aur final marks ka correlation ~0.74 hai.

**Q12. Kya correlation ka matlab causation hai?**
Nahi. Sirf saath badhne ka relation dikhata hai, kaaran nahi.

**Q13. Box plot kya dikhata hai?**
Median, quartiles aur outliers. Box = Q1 se Q3, line = median, dots = outliers.

## D. Machine Learning

**Q14. Ye regression hai ya classification?**
Regression, kyunki hum continuous value (marks) predict kar rahe hain.

**Q15. Aapne kaun se models use kiye?**
Linear Regression, Decision Tree, Random Forest, Gradient Boosting.

**Q16. Data leakage kya hai aur aapne kaise roka?**
Jab model ko aisi information mil jaye jo prediction ke waqt available nahi hoti. Maine `final_marks` aur usse bane columns (performance_category, result, marks_improvement) features se bahar rakhe. Preprocessing ko Pipeline ke andar rakha taaki test data ki information leak na ho.

**Q17. Best model kaun sa tha aur kyun?**
Linear Regression (R² ≈ 0.64, RMSE ≈ 5.5). Kyunki synthetic data mostly linear relationships se bana hai. Real data par Random Forest / Gradient Boosting behtar ho sakte hain.

**Q18. Best model cross-validation se kyun chuna?**
Agar test set se chunte to test set indirectly model selection mein use ho jata. CV se test set "unseen" rehta hai.

**Q19. MAE, RMSE aur R² mein kya difference hai?**
MAE = average absolute error. RMSE = square error ka root, bade errors ko zyada penalty. R² = model ne variation ka kitna hissa samjha.

**Q20. Overfitting kya hai? Aapke project mein dikha?**
Jab model training data par bahut achha, test par kamzor ho. Random Forest/Gradient Boosting ka train R² (~0.85) test R² (~0.60) se kaafi zyada tha, matlab thoda overfitting.

**Q21. Train-test split kyun?**
Model ko unseen data par test karne ke liye, taaki pata chale wo naye students par kitna achha chalega.

**Q22. Feature importance kaise nikala?**
Permutation importance: ek feature ke values shuffle karke dekha ki R² kitna girta hai. Zyada girna = zyada important.

**Q23. StandardScaler kyun?**
Features ko same scale par laane ke liye (mean 0, std 1). Linear models ke liye zaroori hai.

**Q24. Model ko save kaise kiya?**
`joblib.dump(pipeline, "models/best_model.pkl")`, aur load karne ke liye `joblib.load()`.

**Q25. Model ki limitations?**
Synthetic data, sirf available features, ±5.5 marks ka typical error, real factors (motivation, health) shamil nahi.

## E. Risk Detection

**Q26. Risk detection kaise kaam karta hai?**
Rule-based points system: attendance < 60% (2 pts), final marks < 40 (3 pts), internal marks < 40 (2 pts), etc. 0-1 = Low, 2-3 = Medium, 4+ = High.

**Q27. ML ki jagah rules kyun?**
Rules transparent hote hain. Teacher ko exactly pata hota hai ki student kyun flag hua. Sensitive decisions mein explainability zaroori hai.

**Q28. Kya High Risk matlab student fail hoga?**
Nahi. Ye sirf **academic support indicator** hai, future ki prediction nahi. Iska maqsad madad dena hai.

## F. Dashboard aur Tools

**Q29. Streamlit kya hai?**
Python library jisse bina HTML/CSS/JS ke web dashboard ban jata hai.

**Q30. `@st.cache_data` kya karta hai?**
Function ka result yaad rakhta hai, taaki har interaction par data dobara load na ho.

**Q31. Pandas aur NumPy mein kya fark hai?**
NumPy fast numerical arrays ke liye, Pandas table (DataFrame) data ke liye, NumPy ke upar bana hai.

**Q32. Virtual environment kyun?**
Har project ki libraries alag rakhne ke liye, taaki version conflict na ho.

## G. Advanced / Tricky

**Q33. Real data par ye project kaise use karenge?**
Anonymised data, permission ke saath; same pipeline chalayenge, features adjust karenge, models retrain aur validate karenge.

**Q34. Bias ki problem?**
Data mein bias ho to model mein bhi aayega. Isliye gender jaise sensitive columns ke effects check karne chahiye aur risk labels ka use sirf support ke liye hona chahiye.

**Q35. Aage kya improve karoge?**
Real data, hyperparameter tuning, SHAP explanations, database, login system, cloud deployment.

**Q36. Is project mein sabse mushkil kya tha?**
(Apna anubhav batao, jaise: data leakage se bachna, ya pipeline structure samajhna, ya dashboard pages organize karna.)
