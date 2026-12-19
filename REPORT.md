# Graduate Career Path Analysis Using Machine Learning
### Bonus Project 3 — Data Mining Course

## 1. Problem
Students graduate without knowing which factors actually drive employment and
salary. This project analyses graduate outcomes data to identify those
factors, then builds models that predict (a) placement probability and
(b) expected salary for a new graduate profile.

## 2. Dataset
- Bundled dataset: `data/graduates.csv` (~9,000 graduate records, 20 columns),
  a published student placement & salary dataset.
- Columns include CGPA, branch, college tier, technical skills
  (Python / DSA / ML / Web Dev), coding, communication and aptitude scores,
  internships, projects, backlogs, resume score, placement outcome,
  company type, job role and salary (LPA).
- The application is dataset-independent: any CSV/Excel can be uploaded and
  all sections (exploration, cleaning, EDA, visualization, ML, export) adapt
  automatically without code changes. It was also tested with a second,
  unseen dataset to demonstrate flexibility.

## 3. Data Cleaning
- Missing values: filled with median (numeric) / mode (categorical), or rows
  dropped — user selectable, with justification shown in the app.
- Duplicate records removed.
- Outliers detected with IQR or Z-score (user selectable).
- A data-quality report shows missing counts/percentages per column.

## 4. Exploratory Data Analysis
- Descriptive statistics (mean, median, std, min, max) for numeric and
  categorical columns.
- Placement rate overall and by branch; effect of internships and projects
  on placement; salary distribution for placed graduates.
- Correlation analysis: strongest correlates of placement are skill and
  performance scores rather than branch alone.
- Interactive visualizations: histogram, bar, box, scatter, pie and a
  correlation heatmap, all column-selectable.

## 5. Preprocessing
- ID columns dropped automatically (no predictive value, leakage risk).
- Post-outcome columns (company type, job role, salary) excluded when
  predicting placement to avoid target leakage.
- Median/mode imputation, one-hot encoding for categorical features and
  StandardScaler for numeric features — all inside an sklearn Pipeline
  fitted only on the training set, preventing data leakage.
- Train/test split 80/20, random_state=42, stratified for classification.

## 6. Machine Learning Models
Classification (placed or not): Logistic Regression, Decision Tree, KNN.
Regression (salary): Linear Regression, Decision Tree Regressor.
Ensemble learning: Random Forest (bagging) and Gradient Boosting / AdaBoost
(boosting), compared against the individual models.

Evaluation: Accuracy, Precision, Recall, F1-Score, ROC-AUC and confusion
matrix for classification; MAE, RMSE and R² for regression. Salary is
modelled on placed graduates only, since unplaced graduates have no salary.

## 7. Results & Interpretation
- Ensemble models outperform single models, because averaging/boosting many
  trees reduces variance and captures non-linear interactions between
  skills, internships and academic performance.
- Feature importance (Random Forest) ranks coding/skill scores, internships
  and CGPA among the strongest drivers of placement.
- Exact metric values are produced live in the Machine Learning section and
  can be exported as CSV.

## 8. Application
Streamlit web app with sections: Dashboard, Data Explorer, Data Cleaning,
EDA & Visualization, Machine Learning, Live Prediction, Export & Download.
Live Prediction lets a user enter their own profile and see placement
probability and expected salary, and test how changing one factor
(e.g. adding internships) changes the outcome.

## 9. Limitations & Future Work
- The bundled dataset is not Egyptian; the methodology transfers directly to
  local university data if it becomes available.
- Salary is in LPA (lakhs per annum) as published in the source dataset.
- Future work: automated PDF report, hyperparameter tuning search,
  stacking ensemble, and deployment for students to use before graduation.

## 10. How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 11. Measured Results (bundled dataset, 9,000 records)
- Placement rate: 85.6%. Placement with at least one internship: 90.3%,
  versus 77.0% with no internship.
- Classification (target: placed): Logistic Regression accuracy 92.6%
  (ROC-AUC 0.972), AdaBoost 92.1%, Gradient Boosting 91.7%,
  Random Forest 90.7%, KNN 90.2%, Decision Tree 87.1%.
  The linear model slightly wins here because placement in this dataset
  follows a largely additive scoring pattern; ensembles are close behind
  and clearly beat the single Decision Tree.
- Regression (target: salary, placed graduates only): Gradient Boosting R² 0.894,
  Random Forest R² 0.894, Linear Regression R² 0.824,
  Decision Tree R² 0.783. Here ensemble learning clearly improves results,
  because salary depends on non-linear interactions.
- Conclusion: ensemble learning helped most where relationships are
  non-linear (salary), and remained competitive for placement.
