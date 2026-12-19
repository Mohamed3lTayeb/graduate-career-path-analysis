# Graduate Career Path Analysis Using Machine Learning

Bonus Project 3 - Data Mining Course.

## What it does
Analyses graduate outcomes (placement and salary) and predicts results for a
new graduate profile. The application is dataset-independent: upload any
CSV/Excel file and every section adapts without code changes. A bundled
graduates dataset (`data/graduates.csv`, ~9,000 records) is loaded by default.

## Sections
- Dashboard: KPIs and overview
- Data Explorer: dimensions, types, head/tail, descriptive statistics
- Data Cleaning: missing values, duplicates, outliers (IQR / Z-score), quality report
- EDA & Visualization: insights, histogram, bar, box, scatter, pie, correlation heatmap
- Machine Learning: Logistic Regression, Decision Tree, KNN vs ensemble methods
  (Random Forest = bagging, Gradient Boosting / AdaBoost = boosting), comparison
  table, confusion matrix, ROC curve, feature importance
- Live Prediction: enter a graduate profile, get placement probability and expected salary
- Export & Download: cleaned dataset (CSV/Excel), model results, summary report

## Files
- `notebook.ipynb` — analysis on the bundled graduates dataset
- `app.py` — dataset-independent Streamlit application
- `Presentation.pptx` — 10-slide presentation with Arabic speaker notes
- `REPORT.md` — project report

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then open the local URL Streamlit prints (usually http://localhost:8501).
On Windows you can also double-click `run_app.bat` instead of typing the
command (keep the black window open while using the app).

## Methodology notes
- Preprocessing (median/mode imputation, one-hot encoding, StandardScaler) is
  inside an sklearn Pipeline fitted only on training data, preventing leakage.
- ID columns are dropped automatically. Post-outcome columns
  (company_type, job_role, salary) are excluded when predicting placement.
- Salary is modelled on placed graduates only.
- Train/test split 80/20 with random_state=42; stratified for classification.
-