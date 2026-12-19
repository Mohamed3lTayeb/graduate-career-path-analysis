"""Train the final models on the project dataset and save them with joblib.
The Streamlit app loads these saved models for live prediction."""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def build_preprocessor(X):
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = X.select_dtypes(exclude=np.number).columns.tolist()
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), num),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])

df = pd.read_csv("data/graduates.csv")
drop = ["student_id", "placed", "company_type", "job_role", "salary_lpa"]
X = df.drop(columns=drop)
placement_model = Pipeline([("prep", build_preprocessor(X)),
                            ("model", RandomForestClassifier(n_estimators=200, random_state=42))])
placement_model.fit(X, df["placed"])

placed = df[df.placed == 1]
salary_model = Pipeline([("prep", build_preprocessor(X)),
                         ("model", GradientBoostingRegressor(random_state=42))])
salary_model.fit(placed.drop(columns=drop), placed["salary_lpa"])

os.makedirs("models", exist_ok=True)
joblib.dump(placement_model, "models/placement_model.joblib")
joblib.dump(salary_model, "models/salary_model.joblib")
print("Saved models/placement_model.joblib and models/salary_model.joblib")
