"""
Graduate Career Path Analysis Using Machine Learning
Bonus Project 3 - Data Mining Course

A dynamic, dataset-independent Streamlit application:
- Upload any CSV/Excel dataset (or use the bundled graduates dataset)
- Data exploration, cleaning, EDA, visualization
- Preprocessing, ML models, ensemble learning, model comparison
- Live prediction for a new graduate profile
- Export cleaned data and results
"""
import io
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
pio.templates["burgundy"] = pio.templates["plotly_dark"]
pio.templates["burgundy"].layout.paper_bgcolor = "rgba(0,0,0,0)"
pio.templates["burgundy"].layout.plot_bgcolor = "rgba(255,255,255,0.03)"
pio.templates["burgundy"].layout.font.color = "#F7EDE2"
pio.templates["burgundy"].layout.colorway = [
    "#a34a54", "#F7EDE2", "#722F37", "#d9b8a3", "#c98a8a", "#4a1e23"]
px.defaults.template = "burgundy"
import streamlit as st
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              GradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

st.set_page_config(page_title="Graduate Career Path Analysis", layout="wide")

# Dark glass theme (burgundy identity, frosted glass cards)
st.markdown("""
<style>
.stApp {
    background: radial-gradient(1200px 600px at 20% -10%, #722F37 0%, transparent 60%),
                radial-gradient(1000px 500px at 110% 10%, #2a0d12 0%, transparent 55%),
                linear-gradient(160deg, #0d0d0d 0%, #1a0b0e 55%, #0d0d0d 100%);
    color: #F7EDE2;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #722F37 0%, #3d161c 45%, #141414 100%);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border-right: 1px solid rgba(255,255,255,0.08);
}
[data-testid="stMetric"], [data-testid="stDataFrame"],
div[data-testid="stExpander"], .stAlert {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 16px;
    padding: 12px 16px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.35);
}
h1, h2, h3 { color: #ffffff; letter-spacing: 0.3px; }
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(135deg, #722F37, #4a1e23);
    color: #fff; border: none; border-radius: 12px;
    padding: 0.55rem 1.4rem; font-weight: 600;
    box-shadow: 0 6px 20px rgba(114,47,55,0.5);
    transition: transform .15s ease, box-shadow .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 26px rgba(114,47,55,0.65);
    color: #fff;
}
[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 12px !important;
    backdrop-filter: blur(10px);
}
[data-testid="stAlert"] {
    background: rgba(114,47,55,0.35) !important;
    border: 1px solid rgba(247,237,226,0.3) !important;
    color: #F7EDE2 !important;
}
[data-testid="stSidebar"] * { color: #F7EDE2 !important; }
[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: rgba(247,237,226,0.14) !important;
}
[data-testid="stFileUploader"] section {
    background: rgba(255,255,255,0.04);
    border: 1px dashed rgba(247,237,226,0.45);
    border-radius: 16px;
    backdrop-filter: blur(10px);
}

</style>
""", unsafe_allow_html=True)
DEFAULT_DATA = os.path.join(os.path.dirname(__file__), "data", "graduates.csv")


# ---------------------------------------------------------------- helpers
@st.cache_data
def load_default():
    return pd.read_csv(DEFAULT_DATA)


def load_uploaded(uploaded):
    if uploaded.name.lower().endswith(".csv"):
        return pd.read_csv(uploaded)
    return pd.read_excel(uploaded)


def numeric_cols(df):
    return df.select_dtypes(include=np.number).columns.tolist()


def categorical_cols(df):
    # Exclude ID-like / very high-cardinality text columns: charting them
    # (e.g. a pie with 9,000 slices) freezes the browser.
    return [c for c in df.select_dtypes(exclude=np.number).columns
            if not c.lower().endswith("_id") and df[c].nunique() <= 50]


def clean_dataframe(df, missing_strategy, drop_duplicates, outlier_method):
    """Apply user-selected cleaning operations and return (df, report_lines)."""
    report = []
    out = df.copy()
    before = len(out)

    if drop_duplicates:
        dupes = out.duplicated().sum()
        out = out.drop_duplicates()
        report.append(f"Removed {dupes} duplicate rows.")

    missing_before = int(out.isna().sum().sum())
    if missing_before:
        if missing_strategy == "Drop rows with missing values":
            out = out.dropna()
            report.append(f"Dropped rows containing {missing_before} missing values.")
        elif missing_strategy == "Fill numeric with median, categorical with mode":
            for col in out.columns:
                if out[col].isna().any():
                    if pd.api.types.is_numeric_dtype(out[col]):
                        out[col] = out[col].fillna(out[col].median())
                    else:
                        mode = out[col].mode()
                        out[col] = out[col].fillna(mode.iloc[0] if len(mode) else "Unknown")
            report.append(f"Filled {missing_before} missing values (median / mode).")
        else:
            report.append(f"Kept {missing_before} missing values (handled later by imputer).")
    else:
        report.append("No missing values found.")

    if outlier_method != "None":
        removed = 0
        for col in numeric_cols(out):
            # Skip binary columns (e.g. the placed target): IQR/Z-score
            # would wrongly delete the whole minority class.
            if out[col].nunique() <= 2:
                continue
            s = out[col].dropna()
            if len(s) < 10:
                continue
            if outlier_method == "IQR":
                q1, q3 = s.quantile(0.25), s.quantile(0.75)
                iqr = q3 - q1
                mask = out[col].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr) | out[col].isna()
            else:  # Z-score
                z = (out[col] - s.mean()) / (s.std() or 1)
                mask = (z.abs() <= 3) | out[col].isna()
            removed += int((~mask).sum())
            out = out[mask]
        report.append(f"Outlier removal ({outlier_method}) removed {removed} rows.")

    report.append(f"Rows: {before} -> {len(out)}")
    return out.reset_index(drop=True), report


def build_preprocessor(X):
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = X.select_dtypes(exclude=np.number).columns.tolist()
    transformers = []
    if num:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), num))
    if cat:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), cat))
    return ColumnTransformer(transformers)


def train_models(df, target, problem_type):
    """Train individual + ensemble models, return results dict."""
    data = df.dropna(subset=[target]).copy()
    # Drop obvious ID columns to avoid leakage / useless features
    id_like = [c for c in data.columns
               if c.lower().endswith("_id") or c.lower() == "id"]
    # Post-outcome columns would leak the answer (e.g. company_type/job_role/
    # salary only exist after placement), so exclude them as features.
    leakage = {"placed": ["company_type", "job_role", "salary_lpa"],
               "salary_lpa": ["company_type", "job_role"]}
    drop_cols = [target] + id_like + [c for c in leakage.get(target, [])
                                      if c in data.columns]
    X = data.drop(columns=drop_cols)
    y = data[target]

    if problem_type == "Classification" and y.dtype == object:
        y = y.astype("category").cat.codes

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=y if problem_type == "Classification" and y.nunique() > 1 else None)

    if problem_type == "Classification":
        if y.nunique() < 2:
            raise ValueError(
                "Target has only one class left. Re-apply cleaning without "
                "removing outliers, or choose another target.")
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "KNN": KNeighborsClassifier(),
            "Random Forest (Ensemble - Bagging)": RandomForestClassifier(
                n_estimators=200, random_state=42),
            "Gradient Boosting (Ensemble - Boosting)": GradientBoostingClassifier(
                random_state=42),
            "AdaBoost (Ensemble - Boosting)": AdaBoostClassifier(random_state=42),
        }
    else:
        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
            "Random Forest Regressor (Ensemble - Bagging)": RandomForestRegressor(
                n_estimators=200, random_state=42),
            "Gradient Boosting Regressor (Ensemble - Boosting)":
                GradientBoostingRegressor(random_state=42),
        }

    results, fitted = [], {}
    for name, model in models.items():
        pipe = Pipeline([("prep", build_preprocessor(X)), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        fitted[name] = pipe
        if problem_type == "Classification":
            row = {"Model": name,
                   "Accuracy": accuracy_score(y_test, pred),
                   "Precision": precision_score(y_test, pred, average="weighted", zero_division=0),
                   "Recall": recall_score(y_test, pred, average="weighted", zero_division=0),
                   "F1-Score": f1_score(y_test, pred, average="weighted", zero_division=0)}
            if y.nunique() == 2 and hasattr(pipe, "predict_proba"):
                row["ROC-AUC"] = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
            row["_y_test"], row["_pred"], row["_X_test"] = y_test, pred, X_test
        else:
            row = {"Model": name,
                   "MAE": mean_absolute_error(y_test, pred),
                   "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
                   "R2 Score": r2_score(y_test, pred)}
        results.append(row)
    return results, fitted, X.columns.tolist(), data



def show_dataframe(data, **kwargs):
    """Display a dataframe with burgundy glass styling so values stand out."""
    try:
        styled = data.style.set_properties(**{
            "background-color": "rgba(247, 237, 226, 0.92)",
            "color": "#2a0d12",
            "border-color": "rgba(251, 113, 133, 0.18)",
        }).set_table_styles([
            {"selector": "th", "props": [
                ("background", "linear-gradient(135deg, #722F37, #4a1e23)"),
                ("color", "#ffffff"), ("font-weight", "700"),
                ("border-color", "rgba(251, 113, 133, 0.35)")]},
            {"selector": "td", "props": [
                ("border-color", "rgba(251, 113, 133, 0.15)")]},
        ])
        st.dataframe(styled, **kwargs)
    except Exception:
        st.dataframe(data, **kwargs)


def pretty_label(col):
    """Display name for a column; underlying data name stays unchanged."""
    special = {"cgpa": "CGPA", "dsa_skill": "DSA Skill",
               "ml_skill": "ML Skill", "salary_lpa": "Salary (LPA)",
               "student_id": "Student ID"}
    return special.get(col, col.replace("_", " ").title())

# ---------------------------------------------------------------- sidebar
st.sidebar.title("Graduate Career Path Analysis")
st.sidebar.markdown("Bonus Project 3 - Data Mining")
uploaded = st.sidebar.file_uploader("Upload a dataset (CSV / Excel)", type=["csv", "xlsx", "xls"])
if uploaded is not None:
    df_raw = load_uploaded(uploaded)
    st.sidebar.success(f"Loaded uploaded file: {uploaded.name}")
else:
    df_raw = load_default()
    st.sidebar.info("Using the bundled graduates dataset. Upload any CSV/Excel to analyse your own data.")

section = st.sidebar.radio("Section", [
    "Dashboard", "Data Explorer", "Data Cleaning", "EDA & Visualization",
    "Machine Learning", "Live Prediction", "Export & Download"])

# Cleaning choices live in session state so every section uses cleaned data.
# Reset whenever a different dataset is loaded (upload added/removed).
dataset_key = uploaded.name if uploaded is not None else "bundled"
if st.session_state.get("dataset_key") != dataset_key:
    st.session_state.dataset_key = dataset_key
    st.session_state.cleaned_df = df_raw
    st.session_state.clean_report = ["No cleaning applied yet."]
    st.session_state.pop("ml_results", None)
if "cleaned_df" not in st.session_state:
    st.session_state.cleaned_df = df_raw
    st.session_state.clean_report = ["No cleaning applied yet (raw data)."]
df = st.session_state.cleaned_df

# ---------------------------------------------------------------- sections
if section == "Dashboard":
    st.title("Graduate Career Path Analysis Using Machine Learning")
    st.markdown(
        "This application analyses graduate outcomes to discover which factors "
        "(academic performance, skills, internships, projects) drive employment "
        "and salary, then predicts outcomes for a new graduate profile.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Missing values", int(df.isna().sum().sum()))
    c4.metric("Duplicate rows", int(df.duplicated().sum()))
    if "placed" in df.columns:
        st.metric("Placement rate", f"{df['placed'].mean() * 100:.1f}%")
    if "salary_lpa" in df.columns:
        placed = df[df.get("placed", 1) == 1]
        st.metric("Average salary of placed graduates (LPA)",
                  f"{placed['salary_lpa'].mean():.1f}")
    st.subheader("Preview")
    show_dataframe(df.head(10), use_container_width=True)
    st.markdown(
        "**How to use:** explore the data, clean it, run EDA, train and compare "
        "models (including ensemble methods), then try the live prediction with "
        "your own profile. You can also upload a completely different dataset - "
        "the application adapts without code changes.")

elif section == "Data Explorer":
    st.title("Data Explorer")
    st.write(f"**Dimensions:** {df.shape[0]} rows x {df.shape[1]} columns")
    info = pd.DataFrame({
        "Column": df.columns,
        "Type": [str(t) for t in df.dtypes],
        "Missing": df.isna().sum().values,
        "Unique values": df.nunique().values,
    })
    show_dataframe(info, use_container_width=True)
    st.subheader("First records")
    show_dataframe(df.head(), use_container_width=True)
    st.subheader("Last records")
    show_dataframe(df.tail(), use_container_width=True)
    st.subheader("Descriptive statistics (numeric)")
    show_dataframe(df.describe().T, use_container_width=True)
    st.subheader("Descriptive statistics (categorical)")
    cat = categorical_cols(df)
    if cat:
        show_dataframe(df[cat].describe().T, use_container_width=True)

elif section == "Data Cleaning":
    st.title("Data Cleaning")
    st.markdown("Choose the cleaning operations, then apply them. "
                "Every later section uses the cleaned dataset.")
    missing_strategy = st.selectbox("Missing values strategy", [
        "Fill numeric with median, categorical with mode",
        "Drop rows with missing values",
        "Keep (impute inside the ML pipeline)"])
    drop_dupes = st.checkbox("Remove duplicate records", value=True)
    outlier_method = st.selectbox("Outlier detection", ["None", "IQR", "Z-score"])
    if st.button("Apply cleaning"):
        cleaned, report = clean_dataframe(df_raw, missing_strategy, drop_dupes, outlier_method)
        st.session_state.cleaned_df = cleaned
        st.session_state.clean_report = report
        st.success("Cleaning applied.")
    st.subheader("Cleaning report")
    for line in st.session_state.clean_report:
        st.write("- " + line)
    st.subheader("Data quality summary")
    quality = pd.DataFrame({
        "Column": df.columns,
        "Missing": df.isna().sum().values,
        "Missing %": (df.isna().mean() * 100).round(2).values,
        "Unique": df.nunique().values,
    })
    show_dataframe(quality, use_container_width=True)

elif section == "EDA & Visualization":
    st.title("Exploratory Data Analysis & Visualization")
    num, cat = numeric_cols(df), categorical_cols(df)

    st.subheader("Key insights")
    if "placed" in df.columns:
        rate = df["placed"].mean() * 100
        st.write(f"- Overall placement rate: **{rate:.1f}%**")
        for col in ["internships", "projects"]:
            if col in df.columns:
                hi = df[df[col] >= 1]["placed"].mean() * 100
                lo = df[df[col] == 0]["placed"].mean() * 100
                st.write(f"- Placement rate with {col} >= 1: **{hi:.1f}%** vs none: **{lo:.1f}%**")
        if "branch" in df.columns:
            by_branch = df.groupby("branch")["placed"].mean().sort_values(ascending=False)
            st.write(f"- Highest placement branch: **{by_branch.index[0]}** "
                     f"({by_branch.iloc[0] * 100:.1f}%), lowest: **{by_branch.index[-1]}** "
                     f"({by_branch.iloc[-1] * 100:.1f}%)")

    chart = st.selectbox("Chart type", ["Histogram", "Bar Chart", "Box Plot",
                                        "Scatter Plot", "Pie Chart", "Correlation Heatmap"])
    if chart == "Histogram" and num:
        col = st.selectbox("Numeric column", num, format_func=pretty_label)
        fig = px.histogram(df, x=col, title=f"Distribution of {col}")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download chart (HTML)", fig.to_html().encode(),
                           "chart.html", "text/html")
    elif chart == "Bar Chart" and cat:
        col = st.selectbox("Categorical column", cat, format_func=pretty_label)
        counts = df[col].value_counts().head(15).reset_index()
        counts.columns = [col, "count"]
        fig = px.bar(counts, x=col, y="count", title=f"Count by {col}")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download chart (HTML)", fig.to_html().encode(),
                           "chart.html", "text/html")
    elif chart == "Box Plot" and num:
        col = st.selectbox("Numeric column", num, format_func=pretty_label)
        group = st.selectbox("Group by (optional)", ["None"] + cat)
        fig = px.box(df, y=col, x=None if group == "None" else group,
                     title=f"{col} by {group}")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download chart (HTML)", fig.to_html().encode(),
                           "chart.html", "text/html")
    elif chart == "Scatter Plot" and len(num) >= 2:
        x = st.selectbox("X axis", num)
        y = st.selectbox("Y axis", num, index=1)
        color = st.selectbox("Colour by (optional)", ["None"] + cat + num)
        fig = px.scatter(df.sample(min(len(df), 2000), random_state=42), x=x, y=y,
                         color=None if color == "None" else color,
                         title=f"{y} vs {x}")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download chart (HTML)", fig.to_html().encode(),
                           "chart.html", "text/html")
    elif chart == "Pie Chart" and cat:
        col = st.selectbox("Categorical column", cat, format_func=pretty_label)
        counts = df[col].value_counts().head(15).reset_index()
        counts.columns = [col, "count"]
        fig = px.pie(counts, names=col, values="count", title=f"Share by {col}")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download chart (HTML)", fig.to_html().encode(),
                           "chart.html", "text/html")
    elif chart == "Correlation Heatmap" and len(num) >= 2:
        corr = df[num].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", title="Correlation heatmap")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download chart (HTML)", fig.to_html().encode(),
                           "chart.html", "text/html")
        if "placed" in corr.columns:
            top = corr["placed"].drop("placed").abs().sort_values(ascending=False).head(5)
            st.write("**Strongest correlations with placement:**")
            show_dataframe(top.rename("|correlation|"), use_container_width=True)

elif section == "Machine Learning":
    st.title("Machine Learning Models")
    st.markdown("Train individual models and ensemble models, then compare them. "
                "Preprocessing (imputation, one-hot encoding, scaling) is inside "
                "the pipeline, so there is no data leakage.")
    target = st.selectbox("Target variable", df.columns.tolist(),
                          index=df.columns.get_loc("placed") if "placed" in df.columns else 0)
    problem = st.radio("Problem type", ["Classification", "Regression"],
                       index=0 if df[target].nunique() <= 10 else 1)
    if st.button("Train & compare models"):
        with st.spinner("Training models..."):
            results, fitted, features, _ = train_models(df, target, problem)
        st.session_state.ml_results = results
        st.session_state.ml_fitted = fitted
        st.session_state.ml_target = target
        st.session_state.ml_problem = problem
        st.session_state.ml_features = features

    if "ml_results" in st.session_state:
        results = st.session_state.ml_results
        table = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")}
                              for r in results])
        st.subheader("Model comparison")
        show_dataframe(table.style.format({c: "{:.4f}" for c in table.columns if c != "Model"}),
                     use_container_width=True)
        metric = "Accuracy" if st.session_state.ml_problem == "Classification" else "R2 Score"
        best = table.loc[table[metric].idxmax(), "Model"]
        st.success(f"Best model by {metric}: **{best}**")
        st.markdown(
            "Ensemble methods (Random Forest = bagging, Gradient Boosting / AdaBoost = "
            "boosting) combine many weak learners, which usually reduces variance and "
            "improves accuracy over a single model - compare their rows above.")

        if st.session_state.ml_problem == "Classification":
            chosen = st.selectbox("Confusion matrix for", [r["Model"] for r in results])
            row = next(r for r in results if r["Model"] == chosen)
            cm = confusion_matrix(row["_y_test"], row["_pred"])
            st.plotly_chart(px.imshow(cm, text_auto=True,
                                      title=f"Confusion matrix - {chosen}"),
                            use_container_width=True)
            pipe = st.session_state.ml_fitted[chosen]
            if hasattr(pipe, "predict_proba") and len(np.unique(row["_y_test"])) == 2:
                fpr, tpr, _ = roc_curve(row["_y_test"],
                                        pipe.predict_proba(row["_X_test"])[:, 1])
                st.plotly_chart(px.line(x=fpr, y=tpr, title=f"ROC curve - {chosen}",
                                        labels={"x": "False Positive Rate",
                                                "y": "True Positive Rate"}),
                                use_container_width=True)

        # Feature importance from Random Forest when available
        rf_name = next((n for n in st.session_state.ml_fitted if "Random Forest" in n), None)
        if rf_name:
            pipe = st.session_state.ml_fitted[rf_name]
            try:
                names = pipe.named_steps["prep"].get_feature_names_out()
                imp = pd.DataFrame({"Feature": names,
                                    "Importance": pipe.named_steps["model"].feature_importances_})
                imp = imp.sort_values("Importance", ascending=False).head(10)
                st.subheader("Top feature importances (Random Forest)")
                st.plotly_chart(px.bar(imp, x="Importance", y="Feature", orientation="h"),
                                use_container_width=True)
            except Exception:
                pass

elif section == "Live Prediction":
    st.title("Live Prediction - Your Graduate Profile")
    if "placed" not in df.columns:
        # Generic live prediction for any uploaded dataset: pick a target,
        # inputs are built from the remaining columns automatically.
        st.markdown("Enter values for a new record and predict the target.")
        target = st.selectbox("Target variable", list(df.columns), format_func=pretty_label,
                              index=len(df.columns) - 1)
        problem = st.radio("Problem type", ["Classification", "Regression"],
                           horizontal=True)
        features = [c for c in df.columns if c != target
                    and not c.lower().endswith("_id")]
        inputs = {}
        cols = st.columns(3)
        for i, col in enumerate(features):
            with cols[i % 3]:
                if pd.api.types.is_numeric_dtype(df[col]):
                    # Allow values below the observed minimum (e.g. 0)
                    lo, hi = min(0.0, float(df[col].min())), float(df[col].max())
                    inputs[col] = st.number_input(
                        pretty_label(col), min_value=lo, max_value=hi,
                        value=float(df[col].median()))
                else:
                    options = sorted(df[col].dropna().unique().astype(str))
                    inputs[col] = st.selectbox(pretty_label(col), options)
        if st.button("Predict"):
            _, fitted, _, _ = train_models(df, target, problem)
            rf_name = next(n for n in fitted if "Random Forest" in n)
            model = fitted[rf_name]
            profile = pd.DataFrame([inputs])
            pred = model.predict(profile[model.feature_names_in_])[0]
            if problem == "Classification":
                labels = sorted(df[target].dropna().unique().astype(str))
                st.metric(f"Predicted {target}", labels[int(pred)]
                          if str(df[target].dtype) == "object" else str(pred))
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(profile[model.feature_names_in_])[0]
                    st.write("Class probabilities:",
                             {labels[i] if i < len(labels) else str(i): round(float(p), 3)
                              for i, p in enumerate(proba)})
            else:
                st.metric(f"Predicted {target}", f"{float(pred):.2f}")
    else:
        st.markdown("Enter a graduate profile and predict placement probability and salary.")
        features = [c for c in df.columns
                    if c not in ("placed", "salary_lpa", "company_type", "job_role")
                    and not c.lower().endswith("_id")]
        inputs = {}
        cols = st.columns(3)
        for i, col in enumerate(features):
            with cols[i % 3]:
                if pd.api.types.is_numeric_dtype(df[col]):
                    # Allow values below the observed minimum (e.g. 0)
                    lo, hi = min(0.0, float(df[col].min())), float(df[col].max())
                    inputs[col] = st.number_input(
                        pretty_label(col), min_value=lo, max_value=hi,
                        value=float(df[col].median()),
                        step=1.0 if float(df[col].median()).is_integer() else 0.1)
                else:
                    options = sorted(df[col].dropna().unique().astype(str))
                    inputs[col] = st.selectbox(pretty_label(col), options)
        if st.button("Predict"):
            profile = pd.DataFrame([inputs])
            # Load the saved trained model (models/placement_model.joblib);
            # fall back to training if the file is missing.
            import joblib
            model_path = os.path.join(os.path.dirname(__file__),
                                      "models", "placement_model.joblib")
            if os.path.exists(model_path):
                rf = joblib.load(model_path)
            else:
                _, fitted_c, _, _ = train_models(
                    df.drop(columns=[c for c in ("salary_lpa", "company_type", "job_role")
                                     if c in df.columns]), "placed", "Classification")
                rf = fitted_c["Random Forest (Ensemble - Bagging)"]
            prob = rf.predict_proba(profile[rf.feature_names_in_])[0][1]
            st.metric("Placement probability", f"{prob * 100:.1f}%")
            st.progress(float(prob))
            # Salary model on placed graduates only
            if "salary_lpa" in df.columns:
                import joblib
                salary_path = os.path.join(os.path.dirname(__file__),
                                           "models", "salary_model.joblib")
                if os.path.exists(salary_path):
                    rfr = joblib.load(salary_path)
                else:
                    placed_df = df[df["placed"] == 1].drop(
                        columns=[c for c in ("placed", "company_type", "job_role") if c in df.columns])
                    _, fitted_r, _, _ = train_models(placed_df, "salary_lpa", "Regression")
                    rfr = fitted_r["Random Forest Regressor (Ensemble - Bagging)"]
                salary = rfr.predict(profile[rfr.feature_names_in_])[0]
                st.metric("Expected salary if placed (LPA)", f"{salary:.1f}")
            st.info("Tip: change one input at a time (e.g. internships 0 -> 2) and "
                    "predict again to see how each factor affects the outcome.")

elif section == "Export & Download":
    st.title("Export & Download")
    st.download_button("Download cleaned dataset (CSV)",
                       df.to_csv(index=False).encode("utf-8"),
                       "cleaned_dataset.csv", "text/csv")
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False)
    st.download_button("Download cleaned dataset (Excel)", buffer.getvalue(),
                       "cleaned_dataset.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if "ml_results" in st.session_state:
        table = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")}
                              for r in st.session_state.ml_results])
        st.download_button("Download model comparison results (CSV)",
                           table.to_csv(index=False).encode("utf-8"),
                           "model_results.csv", "text/csv")
    report = io.StringIO()
    report.write("Graduate Career Path Analysis - Summary Report\n")
    report.write(f"Rows: {len(df)}, Columns: {len(df.columns)}\n")
    report.write("Cleaning:\n" + "\n".join(st.session_state.clean_report) + "\n")
    report.write("\nDescriptive statistics:\n")
    report.write(df.describe(include="all").T.to_string())
    st.download_button("Download summary report (TXT)", report.getvalue().encode("utf-8"),
                       "summary_report.txt", "text/plain")