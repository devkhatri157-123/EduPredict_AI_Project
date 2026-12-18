import os
import json
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="EduPredict AI", page_icon="🎓", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "student_performance.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
INFO_PATH = os.path.join(MODEL_DIR, "model_info.json")
COMPARISON_PATH = os.path.join(RESULT_DIR, "model_comparison.csv")
GRAPH_PATH = os.path.join(RESULT_DIR, "model_comparison.png")
CM_PATH = os.path.join(RESULT_DIR, "confusion_matrix.png")
PREDICTIONS_PATH = os.path.join(RESULT_DIR, "test_predictions.csv")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

FEATURES = [
    "Previous_Scores", "Attendance", "Hours_Studied",
    "Tutoring_Sessions", "Sleep_Hours", "Motivation_Level"
]
NUMERIC_FEATURES = [
    "Previous_Scores", "Attendance", "Hours_Studied",
    "Tutoring_Sessions", "Sleep_Hours"
]
CATEGORICAL_FEATURES = ["Motivation_Level"]
REQUIRED_COLUMNS = FEATURES + ["Exam_Score"]
CLASSES = ["Low", "Medium", "High"]

# Dataset-specific score boundaries:
# Low < 60, Medium 60-69, High >= 70.
def create_category(score):
    if score < 60:
        return "Low"
    elif score < 70:
        return "Medium"
    return "High"

@st.cache_data
def load_dataset():
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError("student_performance.csv ko streamlit_app.py ke same folder mein rakhein.")
    data = pd.read_csv(DATASET_PATH)
    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError(f"Dataset mein required columns missing hain: {missing}")
    if data.empty:
        raise ValueError("Dataset empty hai.")
    return data

def prepare_data():
    data = load_dataset()[REQUIRED_COLUMNS].copy()
    data["Motivation_Level"] = data["Motivation_Level"].astype(object).map(
        lambda value: str(value).strip().title() if pd.notna(value) else np.nan
    )
    data["Motivation_Level"] = data["Motivation_Level"].replace({"": np.nan, "Nan": np.nan, "None": np.nan})
    for col in NUMERIC_FEATURES + ["Exam_Score"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["Exam_Score"])
    data = data[data["Exam_Score"].between(0, 100)].drop_duplicates()
    if len(data) < 30:
        raise ValueError("Model training ke liye kam az kam 30 valid records chahiye.")
    data["Performance_Category"] = data["Exam_Score"].apply(create_category)
    X = data[FEATURES]
    y = data["Performance_Category"]
    if y.nunique() != 3 or y.value_counts().min() < 5:
        raise ValueError("Har performance category mein kam az kam 5 records hone chahiye.")
    return X, y

def create_preprocessor():
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    category_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[["Low", "Medium", "High"]],
            handle_unknown="use_encoded_value", unknown_value=-1
        ))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC_FEATURES),
        ("categorical", category_pipe, CATEGORICAL_FEATURES)
    ])

def train_models():
    X, y = prepare_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    algorithms = {
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=42),
        "Naive Bayes": GaussianNB(),
        "SVM": SVC(kernel="rbf", C=1.0, probability=True, random_state=42)
    }
    rows, best_model, best_name, best_f1 = [], None, None, -1
    best_predictions = None
    for name, algorithm in algorithms.items():
        model = Pipeline([("preprocessor", create_preprocessor()), ("classifier", algorithm)])
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        score = f1_score(y_test, pred, average="macro", zero_division=0)
        rows.append({
            "Algorithm": name,
            "Accuracy": round(accuracy_score(y_test, pred), 4),
            "Precision": round(precision_score(y_test, pred, average="macro", zero_division=0), 4),
            "Recall": round(recall_score(y_test, pred, average="macro", zero_division=0), 4),
            "F1-Score": round(score, 4)
        })
        if score > best_f1:
            best_model, best_name, best_f1, best_predictions = model, name, score, pred

    results = pd.DataFrame(rows)
    joblib.dump(best_model, MODEL_PATH)
    with open(INFO_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "best_model": best_name, "best_f1_score": float(best_f1),
            "features": FEATURES, "classes": CLASSES,
            "score_boundaries": {"Low": "Below 60", "Medium": "60 to below 70", "High": "70 and above"}
        }, f, indent=4)
    results.to_csv(COMPARISON_PATH, index=False)
    cm = confusion_matrix(y_test, best_predictions, labels=CLASSES)
    test_results = X_test.copy()
    test_results["Actual_Category"] = y_test
    test_results["Predicted_Category"] = best_predictions
    test_results.to_csv(PREDICTIONS_PATH, index=False)

    fig1, ax1 = plt.subplots(figsize=(8, 4))
    sns.barplot(data=results, x="Algorithm", y="F1-Score", color="#3B82F6", ax=ax1)
    ax1.set_ylim(0, 1)
    ax1.set_title("Machine Learning Model Comparison")
    fig1.tight_layout()
    fig1.savefig(GRAPH_PATH, dpi=200)

    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax2)
    ax2.set_xlabel("Predicted Category")
    ax2.set_ylabel("Actual Category")
    ax2.set_title(f"Confusion Matrix - {best_name}")
    fig2.tight_layout()
    fig2.savefig(CM_PATH, dpi=200)
    return results, fig1, fig2, best_name, best_f1, len(X)

def predict_performance(values):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Pehle Model Analytics page se models train karein.")
    model = joblib.load(MODEL_PATH)
    student = pd.DataFrame([values], columns=FEATURES)
    prediction = model.predict(student)[0]
    probabilities = model.predict_proba(student)[0]
    probs = {str(c): float(p) for c, p in zip(model.classes_, probabilities)}
    return prediction, probs, max(probabilities) * 100

st.markdown("""
<style>
.stApp {background:linear-gradient(135deg,#080F1F,#101D35,#142B4D);color:#F8FAFC;}
h1,h2,h3,h4,p,label {color:#F8FAFC !important;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#0B1730,#102C50);}
[data-testid="stSidebar"] * {color:white !important;}
.stButton button,.stDownloadButton button,.stFormSubmitButton button {
background:linear-gradient(90deg,#2563EB,#0EA5E9);color:white;border:0;border-radius:9px;font-weight:700;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="background:linear-gradient(120deg,#102344,#1557A5,#2563EB);padding:28px;border-radius:16px;margin-bottom:22px;">
<h1 style="color:white;">🎓 EduPredict AI</h1>
<h2 style="color:white;">Student Performance Dashboard</h2>
<p style="color:#DBEAFE;">Intelligent Academic Analytics Powered by Machine Learning</p>
</div>
""", unsafe_allow_html=True)

try:
    df = load_dataset()
except Exception as e:
    st.error(str(e))
    st.stop()

page = st.sidebar.radio("Navigation", ["Dashboard", "Prediction", "Dataset Management", "Model Analytics", "About Project"])

if page == "Dashboard":
    st.title("Dashboard Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Dataset Columns", len(df.columns))
    c3.metric("ML Algorithms", "03")
    c4.metric("Input Features", "06")
    st.subheader("Project Information")
    st.write("EduPredict AI student ke study habits aur academic information se performance category predict karta hai.")
    st.info("Pehle Model Analytics mein models train karein, phir Prediction page use karein.")
    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

elif page == "Prediction":
    st.title("Student Performance Prediction")
    st.write("Student ki details enter karein.")
    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            previous = st.slider("Previous Scores", 0, 100, 70)
            attendance = st.slider("Attendance Percentage", 0, 100, 80)
            hours = st.slider("Weekly Study Hours", 0, 44, 20)
        with c2:
            tutoring = st.slider("Tutoring Sessions", 0, 8, 1)
            sleep = st.slider("Sleep Hours", 0, 12, 7)
            motivation = st.selectbox("Motivation Level", ["Low", "Medium", "High"], index=1)
        submitted = st.form_submit_button("Predict Performance", type="primary")
    if submitted:
        try:
            prediction, probabilities, confidence = predict_performance(
                [previous, attendance, hours, tutoring, sleep, motivation]
            )
            st.subheader("Prediction Results")
            if prediction == "High":
                st.success(f"Predicted Category: {prediction}")
            elif prediction == "Medium":
                st.warning(f"Predicted Category: {prediction}")
            else:
                st.error(f"Predicted Category: {prediction}")
            c1, c2 = st.columns(2)
            c1.metric("Model Confidence", f"{confidence:.2f}%")
            c2.metric("Predicted Category", prediction)
            st.subheader("Class Probabilities")
            st.bar_chart(pd.DataFrame({"Probability": probabilities}).T)
        except Exception as e:
            st.error(str(e))

elif page == "Dataset Management":
    st.title("Student Dataset Management")
    c1, c2 = st.columns(2)
    c1.metric("Total Records", len(df))
    c2.metric("Total Columns", len(df.columns))
    st.dataframe(df, use_container_width=True, height=420)
    st.download_button("Download Dataset CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name="student_performance.csv", mime="text/csv")
    st.caption("Student_ID aur Student_Name sirf identification ke liye hain; model training mein use nahi hote.")

elif page == "Model Analytics":
    st.title("Machine Learning Model Analytics")
    st.write("Decision Tree, Gaussian Naive Bayes aur SVM ko train aur compare karein.")
    st.info("Performance categories: Low (<60), Medium (60–69), High (70+).")
    if st.button("Train Models & Generate Results", type="primary"):
        try:
            with st.spinner("Models train ho rahe hain..."):
                results, fig1, fig2, best_name, best_f1, count = train_models()
                st.session_state.update({
                    "results_df": results, "fig1": fig1, "fig2": fig2,
                    "best_name": best_name, "best_f1": best_f1, "usable_records": count
                })
            st.success("Training completed successfully!")
        except Exception as e:
            st.error(f"Training failed: {e}")
    if "results_df" in st.session_state:
        c1, c2, c3 = st.columns(3)
        c1.metric("Selected Model", st.session_state["best_name"])
        c2.metric("Best Macro F1-Score", f'{st.session_state["best_f1"]:.4f}')
        c3.metric("Usable Records", st.session_state["usable_records"])
        st.subheader("Model Comparison Table")
        st.dataframe(st.session_state["results_df"], use_container_width=True)
        st.subheader("Model Comparison Graph")
        st.pyplot(st.session_state["fig1"], use_container_width=True)
        st.subheader("Confusion Matrix")
        st.pyplot(st.session_state["fig2"], use_container_width=True)
        st.download_button("Download Model Comparison CSV",
                           st.session_state["results_df"].to_csv(index=False).encode("utf-8"),
                           file_name="model_comparison.csv", mime="text/csv")
        if os.path.exists(PREDICTIONS_PATH):
            with open(PREDICTIONS_PATH, "rb") as f:
                st.download_button("Download Test Predictions CSV", f,
                                   file_name="test_predictions.csv", mime="text/csv")
    else:
        st.info("Training shuru karne ke liye button click karein.")

elif page == "About Project":
    st.title("About EduPredict AI")
    st.markdown("""
### Project Objective
Student ke academic aur study-related data ki madad se performance predict karna.

### Six Input Features
- Previous Scores
- Attendance
- Weekly Study Hours
- Tutoring Sessions
- Sleep Hours
- Motivation Level

### Machine Learning Algorithms
- Decision Tree
- Gaussian Naive Bayes
- Support Vector Machine (SVM)

### Output Categories
- Low: Exam score below 60
- Medium: Exam score 60 to below 70
- High: Exam score 70 and above

### Evaluation Metrics
Accuracy, Precision, Recall, Macro F1-Score and Confusion Matrix.

### Technologies
Python, Streamlit, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn and Joblib.

**Note:** Student_ID and Student_Name are not used as model inputs.
""")

st.markdown("---")
st.markdown("<center><b>EduPredict AI</b><br>Student Performance Prediction System</center>", unsafe_allow_html=True)
