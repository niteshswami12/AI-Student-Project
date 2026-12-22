# Student Performance Prediction System
# Predicts a student's final exam score from study habits and past results.
# Run with:  streamlit run app.py

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "student_performance.csv")
TARGET = "final_score"
NUM_COLS = ["study_hours", "attendance", "previous_score", "assignments_done",
            "sleep_hours", "tutoring", "extracurricular", "internet_access"]
CAT_COLS = ["parent_education"]
PASS_MARK = 40


def load_data():
    return pd.read_csv(DATA_FILE)


def make_pipeline(model):
    # numbers: fill blanks with the median, then scale
    # category: fill blanks with most common value, then one-hot encode
    num_steps = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_steps = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("num", num_steps, NUM_COLS),
        ("cat", cat_steps, CAT_COLS),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def train_models(df):
    X = df[NUM_COLS + CAT_COLS]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=7)

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8,
                                               random_state=7),
    }

    fitted = {}
    results = []
    for name, m in candidates.items():
        pipe = make_pipeline(m)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results.append({
            "Model": name,
            "R2 score": round(r2_score(y_test, pred), 3),
            "MAE (marks)": round(mean_absolute_error(y_test, pred), 2),
        })
        fitted[name] = (pipe, pred)

    results = pd.DataFrame(results)
    best_name = results.sort_values("R2 score", ascending=False).iloc[0]["Model"]
    return fitted, results, best_name, y_test


def get_grade(score):
    if score >= 80:
        return "A"
    if score >= 65:
        return "B"
    if score >= 50:
        return "C"
    if score >= PASS_MARK:
        return "D"
    return "Fail"


def get_tips(row):
    # simple rule based advice, nothing fancy
    tips = []
    if row["study_hours"] < 2.5:
        tips.append("Study time is low. Even one extra hour a day makes a visible difference.")
    if row["attendance"] < 75:
        tips.append("Attendance is below 75%. Missing classes hurts the final score the most.")
    if row["assignments_done"] < 70:
        tips.append("Try to finish more of the assignments, they work as free revision.")
    if row["sleep_hours"] < 6 or row["sleep_hours"] > 9:
        tips.append("Sleep somewhere between 7 and 8 hours for the best results.")
    if not tips:
        tips.append("The habits look good. Keep the same routine going.")
    return tips


def main():
    st.set_page_config(page_title="Student Performance Predictor", layout="wide")
    st.title("Student Performance Prediction System")
    st.caption("Machine Learning project | Linear Regression vs Random Forest")

    df = load_data()

    @st.cache_resource
    def get_trained():
        return train_models(df)

    fitted, results, best_name, y_test = get_trained()
    best_pipe = fitted[best_name][0]

    tab1, tab2, tab3 = st.tabs(["Predict", "Explore data", "Model performance"])

    # ---------- tab 1: prediction ----------
    with tab1:
        st.subheader("Enter the student details")
        left, right = st.columns(2)
        with left:
            study = st.slider("Study hours per day", 0.0, 10.0, 3.5, 0.5)
            attend = st.slider("Attendance (%)", 0, 100, 80)
            prev = st.slider("Previous exam score", 0, 100, 65)
            assign = st.slider("Assignments completed (%)", 0, 100, 75)
        with right:
            sleep = st.slider("Sleep hours per night", 3.0, 11.0, 7.0, 0.5)
            parent = st.selectbox("Parent education", ["School", "Graduate", "Postgraduate"])
            tutor = st.checkbox("Takes extra tutoring")
            extra = st.checkbox("Takes part in extracurricular activities")
            net = st.checkbox("Has internet access at home", value=True)

        if st.button("Predict final score", type="primary"):
            row = pd.DataFrame([{
                "study_hours": study, "attendance": attend, "previous_score": prev,
                "assignments_done": assign, "sleep_hours": sleep,
                "tutoring": int(tutor), "extracurricular": int(extra),
                "internet_access": int(net), "parent_education": parent,
            }])
            score = float(best_pipe.predict(row)[0])
            score = max(0.0, min(100.0, score))
            grade = get_grade(score)

            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted score", f"{score:.1f} / 100")
            c2.metric("Grade", grade)
            c3.metric("Result", "Pass" if score >= PASS_MARK else "At risk of failing")

            st.progress(int(score))
            st.write("**Suggestions**")
            for t in get_tips(row.iloc[0]):
                st.write("- " + t)
            st.caption(f"Prediction made with the {best_name} model.")

    # ---------- tab 2: data exploration ----------
    with tab2:
        st.subheader("Dataset preview")
        st.write(f"{df.shape[0]} students, {df.shape[1]} columns")
        st.dataframe(df.head(15), use_container_width=True)

        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            ax.hist(df[TARGET], bins=20, color="#4c78a8", edgecolor="white")
            ax.set_xlabel("Final score")
            ax.set_ylabel("Number of students")
            ax.set_title("Distribution of final scores")
            st.pyplot(fig)
        with b:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            ax.scatter(df["study_hours"], df[TARGET], s=12, alpha=0.5, color="#e45756")
            ax.set_xlabel("Study hours per day")
            ax.set_ylabel("Final score")
            ax.set_title("Study hours vs final score")
            st.pyplot(fig)

        st.write("**Correlation with final score**")
        corr = df[NUM_COLS + [TARGET]].corr()[TARGET].drop(TARGET).sort_values()
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.barh(corr.index, corr.values, color="#54a24b")
        ax.set_xlabel("Correlation")
        st.pyplot(fig)

    # ---------- tab 3: model performance ----------
    with tab3:
        st.subheader("How well do the models work?")
        st.write("Data was split 80% for training and 20% for testing.")
        st.table(results)
        st.success(f"Best model: {best_name}")

        pred = fitted[best_name][1]
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(y_test, pred, s=14, alpha=0.6, color="#4c78a8")
        lo, hi = y_test.min(), y_test.max()
        ax.plot([lo, hi], [lo, hi], "r--", label="perfect prediction")
        ax.set_xlabel("Actual score")
        ax.set_ylabel("Predicted score")
        ax.set_title(f"Actual vs predicted ({best_name})")
        ax.legend()
        st.pyplot(fig)


if __name__ == "__main__":
    main()
