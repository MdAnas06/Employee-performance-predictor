import streamlit as st
import pandas as pd
import joblib
import numpy as np

# -------------------------------
# CONFIG
# -------------------------------
st.set_page_config(page_title="Employee Performance Dashboard", layout="wide")
st.title("📊 Employee Performance Analytics Dashboard")

# -------------------------------
# LOAD MODEL
# -------------------------------
model = joblib.load("models/performance_pipeline.pkl")

# Expected columns (IMPORTANT)
expected_cols = [
    "Age",
    "Experience",
    "Salary",
    "Training_Hours",
    "Education_Level",
    "Department_IT",
    "Department_Sales"
]

# -------------------------------
# FILE UPLOAD
# -------------------------------
uploaded_file = st.file_uploader("Upload Employee CSV", type=["csv"])

if uploaded_file:
    try:
        df_original = pd.read_csv(uploaded_file)

        st.subheader("📁 Uploaded Data")
        st.dataframe(df_original.head())

        # -------------------------------
        # PREPROCESSING (MATCH TRAINING)
        # -------------------------------
        df = df_original.copy()

        df = pd.get_dummies(df, columns=["Department"], drop_first=True)

        df["Education_Level"] = df["Education_Level"].map({
            "Bachelors": 0,
            "Masters": 1
        })

        # Align columns
        for col in expected_cols:
            if col not in df.columns:
                df[col] = 0

        df = df[expected_cols]

        # -------------------------------
        # PREDICTION
        # -------------------------------
        preds = model.predict(df)

        df_original["Prediction_Label"] = np.where(preds == 1, "High", "Low")

        # -------------------------------
        # METRICS
        # -------------------------------
        st.subheader("📊 Key Metrics")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Employees", len(df_original))
        col2.metric("High Performers", int(np.sum(preds)))
        col3.metric("Low Performers", int(len(preds) - np.sum(preds)))

        # -------------------------------
        # RECOMMENDATIONS
        # -------------------------------
        def recommend(pred):
            return "⚠️ Needs Training" if pred == 0 else "✅ Eligible for Promotion"

        df_original["Recommendation"] = [recommend(p) for p in preds]

        # -------------------------------
        # FINAL OUTPUT
        # -------------------------------
        st.subheader("📋 Final Results")
        st.dataframe(df_original)

        # -------------------------------
        # SIMPLE FEATURE IMPORTANCE (WORKING)
        # -------------------------------
        st.subheader("📈 Feature Importance")

        importances = model.named_steps["model"].feature_importances_

        importance_df = pd.DataFrame({
            "Feature": expected_cols,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False)

        st.bar_chart(importance_df.set_index("Feature"))

    except Exception as e:
        st.error(f"❌ Error: {e}")