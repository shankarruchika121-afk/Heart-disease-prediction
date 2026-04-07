import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Heart Disease Prediction AI",
    page_icon="❤️",
    layout="wide"
)

# -----------------------------
# Load model files
# -----------------------------
@st.cache_resource
def load_model():
    model = joblib.load("heart_disease_model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_info = joblib.load("feature_info.pkl")
    return model, scaler, feature_info

model, scaler, feature_info = load_model()

# -----------------------------
# Header
# -----------------------------
st.title("🫀 Heart Disease Prediction AI")
st.markdown("---")

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("📊 Enter Patient Information")

age = st.sidebar.slider("Age", 20, 80, 50)
sex = st.sidebar.selectbox(
    "Sex",
    [0, 1],
    format_func=lambda x: "Female" if x == 0 else "Male"
)
cp = st.sidebar.selectbox("Chest Pain Type", [1, 2, 3, 4])
trestbps = st.sidebar.slider("Resting BP (mm Hg)", 90, 200, 120)
chol = st.sidebar.slider("Cholesterol (mg/dl)", 100, 600, 250)
fbs = st.sidebar.selectbox("Fasting Blood Sugar >120", [0, 1])

restecg = st.sidebar.selectbox("Resting ECG", [0, 1, 2])
thalach = st.sidebar.slider("Max Heart Rate", 70, 220, 150)
exang = st.sidebar.selectbox("Exercise Angina", [0, 1])

oldpeak = st.sidebar.slider("ST Depression", 0.0, 6.0, 1.0)
slope = st.sidebar.selectbox("ST Slope", [1, 2, 3])
ca = st.sidebar.selectbox("Major Vessels", [0, 1, 2, 3])
thal = st.sidebar.selectbox("Thalassemia", [3, 6, 7])

# -----------------------------
# Prepare input data
# -----------------------------
input_data = np.array([[
    age, sex, cp, trestbps, chol, fbs,
    restecg, thalach, exang, oldpeak,
    slope, ca, thal
]])

# -----------------------------
# Prediction Button
# -----------------------------
if st.sidebar.button("🔮 Predict Risk", type="primary"):

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]

    risk_prob = probability[1] * 100

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Prediction",
            "❤️ Healthy" if prediction == 0 else "⚠️ Disease Risk"
        )

    with col2:
        st.metric(
            "Disease Probability",
            f"{risk_prob:.1f}%"
        )

    with col3:
        risk_level = (
            "🟢 Low" if risk_prob < 30
            else "🟡 Medium" if risk_prob < 70
            else "🔴 High"
        )
        st.metric("Risk Level", risk_level)

    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_prob,
        title={"text": "Disease Risk (%)"},
        gauge={
            "axis": {"range": [0, 100]},
            "steps": [
                {"range": [0, 30], "color": "lightgreen"},
                {"range": [30, 70], "color": "yellow"},
                {"range": [70, 100], "color": "red"}
            ]
        }
    ))

    st.plotly_chart(fig_gauge, use_container_width=True)

    st.subheader("💡 Recommendations")

    if risk_prob < 30:
        st.success("✅ Low Risk: Continue healthy lifestyle")
        st.write("- Regular exercise")
        st.write("- Balanced diet")
        st.write("- Annual checkups")

    elif risk_prob < 70:
        st.warning("⚠️ Medium Risk: Consult doctor")
        st.write("- Monitor BP")
        st.write("- Reduce cholesterol")
        st.write("- Lifestyle changes")

    else:
        st.error("🚨 High Risk: Immediate medical attention needed")
        st.write("- Emergency consultation")
        st.write("- Diagnostic tests")
        st.write("- Treatment plan")

st.sidebar.markdown("---")
st.sidebar.markdown("### 📈 Model Performance")
st.sidebar.info("""
✅ Accuracy: 85%+
🎯 Trained on: 303 patients
🔬 Algorithm: Random Forest
""")

st.subheader("📊 Feature Importance")

importance = pd.DataFrame({
    "feature": feature_info["features"],
    "importance": model.feature_importances_
}).sort_values("importance", ascending=True)

fig_bar = px.bar(
    importance,
    x="importance",
    y="feature",
    orientation="h",
    title="Top Contributing Factors"
)

st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")
st.warning(
    "⚠️ This AI tool is for educational purposes only. "
    "Always consult a healthcare professional."
)
