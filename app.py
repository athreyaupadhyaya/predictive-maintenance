import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------- Page setup ----------
st.set_page_config(page_title="Predictive Maintenance", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load("models/model.pkl")


bundle = load_bundle()
model = bundle["model"]
threshold = bundle["threshold"]
features = bundle["features"]
metrics = bundle["metrics"]

st.title("AI-Based Predictive Maintenance System")
st.caption("Predicts machine failure risk from sensor readings · "
           "Random Forest trained on the AI4I 2020 dataset")

# ---------- Sidebar: sensor inputs ----------
st.sidebar.header("Machine sensor readings")
type_label = st.sidebar.selectbox("Product quality", ["L (low)", "M (medium)", "H (high)"])
air = st.sidebar.slider("Air temperature [K]", 295.0, 305.0, 300.0, 0.1)
process = st.sidebar.slider("Process temperature [K]", 305.0, 314.0, 310.0, 0.1)
speed = st.sidebar.slider("Rotational speed [rpm]", 1160, 2890, 1500, 10)
torque = st.sidebar.slider("Torque [Nm]", 3.0, 77.0, 40.0, 0.5)
wear = st.sidebar.slider("Tool wear [min]", 0, 255, 100, 1)

# ---------- Same preparation as in training ----------
type_code = {"L": 0, "M": 1, "H": 2}[type_label[0]]
temp_diff = process - air
power = torque * speed * 2 * np.pi / 60

row = pd.DataFrame([{
    "Type": type_code,
    "Air_temperature": air,
    "Process_temperature": process,
    "Rotational_speed": speed,
    "Torque": torque,
    "Tool_wear": wear,
    "Temp_diff": temp_diff,
    "Power": power,
}])[features]

prob = model.predict_proba(row)[0][1]

# ---------- Tabs ----------
tab1, tab2, tab3 = st.tabs(["Failure prediction", "Model performance", "Data insights"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Failure risk", f"{prob:.0%}")
    c2.metric("Temperature difference", f"{temp_diff:.1f} K")
    c3.metric("Mechanical power", f"{power:,.0f} W")

    st.progress(float(prob))

    if prob >= threshold:
        st.error(f"HIGH RISK – schedule maintenance (alarm threshold: {threshold:.0%})")
    elif prob >= threshold / 2:
        st.warning("ELEVATED – monitor this machine closely")
    else:
        st.success("HEALTHY – no action needed")

    st.subheader("Known failure modes – current status")
    strain_limit = {0: 11000, 1: 12000, 2: 13000}[type_code]
    checks = [
        ("Power failure", power < 3500 or power > 9000,
         f"Power {power:,.0f} W (safe range 3,500–9,000 W)"),
        ("Heat dissipation failure", temp_diff < 8.6 and speed < 1380,
         f"Temp difference {temp_diff:.1f} K and speed {speed} rpm "
         f"(risk if < 8.6 K and < 1,380 rpm)"),
        ("Overstrain failure", torque * wear > strain_limit,
         f"Torque × wear = {torque * wear:,.0f} (limit {strain_limit:,} for this product type)"),
        ("Tool wear failure", wear >= 200,
         f"Tool wear {wear} min (risk zone 200–240 min)"),
    ]
    for name, triggered, detail in checks:
        if triggered:
            st.markdown(f"**{name}:** at risk – {detail}")
        else:
            st.markdown(f"{name}: OK – {detail}")

with tab2:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Recall", f"{metrics['recall']:.1%}")
    m2.metric("Precision", f"{metrics['precision']:.1%}")
    m3.metric("PR-AUC", f"{metrics['pr_auc']:.3f}")
    m4.metric("Failures caught", f"{metrics['caught']} / {metrics['total_failures']}")
    st.caption("Measured on 2,000 unseen test machines (68 real failures).")

    perf_images = [
        ("images/09_confusion_matrix.png", "Confusion matrix (threshold 0.3)"),
        ("images/10_pr_curve.png", "Precision–recall curve"),
        ("images/07_feature_importance.png", "Feature importance"),
        ("images/11_rf_vs_xgb.png", "Random Forest vs XGBoost"),
    ]
    cols = st.columns(2)
    for i, (path, caption) in enumerate(perf_images):
        if os.path.exists(path):
            cols[i % 2].image(path, caption=caption)

with tab3:
    data_images = [
        ("images/01_failure_distribution.png", "Only 3.39% of machines failed"),
        ("images/02_failure_by_type.png", "Low-quality products fail most"),
        ("images/04_torque_vs_wear.png", "Failures cluster at high torque and wear"),
        ("images/05_temp_diff.png", "Overheating needs a small temperature gap AND low speed"),
        ("images/06_power.png", "Power failures occur only at the extremes"),
        ("images/03_torque_hist.png", "Torque distribution"),
    ]
    cols = st.columns(2)
    for i, (path, caption) in enumerate(data_images):
        if os.path.exists(path):
            cols[i % 2].image(path, caption=caption)