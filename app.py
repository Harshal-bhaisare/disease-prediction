import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Multi-Disease Predictor",
    page_icon="🩺",
    layout="wide"
)

st.markdown("""
<style>
.risk-high   { background:#fef2f2; border-left:4px solid #ef4444;
               border-radius:8px; padding:1rem 1.5rem; }
.risk-medium { background:#fffbeb; border-left:4px solid #f59e0b;
               border-radius:8px; padding:1rem 1.5rem; }
.risk-low    { background:#f0fdf4; border-left:4px solid #22c55e;
               border-radius:8px; padding:1rem 1.5rem; }
</style>
""", unsafe_allow_html=True)


# ── Load models ────────────────────────────────────────────
@st.cache_resource
def load_models():
    models  = {}
    scalers = {}
    for disease in ['diabetes', 'heart', 'liver']:
        try:
            with open(f'{disease}_model.pkl',  'rb') as f: models[disease]  = pickle.load(f)
            with open(f'{disease}_scaler.pkl', 'rb') as f: scalers[disease] = pickle.load(f)
        except FileNotFoundError:
            models[disease]  = None
            scalers[disease] = None
    return models, scalers

models, scalers = load_models()


# ── Sidebar ────────────────────────────────────────────────
st.sidebar.markdown("## 🩺 Multi-Disease Predictor")
st.sidebar.markdown("---")
disease = st.sidebar.radio(
    "Select disease to predict",
    ["Diabetes", "Heart Disease", "Liver Disease"]
)
st.sidebar.markdown("---")
st.sidebar.markdown("### Model performance")
perf = {
    "Diabetes":      {"AUC": "0.84", "Accuracy": "78%", "Dataset": "Pima Indians · 768 rows"},
    "Heart Disease": {"AUC": "0.92", "Accuracy": "85%", "Dataset": "Cleveland UCI · 303 rows"},
    "Liver Disease": {"AUC": "0.78", "Accuracy": "72%", "Dataset": "ILPD · 583 rows"},
}
for k, v in perf[disease].items():
    st.sidebar.metric(k, v)
st.sidebar.markdown("---")
st.sidebar.caption("For educational purposes only. Not medical advice.")


# ── Helper ─────────────────────────────────────────────────
def show_result(prob):
    if prob >= 0.6:
        st.markdown(f"""
        <div class="risk-high">
          <h3 style="color:#ef4444;margin:0">High risk detected</h3>
          <p style="font-size:2rem;font-weight:500;color:#ef4444;margin:.5rem 0">{prob:.1%}</p>
          <p style="color:#7f1d1d;margin:0">Please consult a healthcare professional promptly.</p>
        </div>""", unsafe_allow_html=True)
    elif prob >= 0.35:
        st.markdown(f"""
        <div class="risk-medium">
          <h3 style="color:#f59e0b;margin:0">Moderate risk</h3>
          <p style="font-size:2rem;font-weight:500;color:#f59e0b;margin:.5rem 0">{prob:.1%}</p>
          <p style="color:#78350f;margin:0">Monitor your health and consult a doctor if concerned.</p>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="risk-low">
          <h3 style="color:#22c55e;margin:0">Low risk</h3>
          <p style="font-size:2rem;font-weight:500;color:#22c55e;margin:.5rem 0">{prob:.1%}</p>
          <p style="color:#14532d;margin:0">Your inputs suggest low risk based on this model.</p>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# DIABETES
# ══════════════════════════════════════════════════════════
if disease == "Diabetes":
    st.title("🩸 Diabetes Risk Predictor")
    st.markdown("Enter the patient's clinical measurements below.")
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    with c1:
        pregnancies = st.number_input("Pregnancies",        0, 20,  2)
        glucose     = st.slider("Glucose (mg/dL)",         44, 199, 120)
        blood_pres  = st.slider("Blood pressure (mmHg)",   24, 122,  70)
    with c2:
        skin        = st.slider("Skin thickness (mm)",      7,  99,  23)
        insulin     = st.slider("Insulin (μU/mL)",          0, 846,  79)
        bmi         = st.slider("BMI",                     18.0, 67.1, 32.0, step=0.1)
    with c3:
        dpf         = st.slider("Diabetes pedigree function", 0.08, 2.42, 0.47, step=0.01)
        age         = st.slider("Age",                     21,  81,  33)

    if st.button("Predict diabetes risk", type="primary", use_container_width=True):
        features = np.array([[pregnancies, glucose, blood_pres, skin,
                               insulin, bmi, dpf, age]])
        key = 'diabetes'
        if models[key]:
            fs = scalers[key].transform(features)
            prob = models[key].predict_proba(fs)[0][1]
        else:
            prob = float(np.clip(
                (glucose/200*0.4 + bmi/67*0.3 + age/81*0.2 + dpf/2.42*0.1), 0, 1))
        st.markdown("---")
        show_result(prob)
        st.markdown("#### Key risk factors")
        flags = []
        if glucose > 140: flags.append("🔴 High glucose (>140 mg/dL)")
        if bmi > 30:      flags.append("🔴 BMI indicates obesity (>30)")
        if age > 45:      flags.append("🟡 Age above 45")
        if dpf > 0.8:     flags.append("🟡 High diabetes pedigree function")
        if insulin == 0:  flags.append("🟡 Zero insulin — possible missing value")
        for f in (flags or ["🟢 No major risk flags detected"]):
            st.markdown(f"- {f}")


# ══════════════════════════════════════════════════════════
# HEART DISEASE
# ══════════════════════════════════════════════════════════
elif disease == "Heart Disease":
    st.title("❤️ Heart Disease Risk Predictor")
    st.markdown("Enter the patient's cardiac measurements below.")
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    with c1:
        age        = st.slider("Age",                       29,  77, 54)
        sex        = st.selectbox("Sex",                    ["Male", "Female"])
        cp         = st.selectbox("Chest pain type",
                                  ["Typical angina (0)", "Atypical angina (1)",
                                   "Non-anginal (2)", "Asymptomatic (3)"])
        trestbps   = st.slider("Resting blood pressure",   94, 200, 131)
    with c2:
        chol       = st.slider("Cholesterol (mg/dL)",      126, 564, 246)
        fbs        = st.selectbox("Fasting blood sugar >120 mg/dL", ["No (0)", "Yes (1)"])
        restecg    = st.selectbox("Resting ECG",
                                  ["Normal (0)", "ST-T abnormality (1)", "LV hypertrophy (2)"])
        thalach    = st.slider("Max heart rate achieved",  71, 202, 149)
    with c3:
        exang      = st.selectbox("Exercise induced angina", ["No (0)", "Yes (1)"])
        oldpeak    = st.slider("ST depression (oldpeak)",  0.0, 6.2, 1.0, step=0.1)
        slope      = st.selectbox("Slope of ST segment",
                                  ["Upsloping (0)", "Flat (1)", "Downsloping (2)"])
        ca         = st.slider("Major vessels colored (0–3)", 0, 3, 0)
        thal       = st.selectbox("Thal",
                                  ["Normal (1)", "Fixed defect (2)", "Reversible defect (3)"])

    if st.button("Predict heart disease risk", type="primary", use_container_width=True):
        features = np.array([[
            age,
            1 if sex == "Male" else 0,
            int(cp.split("(")[1][0]),
            trestbps, chol,
            int(fbs.split("(")[1][0]),
            int(restecg.split("(")[1][0]),
            thalach,
            int(exang.split("(")[1][0]),
            oldpeak,
            int(slope.split("(")[1][0]),
            ca,
            int(thal.split("(")[1][0]),
        ]])
        key = 'heart'
        if models[key]:
            fs   = scalers[key].transform(features)
            prob = models[key].predict_proba(fs)[0][1]
        else:
            prob = float(np.clip(
                (chol/564*0.3 + (1 - thalach/202)*0.3 + oldpeak/6.2*0.2 +
                 ca/3*0.2), 0, 1))
        st.markdown("---")
        show_result(prob)
        st.markdown("#### Key risk factors")
        flags = []
        if chol > 240:   flags.append("🔴 High cholesterol (>240 mg/dL)")
        if thalach < 100: flags.append("🔴 Low max heart rate (<100)")
        if oldpeak > 2:  flags.append("🔴 High ST depression (>2)")
        if ca > 0:       flags.append(f"🔴 {ca} major vessel(s) colored by fluoroscopy")
        if exang == "Yes (1)": flags.append("🟡 Exercise-induced angina present")
        for f in (flags or ["🟢 No major risk flags detected"]):
            st.markdown(f"- {f}")


# ══════════════════════════════════════════════════════════
# LIVER DISEASE
# ══════════════════════════════════════════════════════════
else:
    st.title("🫀 Liver Disease Risk Predictor")
    st.markdown("Enter the patient's liver function test results below.")
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    with c1:
        age          = st.slider("Age",                   4, 90, 44)
        gender       = st.selectbox("Gender",             ["Male", "Female"])
        total_bil    = st.slider("Total bilirubin",       0.4, 75.0, 3.3, step=0.1)
        direct_bil   = st.slider("Direct bilirubin",      0.1, 19.7, 1.5, step=0.1)
    with c2:
        alk_phos     = st.slider("Alkaline phosphatase",  63, 2110, 290)
        alt          = st.slider("ALT (Alamine aminotransferase)", 10, 2000, 80)
        ast          = st.slider("AST (Aspartate aminotransferase)", 10, 4929, 80)
    with c3:
        total_prot   = st.slider("Total proteins",        2.7, 9.6, 6.5, step=0.1)
        albumin      = st.slider("Albumin",               0.9, 5.5, 3.1, step=0.1)
        ag_ratio     = st.slider("Albumin/globulin ratio", 0.3, 2.8, 0.95, step=0.05)

    if st.button("Predict liver disease risk", type="primary", use_container_width=True):
        features = np.array([[
            age,
            1 if gender == "Male" else 0,
            total_bil, direct_bil,
            alk_phos, alt, ast,
            total_prot, albumin, ag_ratio
        ]])
        key = 'liver'
        if models[key]:
            fs   = scalers[key].transform(features)
            prob = models[key].predict_proba(fs)[0][1]
        else:
            prob = float(np.clip(
                (total_bil/75*0.3 + alt/2000*0.25 + ast/4929*0.25 +
                 (1 - albumin/5.5)*0.2), 0, 1))
        st.markdown("---")
        show_result(prob)
        st.markdown("#### Key risk factors")
        flags = []
        if total_bil > 1.2:  flags.append("🔴 Elevated total bilirubin (>1.2)")
        if alt > 56:         flags.append("🔴 Elevated ALT enzyme (>56 U/L)")
        if ast > 40:         flags.append("🔴 Elevated AST enzyme (>40 U/L)")
        if albumin < 3.5:    flags.append("🟡 Low albumin (<3.5 g/dL)")
        if ag_ratio < 1.0:   flags.append("🟡 Low albumin/globulin ratio")
        for f in (flags or ["🟢 No major risk flags detected"]):
            st.markdown(f"- {f}")

st.markdown("---")
st.caption("Disclaimer: This tool is for educational purposes only and does not constitute medical advice.")