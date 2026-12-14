import os
import gc
import pandas as pd
import streamlit as st 
import numpy as np
import pickle


st.set_page_config(page_title="Planetary Defense App",layout="centered")
st.title("Asteroid PHA & Diameter Predictor")
st.write("Fill the orbital and physical parameters and watch saved ML model prediction")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
clf_path = os.path.join(BASE_DIR, "models", "best_pha_classifier.pkl")
reg_path = os.path.join(BASE_DIR, "models", "best_diameter_regressor.pkl")

@st.cache_resource
def load_models():
    if not (os.path.exists(clf_path) and os.path.exists(reg_path)):
        return None,None
    with open(clf_path,"rb") as ft:
        clf = pickle.load(ft)
    gc.collect()
    
    with open(reg_path, "rb") as ft:
        reg = pickle.load(ft)
    gc.collect()
    return clf,reg
    
    
clf_model,reg_model = load_models()

# If clf_model and reg_model not found stop and print error.

if clf_model is None or reg_model is None:
    st.error(
        "Model files are not found in 'models/'. Run '03_train_models.ipynb"
        "models/best_pha_classifier.pkl and models/best_diameter_regressor.pkl"
    )
    st.stop()

#binds all the input into single form, and the prediction does not run until the 
# "predict Aestroid Properties' bitton is clicked"


with st.form("aestroid_form"):
    st.subheader("1. Physical and Brightness Properities")
    c1,c2,c3 = st.columns(3)
    with c1:
        h_mag = st.number_input("Absolute Magnitude H (mag)", min_value = 0.5, max_value=35.0, value =20.0, step=0.1)
    with c2:
        albedo = st.number_input("Geometric Albedo(0.001 - 1.0)", min_value = 0.001, max_value = 1.0 ,value =0.15,step=0.01, format="%.3f")
    with c3:
        threshold = st.slider("PHA Decision Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
        
    st.subheader("2. Orbital Elements")
    o1,o2,o3 = st.columns(3)
    with o1:
        a_au = st.number_input("Semi-major Axis a (AU)", min_value = 0.05 , max_value = 100.0, value=1.35, step=0.05)
    with o2:
        e_ecc = st.number_input("Orbital Eccentricity e (0 to <1.2)",min_value = 0.0, max_value = 1.2, value=0.22, step=0.01)
    with o3:
        i_deg = st.number_input("Inclination i (degrees, 0-180)",min_value = 0.0 , max_value = 180.0, value=5.5, step=0.5)

    a1,a2,a3 =st.columns(3)
    with a1:
        om_deg = st.number_input("Ascending Node om (deg, 0-360)", min_value=0.0, max_value=360.0, value=90.0, step=1.0)
    with a2:
        w_deg = st.number_input("Arg. of Perihelion w (deg, 0-360)", min_value=0.0, max_value=360.0, value=120.0, step=1.0)
    with a3:
        ma_deg = st.number_input("Mean Anomaly ma (deg, 0-360)", min_value=0.0, max_value=360.0, value=45.0, step=1.0)
    
    submitted = st.form_submit_button("Predict Asteroid Properties")
    
if submitted:
    errors=[]
    if np.isnan(h_mag) or not (5.0 <= h_mag <=35.0):
        errors.append("Absolute magnitude H must be between 5.0 and 35.0")
    if np.isnan(albedo) or not (0.005 <= albedo <= 1.0):
        errors.append("Albedo must be between 0.005 and 1.0")
    if np.isnan(a_au) or a_au <= 0:
        errors.append("Semi-major axis a must be greater than 0 AU")
    if np.isnan(e_ecc) or not (0.0 <= e_ecc < 1.5):
        errors.append("Eccentricity e must be between 0.0 and 1.5")
    if np.isnan(i_deg) or not (0.0 <= i_deg <= 180.0):
        errors.append("Inclination i must be between 0.0 and 180.0 degress.")
        
    if errors:
        for err in errors:
            st.error(err)
        st.stop()
    
    clf_cols = list(getattr(clf_model, "feature_names_in_", []))
    reg_cols = list(getattr(reg_model, "feature_names_in_", []))
    
# Build feature row aligned with training columns
    base_values ={
            "H": h_mag,
            "albedo": albedo,
            "a": a_au,
            "e": e_ecc,
            "i": i_deg,
            "om": om_deg,
            "w": w_deg,
            "ma": ma_deg,
        }
    
    all_needed_cols = list(dict.fromkeys(clf_cols + reg_cols + list(base_values.keys())))
    row = {col: np.nan for col in all_needed_cols}

    
    for k,v in base_values.items():
        if k in row:
            row[k] = v
            
    for ang_name, ang_val in [("om", om_deg), ("w", w_deg), ("ma", ma_deg)]:
            rad = np.deg2rad(ang_val % 360.0)
            if f"{ang_name}_sin" in row:
                row[f"{ang_name}_sin"] = float(np.sin(rad))
            if f"{ang_name}_cos" in row:
                row[f"{ang_name}_cos"] = float(np.cos(rad))
                
    proxy = (1329.0 / np.sqrt(albedo)) * (10.0 ** (-0.2 * h_mag))
    if "est_diameter_proxy" in row:
        row["est_diameter_proxy"] = float(proxy)
    if "log_est_diameter_proxy" in row:
        row["log_est_diameter_proxy"] = float(np.log1p(max(0.0, proxy)))
    if "log_a" in row:
        row["log_a"] = float(np.log1p(a_au))
    if "log_albedo" in row:
        row["log_albedo"] = float(np.log1p(albedo))
        
    q_val = a_au * (1.0 - e_ecc)
    ad_val = a_au * (1.0 + e_ecc)
    per_y_val = (a_au ** 1.5) if a_au > 0 else np.nan
    per_days_val = (per_y_val * 365.25) if not np.isnan(per_y_val) else np.nan
    n_val = (360.0 / per_days_val) if (not np.isnan(per_days_val) and per_days_val > 0) else np.nan

    if "q" in row:
        row["q"] = float(q_val)
    if "ad" in row:
        row["ad"] = float(ad_val)
    if "per_y" in row:
        row["per_y"] = float(per_y_val)
    if "per" in row:
        row["per"] = float(per_days_val)
    if "n" in row:
        row["n"] = float(n_val)
        
    X_clf = pd.DataFrame([{c: row.get(c, np.nan) for c in clf_cols}]) if clf_cols else pd.DataFrame([row])
    X_reg = pd.DataFrame([{c: row.get(c, np.nan) for c in reg_cols}]) if reg_cols else pd.DataFrame([row])

    pha_prob = float(clf_model.predict_proba(X_clf)[:, 1][0])
    is_pha = pha_prob >= threshold
    pred_diameter = max(0.0, float(reg_model.predict(X_reg)[0]))
    
    
    st.divider()
    m1,m2,m3 = st.columns(3)
    
    with m1:
        st.metric("PHA Classification", "Potentially Hazardous (Y)" if is_pha else "Non-PHA (N)")
    with m2:
        st.metric("PHA Probability", f"{pha_prob * 100:.2f}%")
    with m3:
        st.metric("Prediction Diameter", f"{pred_diameter:.3f}km")
    
    if is_pha:
        st.warning("Flagged as potentially Hazardous at the selected threshold; prioritize follow-up orbit & MOID verification")
    else:
        st.info("Classified as Non-PHA based on current model inputs and threshold.")
     
    with st.expander("Debug: Classifier Columns & Values"):
        st.write("Classifier Expected Columns:", clf_cols)
        st.dataframe(X_clf)