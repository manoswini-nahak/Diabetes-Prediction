import streamlit as st
import pickle
import numpy as np

# Load models and scaler
@st.cache_resource
def load_models():
    try:
        with open('model_logreg.pkl', 'rb') as f:
            log_reg = pickle.load(f)
        with open('model_knn.pkl', 'rb') as f:
            knn = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        return log_reg, knn, scaler
    except FileNotFoundError:
        return None, None, None

log_reg, knn, scaler = load_models()

st.title("Diabetes Prediction App")

if log_reg is None:
    st.error("Model files not found. Please run `train_model.py` first to generate the models.")
else:
    st.write("Enter your health metrics below to get a prediction.")

    # Input form
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            glucose = st.number_input("Glucose Level", min_value=0, max_value=500, value=100)
        with col2:
            bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=25.0)
        with col3:
            age = st.number_input("Age", min_value=0, max_value=120, value=30)
            
        submit_button = st.form_submit_button("Predict")

    if submit_button:
        # Prepare and scale input
        input_data = np.array([[glucose, bmi, age]])
        input_scaled = scaler.transform(input_data)
        
        # Predictions
        prob_log = log_reg.predict_proba(input_scaled)[0][1]
        prob_knn = knn.predict_proba(input_scaled)[0][1]
        
        st.subheader("Results")
        
        col_res1, col_res2 = st.columns(2)
        
        # Helper to display result
        def display_result(name, prob):
            risk_color = "red" if prob > 0.5 else "green"
            prediction = "Diabetes" if prob > 0.5 else "No Diabetes"
            st.markdown(f"**{name}**")
            st.markdown(f"Prediction: :{risk_color}[{prediction}]")
            st.progress(prob)
            st.caption(f"Probability: {prob:.2%}")

        with col_res1:
            display_result("Logistic Regression", prob_log)
            
        with col_res2:
            display_result("KNN Classifier", prob_knn)

    st.markdown("---")
    st.caption("Disclaimer: This is a simple machine learning demonstration. Do not use for medical diagnosis.")
