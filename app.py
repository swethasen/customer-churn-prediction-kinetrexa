import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉")
st.title("📉 Customer Churn Prediction System")
st.write("Estimate whether a customer is at risk of discontinuing a service.")

model = joblib.load("model/churn_model.joblib")

tenure = st.number_input("Tenure (months)", 0, 120, 12)
monthly = st.number_input("Monthly Charges", 0.0, 500.0, 70.0, step=5.0)
contract = st.selectbox("Contract", ["Month-to-month","One year","Two year"])
internet = st.selectbox("Internet Service", ["DSL","Fiber optic","No"])
support = st.selectbox("Tech Support", ["Yes","No"])
senior = st.selectbox("Senior Citizen", ["No","Yes"])
dependents = st.selectbox("Has Dependents", ["No","Yes"])

if st.button("Predict Churn Risk", type="primary"):
    X = pd.DataFrame([{
        "tenure_months": tenure, "monthly_charges": monthly,
        "contract": contract, "internet_service": internet,
        "tech_support": support, "senior_citizen": 1 if senior=="Yes" else 0,
        "dependents": 1 if dependents=="Yes" else 0
    }])
    p = model.predict_proba(X)[0,1]
    if p >= .5:
        st.error(f"High churn risk: {p:.1%}")
    else:
        st.success(f"Low churn risk: {p:.1%}")
    st.progress(float(p))
