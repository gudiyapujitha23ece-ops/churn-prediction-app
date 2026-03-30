import streamlit as st
import pandas as pd
import pickle

# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(
    page_title="Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# -------------------------
# LOAD MODEL
# -------------------------
model = pickle.load(open("model.pkl", "rb"))
model_columns = pickle.load(open("columns.pkl", "rb"))

# -------------------------
# CUSTOM CSS (UI DESIGN)
# -------------------------
st.markdown("""
    <style>
    body {
        background: linear-gradient(to right, #eef2f3, #dfe9f3);
    }
    .main {
        background-color: #ffffff;
        border-radius: 15px;
        padding: 20px;
    }
    .stButton>button {
        background: linear-gradient(90deg, #4CAF50, #2E7D32);
        color: white;
        font-size: 18px;
        border-radius: 12px;
        padding: 10px 24px;
        border: none;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #66BB6A, #388E3C);
    }
    </style>
""", unsafe_allow_html=True)

# -------------------------
# TITLE
# -------------------------
st.title("📊 Customer Churn Prediction Dashboard")
st.markdown("#### Predict customer behavior using Machine Learning")

# -------------------------
# SIDEBAR INPUTS
# -------------------------
st.sidebar.header("⚙️ Customer Inputs")

gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
senior = st.sidebar.selectbox("Senior Citizen", [0, 1])
partner = st.sidebar.selectbox("Partner", ["Yes", "No"])

tenure = st.sidebar.slider("Tenure (Months)", 0, 72, 12)
monthly_charges = st.sidebar.number_input("Monthly Charges", 0.0, 200.0, 50.0)

contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

# -------------------------
# CREATE INPUT
# -------------------------
input_dict = {
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "Contract": contract,
    "InternetService": internet
}

input_df = pd.DataFrame([input_dict])

# Apply get_dummies
input_df = pd.get_dummies(input_df)

# Match columns
input_df = input_df.reindex(columns=model_columns, fill_value=0)

# -------------------------
# MAIN CONTENT
# -------------------------
st.markdown("## 📌 Prediction Panel")

col1, col2 = st.columns([1, 1])

with col1:
    st.info("💡 Adjust inputs from the sidebar and click predict")

with col2:
    if st.button("🔍 Predict Churn"):

        prediction = model.predict(input_df)
        prob = model.predict_proba(input_df)[0][1]

        st.markdown("### 📈 Result")

        # Progress bar
        st.progress(float(prob))

        if prediction[0] == 1:
            st.error(f"⚠️ High Risk of Churn\n\nProbability: {prob:.2f}")
        else:
            st.success(f"✅ Customer Likely to Stay\n\nProbability: {prob:.2f}")

# -------------------------
# FOOTER
# -------------------------
st.markdown("---")
