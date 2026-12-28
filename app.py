import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

## Step 1: Load the saved model
# Load trained model and threshold

MODEL_PATH = Path(__file__).parent / "credit_card_default_model.pkl"

@st.cache_resource
def load_model():
    saved_data = joblib.load(MODEL_PATH)
    return saved_data["model"], saved_data["threshold"]

model, threshold = load_model()

## Step 2: Application heading
st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Default Risk Prediction")

st.write(
    "Predict whether a customer is likely to default "
    "on their credit card payment."
)

st.divider()

## Step 3: Customer information
st.subheader("Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    limit_bal = st.number_input(
        "Credit Limit",
        min_value=0,
        value=50000
    )

with col2:
    sex = st.selectbox("Gender", ["F", "M"])

with col3:
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

col1, col2 = st.columns(2)

with col1:
    education = st.selectbox(
        "Education",
        ["University", "Graduate school",
         "High School", "Unknown", "Others"]
    )

with col2:
    marriage = st.selectbox(
        "Marital Status",
        ["Married", "Single", "Other"]
    )

## Step 4: Repayment status
st.divider()
st.subheader("Repayment History")

repayment = {}

cols = st.columns(3)

for i, col_name in enumerate(
    ["PAY_0", "PAY_2", "PAY_3",
     "PAY_4", "PAY_5", "PAY_6"]
):
    with cols[i % 3]:
        repayment[col_name] = st.number_input(
            col_name,
            min_value=-2,
            max_value=8,
            value=0
        )

## Step 5: Bill amounts
st.divider()
st.subheader("Monthly Bill Amounts")

bill_amounts = {}

cols = st.columns(3)

for i in range(1, 7):
    with cols[(i-1) % 3]:
        bill_amounts[f"BILL_AMT{i}"] = st.number_input(
            f"Bill Amount {i}",
            value=0,
            step=1000
        )

## Step 6: Payment amounts
st.divider()
st.subheader("Monthly Payment Amounts")

payment_amounts = {}

cols = st.columns(3)

for i in range(1, 7):
    with cols[(i-1) % 3]:
        payment_amounts[f"PAY_AMT{i}"] = st.number_input(
            f"Payment Amount {i}",
            min_value=0,
            value=0,
            step=1000
        )

## Step 7: Predict default risk
st.divider()

if st.button("Predict Default Risk", type="primary"):

    input_data = {
        "LIMIT_BAL": limit_bal,
        "SEX": sex,
        "EDUCATION": education,
        "MARRIAGE": marriage,
        "AGE": age,
        **repayment,
        **bill_amounts,
        **payment_amounts
    }

    input_df = pd.DataFrame([input_data])

    try:
        probability = model.predict_proba(input_df)[0, 1]

        prediction = int(probability >= threshold)

        st.subheader("Prediction Results")

        st.metric(
            "Default Probability",
            f"{probability * 100:.2f}%"
        )

        if prediction == 1:
            st.error("⚠️ Prediction: Default")
        else:
            st.success("✅ Prediction: Not Default")

        st.progress(float(probability))

        with st.expander("View Customer Details"):
            st.dataframe(input_df)

    except Exception as e:
        st.error(f"Prediction error: {e}")

