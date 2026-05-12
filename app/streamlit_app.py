import streamlit as st
import pandas as pd
import joblib

# =========================================
# PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳",
    layout="centered"
)

# =========================================
# LOAD MODEL & COLUMNS
# =========================================

model = joblib.load('../model/fraud_model.pkl')

model_columns = joblib.load(
    '../model/model_columns.pkl'
)

# =========================================
# TITLE
# =========================================

st.title("💳 Fraud Detection System")

st.markdown("""
This application predicts whether a transaction is:

- ✅ Safe Transaction
- ❌ Fraudulent Transaction
""")

# =========================================
# SIDEBAR
# =========================================

st.sidebar.header("Project Information")

st.sidebar.info("""
Machine Learning Fraud Detection System

Model Used:
- Random Forest Classifier

Frontend:
- Streamlit

Visualization:
- Power BI
""")

# =========================================
# USER INPUTS
# =========================================

st.subheader("Enter Transaction Details")

amount = st.number_input(
    "Transaction Amount",
    min_value=0.0,
    value=1000.0
)

oldbalanceOrg = st.number_input(
    "Old Balance Sender",
    min_value=0.0,
    value=5000.0
)

newbalanceOrig = st.number_input(
    "New Balance Sender",
    min_value=0.0,
    value=4000.0
)

oldbalanceDest = st.number_input(
    "Old Balance Receiver",
    min_value=0.0,
    value=2000.0
)

newbalanceDest = st.number_input(
    "New Balance Receiver",
    min_value=0.0,
    value=3000.0
)

# =========================================
# OPTIONAL CATEGORICAL INPUTS
# =========================================

transaction_type = st.selectbox(
    "Transaction Type",
    ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"]
)

# =========================================
# PREDICTION BUTTON
# =========================================

if st.button("Predict Transaction"):

    # Create empty dataframe
    input_data = pd.DataFrame(
        columns=model_columns
    )

    # Add one row
    input_data.loc[0] = 0

    # Numerical values
    if 'amount' in input_data.columns:
        input_data['amount'] = amount

    if 'oldbalanceOrg' in input_data.columns:
        input_data['oldbalanceOrg'] = oldbalanceOrg

    if 'newbalanceOrig' in input_data.columns:
        input_data['newbalanceOrig'] = newbalanceOrig

    if 'oldbalanceDest' in input_data.columns:
        input_data['oldbalanceDest'] = oldbalanceDest

    if 'newbalanceDest' in input_data.columns:
        input_data['newbalanceDest'] = newbalanceDest

    # Handle encoded transaction type
    type_col = f"type_{transaction_type}"

    if type_col in input_data.columns:
        input_data[type_col] = 1

    # Prediction
    prediction = model.predict(input_data)[0]

    # Prediction Probability
    probability = model.predict_proba(
        input_data
    )[0][1]

    # =========================================
    # DISPLAY RESULT
    # =========================================

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(
            "❌ Fraudulent Transaction Detected"
        )
    else:
        st.success(
            "✅ Safe Transaction"
        )

    st.write(
        f"Fraud Probability: {probability:.2f}"
    )

    st.progress(float(probability))

# =========================================
# FOOTER
# =========================================

st.markdown("---")

st.caption(
    "Fraud Detection System using Machine Learning"
)