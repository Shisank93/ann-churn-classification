import streamlit as st
from src.predict import ChurnPredictor

# ==========================
# Page Configuration
# ==========================
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# ==========================
# Load Churn Predictor Pipeline
# ==========================
@st.cache_resource
def get_predictor():
    return ChurnPredictor()

try:
    predictor = get_predictor()
except Exception as e:
    st.error("⚠️ Failed to load the machine learning model or preprocessing artifacts.")
    st.info("Please make sure you have run the end-to-end pipeline training step: `python main.py`")
    st.exception(e)
    st.stop()

# ==========================
# Title
# ==========================
st.title("📊 Customer Churn Prediction")
st.write("Predict whether a customer is likely to leave the bank.")

# ==========================
# User Inputs
# ==========================
col1, col2 = st.columns(2)

with col1:
    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=900,
        value=650
    )
    
    geography = st.selectbox(
        "Geography",
        predictor.get_geography_categories()
    )
    
    gender = st.selectbox(
        "Gender",
        predictor.get_gender_categories()
    )
    
    age = st.slider(
        "Age",
        18,
        100,
        35
    )
    
    tenure = st.slider(
        "Tenure (Years)",
        0,
        10,
        5
    )

with col2:
    balance = st.number_input(
        "Account Balance ($)",
        min_value=0.0,
        value=0.0,
        format="%.2f"
    )
    
    num_of_products = st.slider(
        "Number of Products",
        1,
        4,
        1
    )
    
    has_cr_card = st.selectbox(
        "Has Credit Card",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )
    
    is_active_member = st.selectbox(
        "Is Active Member",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )
    
    estimated_salary = st.number_input(
        "Estimated Salary ($)",
        min_value=0.0,
        value=50000.0,
        format="%.2f"
    )

# ==========================
# Prediction
# ==========================
st.markdown("---")
if st.button("Predict Churn", type="primary", use_container_width=True):
    # Assemble raw feature dictionary
    input_features = {
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_of_products,
        "HasCrCard": has_cr_card,
        "IsActiveMember": is_active_member,
        "EstimatedSalary": estimated_salary
    }
    
    with st.spinner("Calculating probability..."):
        try:
            # Predict
            prob, is_churn = predictor.predict(input_features)
            
            # Output
            st.subheader("Prediction Result")
            st.metric(
                label="Churn Probability",
                value=f"{prob:.2%}"
            )
            
            if is_churn:
                st.error("⚠️ Customer is likely to churn.")
            else:
                st.success("✅ Customer is not likely to churn.")
        except Exception as e:
            st.error("An error occurred during prediction.")
            st.exception(e)