import streamlit as st
import pandas as pd
import pickle
from tensorflow.keras.models import load_model

# load the trained model and preprocessors
model = load_model('./churn_model.keras')
with open('./label_encoder_gender.pkl', 'rb') as fp:
    le_gender = pickle.load(fp)
with open('./onehot_encoder_geography.pkl', 'rb') as fp:
    ohe = pickle.load(fp)
with open('./standard_scaler.pkl', 'rb') as fp:
    scaler = pickle.load(fp)

# Streamlit app
st.title("Customer Churn Prediction")
st.write("Enter customer details to predict churn probability.")

# Input fields
creditScore = st.number_input("Credit Score", min_value=300, max_value=900, value=600)
geography = st.selectbox("Geography", ohe.categories_[0])
gender = st.selectbox("Gender", le_gender.classes_)
age = st.slider("Age", 18, 100, 25)
tenure = st.slider("Tenure (years)", 0, 10, 3)
balance = st.number_input("Balance", value=0.0)
number_of_products = st.slider("Number of Products", 1, 4, 2)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])
estimated_salary = st.number_input("Estimated Salary", value=10000.0)


# Prepare Input data
input_data = pd.DataFrame({
    'CreditScore': [creditScore],
    'Gender': [le_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [number_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

# Collect geography data
onehot_encoded = ohe.transform([[geography]])
geo_encoded_df = pd.DataFrame(onehot_encoded, columns=ohe.get_feature_names_out(['Geography']))
input_data = pd.concat([input_data, geo_encoded_df], axis=1)

# Scaling the input data
input_data_scaled = scaler.transform(input_data)

# Predicting the input data
if st.button("Predict Churn"):
    prediction = model.predict(input_data_scaled)
    if prediction[0][0] > 0.5:
        # st.write("The customer is likely to churn.")
        st.error("The customer is likely to churn.")
    else:
        # st.write("The customer is likely to stay.")
        st.success("The customer is likely to stay.")
