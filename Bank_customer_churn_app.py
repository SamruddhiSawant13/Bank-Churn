import streamlit as st
import numpy as np
import pickle

# Load trained model and scaler
loaded_model = pickle.load(open('trained_model_bank_customer_churn.pkl', 'rb'))
loaded_scaler = pickle.load(open('scaler_bank_customer_churn.pkl', 'rb'))

# Label encoding mappings (same as used during training)
Geography_mapping = {'France': 0, 'Germany': 1, 'Spain': 2}
Gender_mapping = {'Female': 0, 'Male': 1}


# Prediction function
def Bank_Customer_Churn_function(input_data):
    # Separate numerical and categorical inputs
    numerical_features = input_data[:8]  # 	CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary
    categorical_features = input_data[8:]  # Geography, Gender

    # Scale numerical features
    numerical_array = np.asarray(numerical_features).reshape(1, -1)
    numerical_scaled = loaded_scaler.transform(numerical_array)

    # Combine scaled numerical with categorical features
    final_input = np.hstack((numerical_scaled, np.asarray(categorical_features).reshape(1, -1)))

    # Predict

    prediction = loaded_model.predict(final_input)

    if prediction[0] == 1:
        return " This customer is  leave the bank."
    else:
        return " This customer is Not  Churn."
    


# Streamlit App
def main():
    st.title("Bank Customer Churn Prediction Web App")

    # Numerical Inputs
    CreditScore = st.number_input("Credit Score: ")
    Age = st.number_input("Age of Customer: ")
    Tenure = st.number_input("Number of years the customer has been with the bank: ")
    Balance = st.number_input("Account balance of the customer: ")
    NumOfProducts = st.number_input("Number of bank products customer uses: ")
    HasCrCard = st.selectbox("Has Credit Card?", [0, 1])
    IsActiveMember = st.selectbox("Is Active Member?", [0, 1])
    EstimatedSalary = st.number_input("Estimated annual salary of the customer: ")


    # Categorical Inputs
    Geography_input = st.selectbox("Geography of House:", list(Geography_mapping.keys()))
    Gender_input = st.selectbox("Gender of Customer:", list(Gender_mapping.keys()))
    

    # Convert categorical inputs to numeric labels
    Geography = Geography_mapping[Geography_input]
    Gender = Gender_mapping[Gender_input]
    

    # Predict Button
    if st.button("Predict Bank Customer Churn"):
        input_list = [CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, Geography, Gender]
        result = Bank_Customer_Churn_function(input_list)
        st.success(result)


if __name__ == '__main__':
    main()
