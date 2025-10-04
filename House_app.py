import streamlit as st
import numpy as np
import pickle

# Load trained model and scaler
loaded_model = pickle.load(open('trained_model_house.pkl', 'rb'))
loaded_scaler = pickle.load(open('scaler_house.pkl', 'rb'))

# Label encoding mappings (same as used during training)
location_mapping = {'Downtown': 0, 'Rural': 1, 'Suburban': 2, 'Urban': 3}
condition_mapping = {'Excellent': 0, 'Fair': 1, 'Good': 2, 'Poor': 3}
garage_mapping = {'No': 0, 'Yes': 1}

# Prediction function
def House_price_function(input_data):
    # Separate numerical and categorical inputs
    numerical_features = input_data[:5]  # Area, Bedrooms, Bathrooms, Floors, YearBuilt
    categorical_features = input_data[5:]  # Location, Condition, Garage

    # Scale numerical features
    numerical_array = np.asarray(numerical_features).reshape(1, -1)
    numerical_scaled = loaded_scaler.transform(numerical_array)

    # Combine scaled numerical with categorical features
    final_input = np.hstack((numerical_scaled, np.asarray(categorical_features).reshape(1, -1)))

    # Predict
    prediction = loaded_model.predict(final_input)
    return f"The estimated House Price is: ${prediction[0]:,.2f}"


# Streamlit App
def main():
    st.title("House Price Prediction Web App")

    # Numerical Inputs
    Area = st.number_input("Area of House (in sqft): ", min_value=100, max_value=10000, step=1)
    Bedrooms = st.number_input("Number of Bedrooms: ", min_value=1, max_value=10, step=1)
    Bathrooms = st.number_input("Number of Bathrooms: ", min_value=1, max_value=10, step=1)
    Floors = st.number_input("Number of Floors: ", min_value=1, max_value=5, step=1)
    YearBuilt = st.number_input("Built Year of House: ", min_value=1800, max_value=2025, step=1)

    # Categorical Inputs
    Location_input = st.selectbox("Location of House:", list(location_mapping.keys()))
    Condition_input = st.selectbox("Condition of House:", list(condition_mapping.keys()))
    Garage_input = st.selectbox("Garage:", list(garage_mapping.keys()))

    # Convert categorical inputs to numeric labels
    Location = location_mapping[Location_input]
    Condition = condition_mapping[Condition_input]
    Garage = garage_mapping[Garage_input]

    # Predict Button
    if st.button("Predict House Price"):
        input_list = [Area, Bedrooms, Bathrooms, Floors, YearBuilt, Location, Condition, Garage]
        result = House_price_function(input_list)
        st.success(result)


if __name__ == '__main__':
    main()
