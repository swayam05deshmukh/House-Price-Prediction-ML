
import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("house_price_model.pkl")

# Load feature columns
model_columns = joblib.load("model_columns.pkl")

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# Application heading
st.title("🏠 House Price Prediction System")

st.write(
    "Enter the details of your house to predict its estimated price."
)

st.divider()

# User input fields
st.subheader("Enter House Details")

area = st.number_input(
    "Area (in square feet)",
    min_value=100,
    max_value=10000,
    value=1500
)

bedrooms = st.number_input(
    "Number of Bedrooms",
    min_value=1,
    max_value=10,
    value=3
)

bathrooms = st.number_input(
    "Number of Bathrooms",
    min_value=1,
    max_value=10,
    value=2
)

stories = st.number_input(
    "Number of Stories",
    min_value=1,
    max_value=5,
    value=2
)

# Additional categorical inputs
mainroad = st.selectbox("Main Road Access", ["yes", "no"])
guestroom = st.selectbox("Guest Room", ["yes", "no"])
basement = st.selectbox("Basement", ["yes", "no"])
hotwaterheating = st.selectbox("Hot Water Heating", ["yes", "no"])
airconditioning = st.selectbox("Air Conditioning", ["yes", "no"])
parking = st.number_input(
    "Number of Parking Spaces",
    min_value=0,
    max_value=5,
    value=1
)
prefarea = st.selectbox("Preferred Area", ["yes", "no"])
furnishingstatus = st.selectbox(
    "Furnishing Status",
    ["furnished", "semi-furnished", "unfurnished"]
)

# Prepare input data
input_data = pd.DataFrame([{
    "area": area,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "stories": stories,
    "mainroad": mainroad,
    "guestroom": guestroom,
    "basement": basement,
    "hotwaterheating": hotwaterheating,
    "airconditioning": airconditioning,
    "parking": parking,
    "prefarea": prefarea,
    "furnishingstatus": furnishingstatus
}])

# Convert categorical values into numerical columns
input_data = pd.get_dummies(input_data, drop_first=True, dtype=int)

# Match the model's training columns
input_data = input_data.reindex(
    columns=model_columns,
    fill_value=0
)

# Prediction button
if st.button("Predict House Price"):
    prediction = model.predict(input_data)

    st.success(
        f"Estimated House Price: ₹ {prediction[0]:,.2f}"
    )
