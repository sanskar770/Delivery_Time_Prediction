import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model_pipeline.pkl")

st.set_page_config(page_title="Delivery Time Prediction")

st.title("🚚 Delivery Time Prediction")
st.write("Enter real-world order details")

distance = st.number_input("Distance (km)", min_value=0.1)
prep_time = st.number_input("Preparation Time (min)", min_value=1)
experience = st.number_input("Courier Experience (years)", min_value=0)

time_of_day = st.selectbox(
    "Time of Day",
    ["Morning", "Afternoon", "Evening", "Night"]
)

weather = st.selectbox(
    "Weather",
    ["Clear", "Rainy", "Stormy"]
)

traffic = st.selectbox(
    "Traffic Level",
    ["Low", "Medium", "High"]
)

vehicle = st.selectbox(
    "Vehicle Type",
    ["Bike", "Scooter", "Car"]
)

input_df = pd.DataFrame([{
    "distance_km": distance,
    "preparation_time_min": prep_time,
    "courier_experience_yrs": experience,
    "time_of_day": time_of_day,
    "weather": weather,
    "traffic_level": traffic,
    "vehicle_type": vehicle
}])

st.write("### Input Data")
st.write(input_df)

if st.button("Predict Delivery Time"):
    prediction = model.predict(input_df)[0]
    st.success(f"⏱ Estimated Delivery Time: **{prediction:.2f} minutes**")

