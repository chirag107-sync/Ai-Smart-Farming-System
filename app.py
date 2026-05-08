
import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import requests   

st.set_page_config(page_title="AI Smart Farming Dashboard", layout="wide")

st.title(" Smart Farming Dashboard")
st.write("Crop recommendation, soil monitoring and yield prediction system")

if not os.path.exists("crop_model.pkl"):
    st.error("Crop model not found! Please run train_model.py first.")
    st.stop()

if not os.path.exists("yield_model.pkl"):
    st.warning("Yield model not found. Crop yield prediction will be disabled.")

crop_model = joblib.load("crop_model.pkl")

yield_model = None
if os.path.exists("yield_model.pkl"):
    yield_model = joblib.load("yield_model.pkl")

API_KEY = "e8d6e7f6e5d5d2d370a6f42213958eec"  
city = st.sidebar.text_input("Enter City", "Delhi")

def get_weather(city):
    try:
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
        response = requests.get(url).json()

        if response.get("main"):
            temp = response["main"]["temp"]
            humidity = response["main"]["humidity"]
            rainfall = response.get("rain", {}).get("1h", 0)
            return temp, humidity, rainfall
    except:
        pass
    return None, None, None

temp_api, humidity_api, rainfall_api = get_weather(city)

use_api = st.sidebar.checkbox(" Use Live Weather Data")

st.sidebar.header(" Soil & Weather Inputs")

N = st.sidebar.number_input("Nitrogen (N)", 0, 200, 90)
P = st.sidebar.number_input("Phosphorus (P)", 0, 200, 42)
K = st.sidebar.number_input("Potassium (K)", 0, 200, 43)

if use_api and temp_api is not None:
    temperature = temp_api
    humidity = humidity_api
    rainfall = rainfall_api
    st.sidebar.success(" Live weather data loaded")
else:
    temperature = st.sidebar.number_input("Temperature (°C)", 0.0, 50.0, 25.0)
    humidity = st.sidebar.number_input("Humidity (%)", 0.0, 100.0, 60.0)
    rainfall = st.sidebar.number_input("Rainfall (mm)", 0.0, 500.0, 100.0)

ph = st.sidebar.number_input("Soil pH", 0.0, 14.0, 6.5)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(" Temperature", f"{temperature} °C")

with col2:
    st.metric(" Humidity", f"{humidity}%")

with col3:
    st.metric(" Rainfall", f"{rainfall} mm")

st.divider()

st.subheader("Soil Health Dashboard")

soil_data = {
    "Nitrogen": N,
    "Phosphorus": P,
    "Potassium": K
}

fig, ax = plt.subplots()
ax.bar(soil_data.keys(), soil_data.values())
ax.set_xlabel("Nutrients")
ax.set_ylabel("Value")
ax.set_title("Soil Nutrient Levels")

st.pyplot(fig)

st.subheader(" Soil Condition")

if ph < 5.5:
    st.warning("Soil is acidic")
elif ph > 7.5:
    st.warning("Soil is alkaline")
else:
    st.success("Soil pH is optimal for most crops")

st.divider()

st.subheader(" Weather Trends")

weather_data = {
    "Temperature": [temperature-2, temperature-1, temperature],
    "Humidity": [humidity-5, humidity-2, humidity],
    "Rainfall": [rainfall-10, rainfall-5, rainfall]
}

weather_df = pd.DataFrame(weather_data)

fig2, ax2 = plt.subplots()
weather_df.plot(ax=ax2)
ax2.set_title("Weather Trend Simulation")
ax2.set_ylabel("Value")

st.pyplot(fig2)

st.divider()

st.subheader(" Irrigation Alert System")

if rainfall < 50 and humidity < 40:
    st.error(" Low rainfall detected. Irrigation recommended.")
elif rainfall < 80:
    st.warning(" Moderate rainfall. Monitor soil moisture.")
else:
    st.success(" Sufficient rainfall. Irrigation not required.")

st.divider()

st.subheader(" Crop Recommendation")

if st.button("Predict Crop"):

    input_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]],
                              columns=['N','P','K','temperature','humidity','ph','rainfall'])

    prediction = crop_model.predict(input_data)[0]

    st.success(f"Recommended Crop: {prediction}")

    st.subheader(" Crop Prediction Probability")

    probabilities = crop_model.predict_proba(input_data)[0]
    crop_names = crop_model.classes_

    prob_df = pd.DataFrame({
        "Crop": crop_names,
        "Probability": probabilities
    }).sort_values(by="Probability", ascending=False)

    fig3, ax3 = plt.subplots()
    ax3.barh(prob_df["Crop"], prob_df["Probability"])
    ax3.set_xlabel("Probability")
    ax3.set_title("Crop Prediction Chances")

    st.pyplot(fig3)

    if yield_model is not None:

        st.subheader(" Crop Yield Prediction")

        yield_prediction = yield_model.predict(input_data)[0]

        st.success(f"Predicted Yield: {round(yield_prediction,2)} tons/hectare")

        fig4, ax4 = plt.subplots()
        ax4.bar(["Predicted Yield"], [yield_prediction])
        ax4.set_ylabel("Tons per Hectare")
        ax4.set_title(" Estimated Crop Yield")

        st.pyplot(fig4)

st.divider()