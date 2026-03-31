import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import os
from src.utils import load_config

# Set up page configurations
st.set_page_config(page_title="ClimateVision (Microsoft Elevate)", layout="wide", page_icon="🌎")

# Page Content
st.title("🌎 ClimateVision: Real-time Analysis & Forecasting")
st.markdown("---")

# Load Configuration and Data
config = load_config()

@st.cache_data
def load_data():
    global_df = pd.read_csv(config["global_data_path"])
    delhi_train = pd.read_csv(config["delhi_train_path"])
    delhi_test = pd.read_csv(config["delhi_test_path"])
    risk_df = pd.read_csv("data/high_risk_zones.csv")
    return global_df, delhi_train, delhi_test, risk_df

# Sidebar Navigation
choice = st.sidebar.selectbox("Go to:", ["Global Dashboard", "Global AI Predictor", "Regional Forecast (Delhi)", "Risk Discovery"])

# 1. Global Dashboard
if choice == "Global Dashboard":
    st.subheader("Global Temperature Trend Analysis")
    global_df, _, _, _ = load_data()
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Average Temperature (Global)", f"{global_df['Avg Temperature (°C)'].mean():.2f}°C")
    col2.metric("Mean CO2 Emissions", f"{global_df['CO2 Emissions (Tons/Capita)'].mean():.2f} Tons")
    col3.metric("Mean Sea Level Rise", f"{global_df['Sea Level Rise (mm)'].mean():.2f} mm")
    
    st.markdown("---")
    fig = px.scatter(global_df, x="CO2 Emissions (Tons/Capita)", y="Avg Temperature (°C)", 
                     color="Country", size="Sea Level Rise (mm)", 
                     title="Relationship between CO2 and Temperature by Country")
    st.plotly_chart(fig, use_container_width=True)
    
    trend_fig = px.line(global_df.groupby("Year")["Avg Temperature (°C)"].mean().reset_index(), 
                        x="Year", y="Avg Temperature (°C)", title="Historical Average Temperature Trend")
    st.plotly_chart(trend_fig, use_container_width=True)

# 2. Global AI Predictor
elif choice == "Global AI Predictor":
    st.subheader("🌍 Predict Future Temperature (Global Model)")
    st.markdown("Adjust environmental factors to see the predicted global temperature.")
    
    if os.path.exists("models/global_temp_model.pkl"):
        col1, col2 = st.columns(2)
        with col1:
            year = st.number_input("Year", 2025, 2100, 2025)
            country_id = st.number_input("Country ID", 0, 20, 1) # Placeholder ID
            co2 = st.slider("CO2 (Tons/Capita)", 0.0, 30.0, 5.0)
            sea = st.slider("Sea Level Rise (mm)", 0.0, 10.0, 3.0)
        with col2:
            rain = st.slider("Rainfall (mm)", 500, 3000, 1200)
            pop = st.number_input("Population", 10_000, 2_000_000_000, 50_000_000)
            renew = st.slider("Renewable Energy (%)", 0.0, 100.0, 20.0)
            events = st.slider("Extreme Events", 0, 20, 5)
            forest = st.slider("Forest Area (%)", 0.0, 100.0, 30.0)

        # Standardizing order to match src/train_global.py features
        # Features: Year,Country,CO2 Emissions (Tons/Capita),Sea Level Rise (mm),Rainfall (mm),Population,Renewable Energy (%),Extreme Weather Events,Forest Area (%)
        try:
            model = joblib.load("models/global_temp_model.pkl")
            input_df = pd.DataFrame([[year, country_id, co2, sea, rain, pop, renew, events, forest]], 
                                    columns=["Year", "Country", "CO2 Emissions (Tons/Capita)", "Sea Level Rise (mm)", "Rainfall (mm)", "Population", "Renewable Energy (%)", "Extreme Weather Events", "Forest Area (%)"])
            pred = model.predict(input_df)
            st.metric("Predicted Global Average Temperature", f"{pred[0]:.2f}°C")
        except Exception as e:
            st.error(f"Prediction Error: {e}")
    else:
        st.warning("Global model file not found. Please run the training pipeline first.")

# 3. Regional Forecast
elif choice == "Regional Forecast (Delhi)":
    st.subheader("Delhi Temperature Forecasting (Random Forest Regression)")
    _, delhi_train, delhi_test, _ = load_data()
    combined_delhi = pd.concat([delhi_train, delhi_test])
    combined_delhi["date"] = pd.to_datetime(combined_delhi["date"])
    
    st.line_chart(data=combined_delhi, x="date", y="meantemp")
    
    if os.path.exists("models/delhi_temp_model.pkl"):
        st.info("Predicting Future Delhi Temperature from Inputs:")
        humidity = st.slider("Humidity (%)", 10, 100, 50)
        wind_speed = st.slider("Wind Speed (km/h)", 0, 50, 10)
        pressure = st.slider("Mean Pressure (hPa)", 950, 1050, 1010)
        
        try:
            model = joblib.load("models/delhi_temp_model.pkl")
            new_data = pd.DataFrame([[2026, 4, 1, humidity, wind_speed, pressure]], 
                                    columns=["year", "month", "day", "humidity", "wind_speed", "meanpressure"])
            pred = model.predict(new_data)
            st.success(f"Predicted Delhi Temperature: {pred[0]:.2f}°C")
        except Exception as e:
            st.error("Error loading Delhi model.")

# 4. Risk Discovery
elif choice == "Risk Discovery":
    st.subheader("⚠️ High-Risk Zone Identification (Anomaly Detection)")
    _, _, _, risk_df = load_data()
    anomalies = risk_df[risk_df["Risk_Alert"] == -1]
    st.write(f"Identified {len(anomalies)} high-risk data points across the dataset.")
    
    fig = px.histogram(risk_df, x="Country", color="Risk_Alert", barmark="group", 
                       title="Anomalies identified by Country")
    st.plotly_chart(fig, use_container_width=True)
    st.table(anomalies.head(10))

# Footer
st.markdown("---")
st.caption("Developed for ClimateVision (Microsoft Elevate) project.")
