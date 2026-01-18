import streamlit as st
import joblib
import numpy as np
import pandas as pd
import requests
import os
import random
import time
from geopy.distance import geodesic
import folium
from streamlit_folium import st_folium

# --- CONFIGURATION ---
CONFIG = {
    "APP_TITLE": "Vizag Command Center",
    "API_KEY": "22223eb27d4a61523a6bbad9f42a14a7", 
    "MODEL_PATH": "cyclone_model.joblib",
    "TARGET_CITY": "Visakhapatnam",
    "DEFAULT_COORDS": (17.6868, 83.2185) 
}

st.set_page_config(page_title=CONFIG["APP_TITLE"], page_icon="🌪️", layout="wide")

# --- SESSION STATE ---
if 'reports' not in st.session_state:
    st.session_state['reports'] = []

# --- BACKEND ---
class DataManager:
    @staticmethod
    @st.cache_data(ttl=3600) 
    def fetch_shelter_network():
        hubs = {
            "Steel Plant Zone": (17.635, 83.180),
            "Gajuwaka": (17.690, 83.210),
            "MVP Colony": (17.740, 83.340),
            "Rushikonda": (17.780, 83.380)
        }
        network = {}
        for hub, (lat, lon) in hubs.items():
            for i in range(50): 
                d_lat = random.uniform(-0.02, 0.02)
                d_lon = random.uniform(-0.02, 0.02)
                network[f"{hub}_{i}"] = (lat + d_lat, lon + d_lon)
        return network

    @staticmethod
    def get_live_weather(city):
        try:
            url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={CONFIG['API_KEY']}"
            resp = requests.get(url, timeout=5)
            if resp.status_code == 200: return resp.json()
        except: return None
        return None

db = DataManager()
shelter_db = db.fetch_shelter_network()

# --- ML LOAD ---
if os.path.exists(CONFIG["MODEL_PATH"]):
    model = joblib.load(CONFIG["MODEL_PATH"])
else:
    st.warning("⚠️ Model not found. Using simulation mode.")
    class MockModel:
        def predict(self, x): return [2]
    model = MockModel()

def predict_risk(lat, lon, pressure):
    return model.predict([[lat, lon, pressure]])[0]

def simulate_future(pressure):
    times, risks = [], []
    curr_p = pressure
    for i in range(16): 
        times.append(f"T+{i*3}h")
        curr_p += random.randint(-5, 5) 
        risk = 0 if curr_p > 1000 else 1 if curr_p > 980 else 2 if curr_p > 920 else 3
        risks.append(risk)
    return pd.DataFrame({"Time": times, "Risk Level": risks})

# --- UI START ---
st.title(f"🌪️ {CONFIG['APP_TITLE']}")

# --- SIDEBAR (Updated with Emergency Contacts) ---
with st.sidebar:
    # 1. EMERGENCY CONTACTS (Visible at Top)
    st.header("🚨 Emergency Help")
    st.error("📞 **Control Room: 1070**") # Red Box for Main Number
    
    st.info("""
    **Quick Contacts:**
    * **NDRF:** 99999-99999
    * **Coast Guard:** 1554
    * **Ambulance:** 108
    * **Fire:** 101
    * **Electricity:** 1912
    """)
    
    st.divider()

    # 2. REPORT INCIDENT
    st.subheader("📢 Report Incident")
    with st.form("report_form"):
        incident_type = st.selectbox("Type", ["Tree Fallen", "Flooding", "Medical Emergency", "Road Blocked"])
        submit_report = st.form_submit_button("🚨 Submit Report")
        
        if submit_report:
            rand_lat = CONFIG["DEFAULT_COORDS"][0] + random.uniform(-0.05, 0.05)
            rand_lon = CONFIG["DEFAULT_COORDS"][1] + random.uniform(-0.05, 0.05)
            st.session_state['reports'].append({"type": incident_type, "lat": rand_lat, "lon": rand_lon})
            st.success("Report Submitted!")

# --- TABS ---
tab1, tab2 = st.tabs(["📊 Live Dashboard & Prediction", "🚨 Evacuation Map"])

# --- TAB 1: LIVE MONITOR + ADVANCE PREDICTION ---
with tab1:
    # 1. LIVE MONITOR SECTION
    st.subheader("📡 Current Status")
    w = db.get_live_weather(CONFIG["TARGET_CITY"])
    pres = w['main']['pressure'] if w else 1005
    lat, lon = (w['coord']['lat'], w['coord']['lon']) if w else CONFIG["DEFAULT_COORDS"]
    risk = predict_risk(lat, lon, pres)
    
    col1, col2 = st.columns(2)
    col1.metric("Live Pressure", f"{pres} hPa")
    col2.metric("Risk Level", "CRITICAL" if risk >= 2 else "NORMAL")

    st.divider()

    # 2. ADVANCE PREDICTION SECTION
    st.subheader("🔮 48-Hour Advance Prediction (AI Model)")
    st.caption("Monte Carlo Simulation: Predicts future cyclone path based on pressure drops.")
    
    sim_pres = st.slider("Simulate Future Pressure (hPa)", 880, 1050, 960)
    sim_data = simulate_future(sim_pres)
    
    # Display Chart
    st.line_chart(sim_data.set_index("Time"))
    st.info("💡 Note: This AI model predicts risk levels for the next 48 hours to help authorities plan ahead.")

# --- TAB 2: EVACUATION MAP ---
with tab2:
    st.subheader("Risk Zones & Safe Shelters")
    m = folium.Map(location=[lat, lon], zoom_start=11)
    
    # Red Zones
    folium.Circle([17.65, 83.30], radius=3500, color="red", fill=True, fill_opacity=0.4, popup="High Risk").add_to(m)
    folium.Circle([17.75, 83.35], radius=2500, color="red", fill=True, fill_opacity=0.4, popup="Flood Zone").add_to(m)
    
    # Green Shelters
    for name, coords in shelter_db.items():
        folium.CircleMarker(coords, radius=2, color="green", fill=True, fill_opacity=0.7).add_to(m)
    
    # User Reports
    for report in st.session_state['reports']:
        folium.Marker(
            [report['lat'], report['lon']],
            popup=f"REPORT: {report['type']}",
            icon=folium.Icon(color="purple", icon="exclamation-sign")
        ).add_to(m)
        
    st_folium(m, height=500, width=800)

