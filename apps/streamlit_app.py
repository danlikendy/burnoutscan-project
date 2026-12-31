"""Exercise the local API with a fixed synthetic record."""

import requests
import streamlit as st

st.title("BurnoutScan · Single request")
st.write("Synthetic input for testing the local API. No employee records are loaded.")
sample = dict(
    avg_sent=5.0,
    median_sent=5.0,
    max_sent=6.0,
    std_sent=1.0,
    active_days_x=3,
    night_ratio=0.0,
    weekend_ratio=0.0,
    avg_msgs_per_day=5.0,
    unique_recipients=2,
)
st.json(sample)
if st.button("Test local endpoint"):
    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict", json=sample, timeout=5
        )
        response.raise_for_status()
        st.json(response.json())
    except requests.RequestException:
        st.error("Check the local API and trusted model configuration.")
