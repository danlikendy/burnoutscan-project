"""Check batch and single-row agreement without accepting employee files."""

import requests
import streamlit as st

st.title("BurnoutScan · Batch consistency")
st.write("Compare the same two synthetic records through both local endpoints.")
rows = [
    dict(
        avg_sent=n,
        median_sent=n,
        max_sent=n + 1,
        std_sent=1.0,
        active_days_x=3,
        night_ratio=0.0,
        weekend_ratio=0.0,
        avg_msgs_per_day=n,
        unique_recipients=2,
    )
    for n in (4, 7)
]
st.table(rows)


def request(path, payload):
    response = requests.post("http://127.0.0.1:8000/" + path, json=payload, timeout=5)
    response.raise_for_status()
    return response.json()


if st.button("Compare responses"):
    try:
        singles = [request("predict", row) for row in rows]
        batch = request("bulk_predict", rows)
        if singles == batch:
            st.success("Both calls returned the same rows in the same order.")
        else:
            st.error("Responses differ.")
    except requests.RequestException:
        st.error("Check the local API and trusted model configuration.")
