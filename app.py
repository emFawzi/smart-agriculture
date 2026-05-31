import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("model_tanaman.pkl")
scaler = joblib.load("scaler.pkl")

# Konfigurasi halaman
st.set_page_config(
    page_title="Smart Agriculture",
    page_icon="🌱",
    layout="centered"
)

st.title("🌱 Smart Agriculture")
st.write("Prediksi Tanaman Berdasarkan Kondisi Tanah")

st.markdown("---")

# Input
N = st.number_input("Nitrogen (N)", min_value=0.0)

P = st.number_input("Phosphorus (P)", min_value=0.0)

K = st.number_input("Potassium (K)", min_value=0.0)

temperature = st.number_input(
    "Temperature (°C)",
    min_value=0.0
)

humidity = st.number_input(
    "Humidity (%)",
    min_value=0.0
)

ph = st.number_input(
    "pH Tanah",
    min_value=0.0
)

rainfall = st.number_input(
    "Rainfall (mm)",
    min_value=0.0
)

# Tombol Prediksi
if st.button("Prediksi Tanaman"):

    data = pd.DataFrame(
        [[
            N,
            P,
            K,
            temperature,
            humidity,
            ph,
            rainfall
        ]],
        columns=[
            "N",
            "P",
            "K",
            "temperature",
            "humidity",
            "ph",
            "rainfall"
        ]
    )

    data_scaled = scaler.transform(data)

    hasil = model.predict(data_scaled)

    st.success(
        f"Tanaman yang direkomendasikan: {hasil[0]}"
    )