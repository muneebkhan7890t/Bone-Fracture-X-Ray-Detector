import streamlit as st
from predict import predict
from report_generator import generate_report
from PIL import Image
import os

st.title("🩺 Medical AI Diagnosis Assistant")

uploaded_file = st.file_uploader("Upload X-ray / MRI", type=["jpg", "png"])

if uploaded_file:
    file_path = os.path.join("temp.jpg")
    
    with open(file_path, "wb") as f:
        f.write(uploaded_file.read())

    st.image(uploaded_file, caption="Uploaded Image")

    result = predict(file_path)
    st.subheader(f"Prediction: {result}")

    report = generate_report(result)
    st.subheader("Generated Report")
    st.write(report)