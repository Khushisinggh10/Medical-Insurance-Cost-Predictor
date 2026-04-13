import streamlit as st
import pandas as pd
import pickle
import time

# Page config
st.set_page_config(page_title="Insurance Predictor", page_icon="💊", layout="wide")

# Background + styling
st.markdown("""
    <style>
    .stApp {
        background-image: linear-gradient(rgba(255,255,255,0.92), rgba(255,255,255,0.92)),
        url("https://images.unsplash.com/photo-1580281657527-47b64c6b8d9c");
        background-size: cover;
        background-position: center;
    }

    .title {
        text-align: center;
        font-size: 42px;
        font-weight: bold;
        color: #2c3e50;
    }

    .subtitle {
        text-align: center;
        color: #555;
        margin-bottom: 20px;
    }

    .stButton>button {
        background: linear-gradient(90deg, #4CAF50, #2ecc71);
        color: white;
        border-radius: 12px;
        height: 3em;
        font-size: 18px;
        border: none;
    }

    .result-box {
        background: #4CAF50;
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        color: white;
        font-size: 24px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Load model
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Title
st.markdown('<div class="title">💊 Medical Insurance Cost Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered health cost estimation</div>', unsafe_allow_html=True)

st.divider()

# Layout
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=100, value=25)
    bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, value=22.0)
    children = st.number_input("Children", min_value=0, max_value=5, value=0)

with col2:
    sex = st.selectbox("Sex", ["male", "female"])
    smoker = st.selectbox("Smoker", ["yes", "no"])
    region = st.selectbox("Region", ["northwest", "northeast", "southeast", "southwest"])

# Encoding
sex_male = 1 if sex == "male" else 0
smoker_yes = 1 if smoker == "yes" else 0
region_northwest = 1 if region == "northwest" else 0
region_southeast = 1 if region == "southeast" else 0
region_southwest = 1 if region == "southwest" else 0

input_data = pd.DataFrame([[age, bmi, children, sex_male, smoker_yes,
                            region_northwest, region_southeast, region_southwest]])

input_data = scaler.transform(input_data)

st.divider()

# Prediction with popup
if st.button("🚀 Predict Insurance Cost"):

    with st.spinner("🔍 Analyzing your health data... Please wait"):
        time.sleep(2)  # simulate loading

        prediction = model.predict(input_data)

    st.balloons()

    st.markdown(f"""
        <div class="result-box">
            💰 Estimated Cost: ₹ {round(prediction[0], 2)}
        </div>
    """, unsafe_allow_html=True)