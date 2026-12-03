import joblib
import pandas as pd
import streamlit as st

st.title("Wheat Water Requirement Prediction")

# Load the trained model (cached so it loads only once)
@st.cache_resource
def load_model():
    return joblib.load("wheat_model (6).pkl")

model = load_model()

# Read the feature names directly from the trained model
features = list(model.feature_names_in_)

# Create one input box per feature
values = []
for f in features:
    if f == "das":
        # das = days after sowing, limited to the range seen in training
        v = st.number_input("das (days after sowing)", min_value=1, max_value=150, value=75, step=1)
    else:
        v = st.number_input(f, value=0.0)
    values.append(v)

if st.button("Predict"):
    data = pd.DataFrame([values], columns=features)
    result = model.predict(data)[0]
    st.success(f"Predicted water need: {result:.2f}")
