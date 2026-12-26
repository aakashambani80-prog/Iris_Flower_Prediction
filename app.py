
import streamlit as st
import pickle
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Iris Flower Prediction",
    page_icon="🌸",
    layout="centered"
)

# Application title
st.title("🌸 Iris Flower Prediction")
st.write("Enter flower measurements to predict its species.")

# Load trained model
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

model = load_model()

# Input features
st.subheader("Enter Flower Measurements")

sepal_length = st.number_input(
    "Sepal Length (cm)", min_value=0.0, value=5.1
)

sepal_width = st.number_input(
    "Sepal Width (cm)", min_value=0.0, value=3.5
)

petal_length = st.number_input(
    "Petal Length (cm)", min_value=0.0, value=1.4
)

petal_width = st.number_input(
    "Petal Width (cm)", min_value=0.0, value=0.2
)

# Prediction button
if st.button("Predict Flower Species"):

    # Convert input into 2D array
    input_data = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    # Predict
    prediction = model.predict(input_data)

    # Iris class names
    iris_classes = [
        "Setosa",
        "Versicolor",
        "Virginica"
    ]

    predicted_species = iris_classes[int(prediction[0])]

    st.success(f"Predicted Flower: {predicted_species}")

    # # Prediction probability (if supported)
    # if hasattr(model, "predict_proba"):
    #     probabilities = model.predict_proba(input_data)

    #     st.subheader("Prediction Probabilities")

    #     for name, probability in zip(
    #         iris_classes, probabilities[0]
    #     ):
    #         st.write(f"{name}: {probability * 100:.2f}%")
    #         st.progress(float(probability))
