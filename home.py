import streamlit as st
import pandas as pd
import joblib
import re

# -------------------------
# Function to clean symptoms
# -------------------------
def clean_symptom(symptom):
    """Cleans and standardizes symptom strings."""
    symptom = symptom.strip().lower()
    symptom = re.sub(r'[^a-z0-9\s]', '', symptom)  # Remove special characters
    symptom = re.sub(r'\s+', '_', symptom)  # Replace spaces with underscores
    return symptom

# -------------------------
# Load model and data
# -------------------------
try:
    model = joblib.load('disease_prediction_model.pkl')
    all_symptoms = joblib.load('all_symptoms.pkl')
    data = pd.read_csv('dataset2.csv')  # Dataset with cures, doctors, risk, and home remedies
except FileNotFoundError:
    st.error("Model or symptom list not found. Please run 'model_training.py' first.")
    st.stop()

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="🩺 Disease Predictor", page_icon="🩺", layout="centered")
st.title("🩺 Advanced Disease Prediction System")
st.markdown("Select your symptoms below to predict possible diseases and get remedies.")

# Symptom input using multiselect with search
selected_symptoms = st.multiselect(
    "Select your symptoms:",
    options=sorted(all_symptoms),
    format_func=lambda x: x.replace("_", " ").title(),
    help="Start typing to search symptoms"
)

# Display selected symptoms
if selected_symptoms:
    st.markdown(f"**Selected Symptoms:** {', '.join([s.replace('_',' ').title() for s in selected_symptoms])}")

st.markdown("---")

# -------------------------
# Prediction Button
# -------------------------
if st.button("🔍 Predict Disease"):
    if not selected_symptoms:
        st.warning("⚠️ Please select at least one symptom to get a prediction.")
    else:
        # Prepare input for the model
        input_data = pd.DataFrame(0, index=[0], columns=all_symptoms)
        for symptom in selected_symptoms:
            if symptom in input_data.columns:
                input_data[symptom] = 1

        # Predict
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)

        # Show top 3 predictions
        top_n = 3
        proba_df = pd.DataFrame({
            "Disease": model.classes_,
            "Probability": prediction_proba[0]
        }).sort_values(by="Probability", ascending=False).head(top_n)

        st.subheader("🔮 Top Disease Predictions:")
        for _, row in proba_df.iterrows():
            st.write(f"**{row['Disease'].replace('_',' ').title()}** - {row['Probability']*100:.2f}%")

        # Detailed info for the most probable disease
        st.subheader("📋 Most Likely Disease Information:")
        disease_info = data[data['disease'].str.lower() == prediction.lower()]

        if not disease_info.empty:
            st.success(f"**Predicted Disease:** {prediction.replace('_',' ').title()}")
            st.info(f"**Confidence:** {prediction_proba[0][model.classes_.tolist().index(prediction)]*100:.2f}%")

            st.write(f"**Cures/Treatments:** {disease_info['cures'].iloc[0].strip()}")
            st.write(f"**Recommended Doctor:** {disease_info['doctor'].iloc[0].strip()}")

            # Display home remedies if available
            home_remedies = disease_info['home_remedies'].iloc[0].strip()
            if home_remedies:
                st.write(f"**Home Remedies:** {home_remedies}")
            else:
                st.info("ℹ️ No home remedies available for this disease.")

            # Color-coded risk level
            risk = disease_info['risk level'].iloc[0].strip().lower()
            if risk == "high":
                st.error(f"**Risk Level:** {risk.title()}")
            elif risk == "medium":
                st.warning(f"**Risk Level:** {risk.title()}")
            else:
                st.success(f"**Risk Level:** {risk.title()}")
        else:
            st.info("ℹ️ No additional information found for this disease.")

st.markdown("---")
st.markdown(
    "⚠️ **Disclaimer:** This tool is for informational purposes only and should not replace professional medical advice. "
    "Consult a healthcare professional for diagnosis and treatment."
)
