# FileName: model_training.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
import joblib
import re

def clean_symptom(symptom):
    """Cleans and standardizes symptom strings."""
    symptom = symptom.strip().lower()
    symptom = re.sub(r'[^a-z0-9\s]', '', symptom)  # Remove special characters
    symptom = re.sub(r'\s+', ' ', symptom)  # Replace multiple spaces with single space
    return symptom

def train_and_save_model(file_path='dataset2.csv'):
    """
    Trains a RandomForestClassifier model on the disease dataset and saves it.
    """
    try:
        data = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found. Please ensure it's in the same directory.")
        return

    # Clean and split symptoms
    data['symptoms'] = data['symptoms'].apply(lambda x: [clean_symptom(s) for s in str(x).split(',') if s.strip()])

    # Get all unique symptoms
    all_symptoms = sorted(list(set([symptom for sublist in data['symptoms'] for symptom in sublist])))

    # Use MultiLabelBinarizer to create a one-hot encoded symptom matrix
    mlb = MultiLabelBinarizer()
    symptom_matrix = mlb.fit_transform(data['symptoms'])
    symptom_df = pd.DataFrame(symptom_matrix, columns=mlb.classes_)

    # Ensure all_symptoms are present in the DataFrame columns, add if missing
    for sym in all_symptoms:
        if sym not in symptom_df.columns:
            symptom_df[sym] = 0  # Add missing symptom columns with all zeros

    # Align columns to ensure consistency
    symptom_df = symptom_df[all_symptoms]

    X = symptom_df
    y = data['disease']

    # Train the model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    # Save the model and the list of all symptoms
    joblib.dump(model, 'disease_prediction_model.pkl')
    joblib.dump(all_symptoms, 'all_symptoms.pkl')

    print("Model trained and saved successfully as 'disease_prediction_model.pkl'.")
    print("All symptoms list saved successfully as 'all_symptoms.pkl'.")
    print(f"Total unique symptoms identified: {len(all_symptoms)}")
    print(f"Total diseases identified: {len(data['disease'].unique())}")

if __name__ == "__main__":
    train_and_save_model()
