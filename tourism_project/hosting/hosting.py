# Pre-deployment check, run by the deploy-hosting job before the model is committed.
# Streamlit Community Cloud serves tourism_project/deployment/app.py straight from the
# GitHub repo and redeploys when that folder changes, so there is nothing to upload here.
# This script makes sure the new model loads and accepts the exact input the app sends.
# If it fails, the workflow stops and the live app keeps the previous model.
import sys
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parents[1] / "deployment" / "best_tourism_model_v1.joblib"

model = joblib.load(MODEL_PATH)

# One row in the same format app.py builds from the form
sample = pd.DataFrame([{
    'Age': 35,
    'TypeofContact': "Self Enquiry",
    'CityTier': 1,
    'DurationOfPitch': 15,
    'Occupation': "Salaried",
    'Gender': "Male",
    'NumberOfPersonVisiting': 3,
    'NumberOfFollowups': 4,
    'ProductPitched': "Basic",
    'PreferredPropertyStar': 3,
    'MaritalStatus': "Married",
    'NumberOfTrips': 2,
    'Passport': 1,
    'PitchSatisfactionScore': 3,
    'OwnCar': 1,
    'NumberOfChildrenVisiting': 1,
    'Designation': "Executive",
    'MonthlyIncome': 20000
}])

# The app sends text categories; stop if the model was trained on different values
encoder = model.named_steps["columntransformer"].named_transformers_["onehotencoder"]
for column, known_values in zip(encoder.feature_names_in_, encoder.categories_):
    value = sample[column].iloc[0]
    if value not in list(known_values):
        sys.exit(f"Model does not recognise {column}={value!r}. Known values: {list(known_values)}")

probability = model.predict_proba(sample)[0][1]
print(f"Loaded {MODEL_PATH.name}; sample purchase probability: {probability:.2%}")
print("Pre-deployment check passed.")
