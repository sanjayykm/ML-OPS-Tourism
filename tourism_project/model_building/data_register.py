# Registers the dataset that is version-controlled in the GitHub repo.
# The CSV lives in tourism_project/data/, so registering it means checking it is there
# and has every column the rest of the pipeline needs. Any problem stops the workflow here.
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "tourism.csv"

EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]

# Step 1: Check the dataset file is in the repo
if not DATA_PATH.exists():
    sys.exit(f"Dataset not found at {DATA_PATH}. Upload tourism.csv to tourism_project/data/ and push it.")

df = pd.read_csv(DATA_PATH)

# Step 2: Check the schema
missing_columns = [col for col in EXPECTED_COLUMNS if col not in df.columns]
if missing_columns:
    sys.exit(f"Dataset is missing expected columns: {missing_columns}")
if df.empty:
    sys.exit("Dataset has no rows.")

# Step 3: Print a short summary for the workflow log
print(f"Dataset registered: {DATA_PATH.relative_to(PROJECT_DIR.parent)}")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("Target distribution (ProdTaken):")
print(df["ProdTaken"].value_counts().to_string())
null_counts = df[EXPECTED_COLUMNS].isna().sum()
print("Missing values per column:")
print(null_counts[null_counts > 0].to_string() if null_counts.any() else "None")
