# for data manipulation
import pandas as pd
# for file paths
from pathlib import Path
# for splitting the data
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "tourism.csv"
# The workflow uploads this folder as an artifact for the model-training job
SPLIT_DIR = PROJECT_DIR / "data" / "splits"

# Load the dataset from the repository's data folder
df = pd.read_csv(DATA_PATH)
print("Dataset loaded successfully.")
print(f"Shape: {df.shape}")

# --- Data Cleaning ---

# Drop the unnamed index column (if present) and CustomerID (unique identifier)
drop_cols = [col for col in df.columns if col.startswith("Unnamed")] + ["CustomerID"]
df = df.drop(columns=drop_cols, errors="ignore")

# Fix inconsistent Gender values ('Fe Male' -> 'Female')
df["Gender"] = df["Gender"].replace("Fe Male", "Female")

# Categorical columns stay as text. The training pipeline one-hot encodes them, and the
# Streamlit app sends the same text values, so training and serving see the same inputs.

print("Data cleaning completed.")

# Define target variable
target_col = "ProdTaken"

# Split into X (features) and y (target)
X = df.drop(columns=[target_col])
y = df[target_col]

# Perform train-test split (80% train, 20% test)
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Train set size: {Xtrain.shape[0]}, Test set size: {Xtest.shape[0]}")

# Save the split datasets for the next job
SPLIT_DIR.mkdir(parents=True, exist_ok=True)
Xtrain.to_csv(SPLIT_DIR / "Xtrain.csv", index=False)
Xtest.to_csv(SPLIT_DIR / "Xtest.csv", index=False)
ytrain.to_csv(SPLIT_DIR / "ytrain.csv", index=False)
ytest.to_csv(SPLIT_DIR / "ytest.csv", index=False)
print(f"Train and test splits saved to {SPLIT_DIR.relative_to(PROJECT_DIR.parent)}")
