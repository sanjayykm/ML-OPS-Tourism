# for data manipulation
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
# for model training, tuning, and evaluation
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report
# for model serialization
import joblib
# for file paths and environment variables
import os
from pathlib import Path
# for experiment tracking
import mlflow

PROJECT_DIR = Path(__file__).resolve().parents[1]
# Produced by prep.py and downloaded from the data-prep job's artifact
SPLIT_DIR = PROJECT_DIR / "data" / "splits"
# The workflow commits this file to the repo, and the Streamlit app loads it from there
MODEL_PATH = PROJECT_DIR / "deployment" / "best_tourism_model_v1.joblib"

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("Tourism_Package_Prediction")

# Step 1: Load train and test splits
Xtrain = pd.read_csv(SPLIT_DIR / "Xtrain.csv")
Xtest = pd.read_csv(SPLIT_DIR / "Xtest.csv")
ytrain = pd.read_csv(SPLIT_DIR / "ytrain.csv").squeeze("columns")
ytest = pd.read_csv(SPLIT_DIR / "ytest.csv").squeeze("columns")

# Step 2: Define numeric and categorical features
numeric_features = [
    'Age', 'DurationOfPitch', 'NumberOfPersonVisiting',
    'NumberOfFollowups', 'PreferredPropertyStar', 'NumberOfTrips',
    'PitchSatisfactionScore', 'MonthlyIncome', 'NumberOfChildrenVisiting'
]

categorical_features = [
    'TypeofContact', 'CityTier', 'Occupation', 'Gender',
    'MaritalStatus', 'ProductPitched', 'Passport', 'OwnCar', 'Designation'
]

# Handle class imbalance
class_weight = ytrain.value_counts().values[0] / ytrain.value_counts().values[1]

# Define preprocessing steps
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown='ignore'), categorical_features)
)

# Define base XGBoost Classifier
xgb_model = xgb.XGBClassifier(scale_pos_weight=class_weight, random_state=42)

# Step 3: Define hyperparameter grid for tuning
param_grid = {
    'xgbclassifier__n_estimators': [50, 75, 100],
    'xgbclassifier__max_depth': [2, 3, 4],
    'xgbclassifier__colsample_bytree': [0.4, 0.5, 0.6],
    'xgbclassifier__colsample_bylevel': [0.4, 0.5, 0.6],
    'xgbclassifier__learning_rate': [0.01, 0.05, 0.1],
    'xgbclassifier__reg_lambda': [0.4, 0.5, 0.6],
}

# Build model pipeline
model_pipeline = make_pipeline(preprocessor, xgb_model)

# Step 4: Train, tune, log, evaluate, and save
with mlflow.start_run():
    # Hyperparameter tuning using GridSearchCV
    grid_search = GridSearchCV(model_pipeline, param_grid, cv=5, n_jobs=-1)
    grid_search.fit(Xtrain, ytrain)

    # Log all parameter combinations and their mean test scores
    results = grid_search.cv_results_
    for i in range(len(results['params'])):
        param_set = results['params'][i]
        mean_score = results['mean_test_score'][i]
        std_score = results['std_test_score'][i]

        # Log each combination as a separate nested MLflow run
        with mlflow.start_run(nested=True):
            mlflow.log_params(param_set)
            mlflow.log_metric("mean_test_score", mean_score)
            mlflow.log_metric("std_test_score", std_score)

    # Log best parameters in the main run
    mlflow.log_params(grid_search.best_params_)

    # Get the best model
    best_model = grid_search.best_estimator_

    # Evaluate model performance
    classification_threshold = 0.45

    y_pred_train_proba = best_model.predict_proba(Xtrain)[:, 1]
    y_pred_train = (y_pred_train_proba >= classification_threshold).astype(int)

    y_pred_test_proba = best_model.predict_proba(Xtest)[:, 1]
    y_pred_test = (y_pred_test_proba >= classification_threshold).astype(int)

    train_report = classification_report(ytrain, y_pred_train, output_dict=True)
    test_report = classification_report(ytest, y_pred_test, output_dict=True)

    # Log evaluation metrics to MLflow
    mlflow.log_metrics({
        "train_accuracy": train_report['accuracy'],
        "train_precision": train_report['1']['precision'],
        "train_recall": train_report['1']['recall'],
        "train_f1_score": train_report['1']['f1-score'],
        "test_accuracy": test_report['accuracy'],
        "test_precision": test_report['1']['precision'],
        "test_recall": test_report['1']['recall'],
        "test_f1_score": test_report['1']['f1-score']
    })
    print("Test set classification report:")
    print(classification_report(ytest, y_pred_test))

    # Step 5: Save the best model where the Streamlit app loads it from
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    # Log the model artifact to MLflow
    mlflow.log_artifact(str(MODEL_PATH), artifact_path="model")
    print(f"Best model saved to {MODEL_PATH.relative_to(PROJECT_DIR.parent)}")
