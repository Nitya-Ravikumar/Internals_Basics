import pandas as pd
import numpy as np
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

import mlflow
import mlflow.sklearn

# Load data
df = pd.read_csv("../data/training_data.csv")

X = df.drop("concrete_strength_mpa", axis=1)
y = df["concrete_strength_mpa"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

mlflow.set_experiment("civilspec-concrete-strength-mpa")

results = []

models = {
    "LinearRegression": LinearRegression(),
    "GradientBoosting": GradientBoostingRegressor(random_state=42)
}

best_rmse = float("inf")
best_model_name = None
best_model = None

for name, model in models.items():

    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))

        mlflow.log_params(model.get_params())
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.set_tag("team", "ml_engineering")

        results.append({
            "name": name,
            "mae": mae,
            "rmse": rmse
        })

        if rmse < best_rmse:
            best_rmse = rmse
            best_model_name = name
            best_model = model

# Save best model
import joblib
joblib.dump(best_model, "../models/best_model.pkl")

# Save JSON
output = {
    "experiment_name": "civilspec-concrete-strength-mpa",
    "models": results,
    "best_model": best_model_name,
    "best_metric_name": "rmse",
    "best_metric_value": best_rmse
}

os.makedirs("../results", exist_ok=True)

with open("../results/step1_s1.json", "w") as f:
    json.dump(output, f, indent=4)

print("STEP 1 DONE")
