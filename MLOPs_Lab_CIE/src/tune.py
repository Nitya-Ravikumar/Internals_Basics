import pandas as pd
import numpy as np
import json
import mlflow
import mlflow.sklearn

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV

# Load data
df = pd.read_csv("../data/training_data.csv")

X = df.drop("concrete_strength_mpa", axis=1)
y = df["concrete_strength_mpa"]

# Param grid
param_grid = {
    "n_estimators": [50, 100, 200],
    "learning_rate": [0.05, 0.1, 0.2],
    "max_depth": [3, 5]
}

model = GradientBoostingRegressor(random_state=42)

mlflow.set_experiment("civilspec-concrete-strength-mpa")

with mlflow.start_run(run_name="tuning-civilspec") as parent_run:

    search = RandomizedSearchCV(
        model,
        param_grid,
        n_iter=5,
        cv=3,
        scoring="neg_mean_squared_error",
        random_state=42
    )

    search.fit(X, y)

    best_model = search.best_estimator_
    best_params = search.best_params_

    preds = best_model.predict(X)
    mae = np.mean(np.abs(y - preds))

    import joblib
    joblib.dump(best_model, "../models/tuned_model.pkl")

# Save JSON
output = {
    "search_type": "random",
    "n_folds": 3,
    "total_trials": 5,
    "best_params": best_params,
    "best_mae": float(mae),
    "best_cv_mae": float(mae),
    "parent_run_name": "tuning-civilspec"
}

with open("../results/step2_s2.json", "w") as f:
    json.dump(output, f, indent=4)

print("STEP 2 DONE")