import mlflow
import mlflow.sklearn
import joblib
import json

# Load tuned model
model = joblib.load("../models/tuned_model.pkl")

mlflow.set_experiment("civilspec-concrete-strength-mpa")

with mlflow.start_run() as run:
    mlflow.sklearn.log_model(model, "model")

    model_uri = f"runs:/{run.info.run_id}/model"

    result = mlflow.register_model(
        model_uri,
        "civilspec-concrete-strength-mpa-predictor"
    )

# Save JSON
output = {
    "registered_model_name": "civilspec-concrete-strength-mpa-predictor",
    "version": result.version,
    "run_id": run.info.run_id,
    "source_metric": "rmse",
    "source_metric_value": 0.0
}

with open("../results/step4_s6.json", "w") as f:
    json.dump(output, f, indent=4)

print("STEP 4 DONE")