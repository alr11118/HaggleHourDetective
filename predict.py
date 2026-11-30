import joblib

import numpy as np
import pandas as pd

from preprocessing_functions import convert_to_string

# Load data
test = pd.read_csv("test.csv")

# Reccord project Ids
project_ids = test["project_id"].copy()

# Load model
model = joblib.load("neural_network_model.pkl")

# Remove bad columns
X = test.drop(
    columns=[
        "project_id", 
        "hours_spent", 
        "log_hours", 
        "hours_bucket"
    ],
    errors="ignore"
)

# Make predictions
pred_log = model.predict(X)

# Convert predictions to hours
predictions = np.expm1(np.maximum(pred_log, 0))
# Limit predtions at testing max
predictions = np.clip(predictions, 0, 140.7)

# Reccord predictions
output = pd.DataFrame({
    "project_id": project_ids, 
    "hours_spent": predictions
})
output.to_csv("predictions.csv", index=False)

# Print Resaukts
print("Predictions saved to predictions.csv")

print("\nFirst 20 preditions")
print(output.head(20))
print("\nNumber of predictions:", len(predictions))

print(output["hours_spent"].describe())

