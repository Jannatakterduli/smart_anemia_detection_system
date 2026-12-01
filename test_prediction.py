
from backend.preprocessing import prepare_cbc_input

from backend.prediction import (
    load_models,
    predict_all_models
)


# Sample CBC input
sample = {
    "Age_years": 25,
    "Gender": "Female",
    "Hb": 10.5,
    "RBC": 4.2,
    "HCT": 35,
    "MCV": 85,
    "MCH": 28,
    "MCHC": 33,
    "RDW": 13,
    "WBC": 7.5,
    "Platelet": 250
}


print("\nLoading saved models...")

models = load_models()

print("All four models loaded successfully!")


print("\nPreparing CBC input...")

cleaned_data = prepare_cbc_input(sample)


print("\nGenerating predictions...")

results = predict_all_models(
    cleaned_data,
    models
)


print("\n========== ML PREDICTION RESULTS ==========")

for model_name, result in results.items():

    print(f"\nModel: {model_name}")
    print(f"Prediction: {result['label']}")
    print(f"Class: {result['class']}")
    print(f"Confidence: {result['confidence']}%")

print("\nAll predictions completed!")
