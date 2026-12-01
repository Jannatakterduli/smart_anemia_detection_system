
from backend.preprocessing import (
    validate_cbc_input,
    prepare_cbc_input,
    get_model_features
)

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

print("\nTEST 1: Input validation")
print(validate_cbc_input(sample))

print("\nTEST 2: Prepare input")
cleaned = prepare_cbc_input(sample)
print(cleaned)

print("\nTEST 3: Features with Hb")
print(get_model_features(cleaned, True))

print("\nTEST 4: Features without Hb")
print(get_model_features(cleaned, False))

print("\nTEST 5: Negative Hb")
invalid = sample.copy()
invalid["Hb"] = -5
print(validate_cbc_input(invalid))

print("\nALL TESTS FINISHED")
