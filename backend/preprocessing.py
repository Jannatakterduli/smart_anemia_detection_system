
import math


# Exact feature order from the model training notebook
FEATURES_WITH_HB = [
    "Age_years",
    "Gender",
    "Hb",
    "RBC",
    "HCT",
    "MCV",
    "MCH",
    "MCHC",
    "RDW",
    "WBC",
    "Platelet"
]

FEATURES_WITHOUT_HB = [
    "Age_years",
    "Gender",
    "RBC",
    "HCT",
    "MCV",
    "MCH",
    "MCHC",
    "RDW",
    "WBC",
    "Platelet"
]


# Basic input limits for validation, not clinical reference ranges
INPUT_LIMITS = {
    "Age_years": (0.5, 65),
    "Hb": (0, 30),
    "RBC": (0, 15),
    "HCT": (0, 100),
    "MCV": (0, 200),
    "MCH": (0, 100),
    "MCHC": (0, 50),
    "RDW": (0, 100),
    "WBC": (0, 200),
    "Platelet": (0, 2000)
}


def validate_cbc_input(data):
    """
    Validate CBC input dictionary.

    Expected keys:
    Age_years, Gender, Hb, RBC, HCT, MCV,
    MCH, MCHC, RDW, WBC, Platelet.

    Returns:
        (True, None) if valid
        (False, error_message) if invalid
    """

    required_fields = [
        "Age_years",
        "Gender",
        "Hb",
        "RBC",
        "HCT",
        "MCV",
        "MCH",
        "MCHC",
        "RDW",
        "WBC",
        "Platelet"
    ]

    if not isinstance(data, dict):
        return False, "Input must be provided as a dictionary."

    for field in required_fields:
        if field not in data:
            return False, f"Missing required field: {field}"

        if data[field] is None or str(data[field]).strip() == "":
            return False, f"{field} is required."

    gender = str(data["Gender"]).strip().lower()

    if gender not in ("female", "male"):
        return False, "Gender must be Female or Male."

    for field, (minimum, maximum) in INPUT_LIMITS.items():
        try:
            value = float(data[field])
        except (ValueError, TypeError):
            return False, f"{field} must be a valid number."

        if not math.isfinite(value):
            return False, f"{field} must be a finite number."

        if value < minimum or value > maximum:
            return False, (
                f"{field} must be between {minimum} and {maximum}."
            )

    return True, None


def prepare_cbc_input(data):
    """
    Validate and prepare CBC input.

    Returns:
        Dictionary containing cleaned values and encoded gender.
    """

    is_valid, error = validate_cbc_input(data)

    if not is_valid:
        raise ValueError(error)

    gender = str(data["Gender"]).strip().lower()

    cleaned_data = {
        "Age_years": float(data["Age_years"]),
        "Gender": 0 if gender == "female" else 1,
        "Hb": float(data["Hb"]),
        "RBC": float(data["RBC"]),
        "HCT": float(data["HCT"]),
        "MCV": float(data["MCV"]),
        "MCH": float(data["MCH"]),
        "MCHC": float(data["MCHC"]),
        "RDW": float(data["RDW"]),
        "WBC": float(data["WBC"]),
        "Platelet": float(data["Platelet"])
    }

    return cleaned_data


def get_model_features(cleaned_data, include_hb=True):
    """
    Arrange features in the exact order required by the model.

    include_hb=True:
        Returns 11 features.

    include_hb=False:
        Returns 10 features.
    """

    feature_names = (
        FEATURES_WITH_HB if include_hb else FEATURES_WITHOUT_HB
    )

    return {
        feature: cleaned_data[feature]
        for feature in feature_names
    }
