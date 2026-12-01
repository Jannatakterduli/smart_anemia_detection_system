
import joblib
import pandas as pd

from pathlib import Path

from backend.preprocessing import (
    FEATURES_WITH_HB,
    FEATURES_WITHOUT_HB
)


# Model class labels
ANEMIA_LABELS = {
    0: "No Anemia",
    1: "Anemia Detected"
}

SEVERITY_LABELS = {
    0: "Normal",
    1: "Mild",
    2: "Moderate",
    3: "Severe"
}


# Actual model filenames
MODEL_FILES = {
    "anemia_with_hb": "anemia_model_with_hb.joblib",
    "anemia_without_hb": "anemia_model_without_hb.joblib",
    "severity_with_hb": "severity_model_with_hb.joblib",
    "severity_without_hb": "severity_model_without_hb.joblib"
}


def load_models(models_dir=None):
    """
    Load all four saved ML pipelines.

    The pipelines already contain their preprocessing steps.
    Do not apply another scaler or imputer.
    """

    if models_dir is None:
        models_dir = (
            Path(__file__).resolve().parent.parent / "models"
        )
    else:
        models_dir = Path(models_dir)

    models = {}

    for model_name, filename in MODEL_FILES.items():

        model_path = models_dir / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        models[model_name] = joblib.load(model_path)

    return models


def predict_one(model, features, feature_names, label_map):
    """
    Generate one prediction using a saved ML pipeline.
    """

    # Keep the exact feature order
    input_df = pd.DataFrame(
        [features],
        columns=feature_names
    )

    prediction = int(model.predict(input_df)[0])

    result = {
        "class": prediction,
        "label": label_map.get(
            prediction,
            "Unknown"
        ),
        "confidence": None
    }

    # Calculate predicted-class probability when available
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_df)[0]

        class_index = list(model.classes_).index(prediction)

        result["confidence"] = round(
            float(probabilities[class_index]) * 100,
            2
        )

    return result


def predict_all_models(cleaned_data, models):
    """
    Generate anemia and severity predictions
    using all four saved models.

    cleaned_data must be prepared using preprocessing.py.
    """

    # Prepare input features
    features_with_hb = {
        name: cleaned_data[name]
        for name in FEATURES_WITH_HB
    }

    features_without_hb = {
        name: cleaned_data[name]
        for name in FEATURES_WITHOUT_HB
    }

    # Anemia predictions
    anemia_with_hb = predict_one(
        models["anemia_with_hb"],
        features_with_hb,
        FEATURES_WITH_HB,
        ANEMIA_LABELS
    )

    anemia_without_hb = predict_one(
        models["anemia_without_hb"],
        features_without_hb,
        FEATURES_WITHOUT_HB,
        ANEMIA_LABELS
    )

    # Severity predictions
    severity_with_hb = predict_one(
        models["severity_with_hb"],
        features_with_hb,
        FEATURES_WITH_HB,
        SEVERITY_LABELS
    )

    severity_without_hb = predict_one(
        models["severity_without_hb"],
        features_without_hb,
        FEATURES_WITHOUT_HB,
        SEVERITY_LABELS
    )

    return {
        "anemia_with_hb": anemia_with_hb,
        "anemia_without_hb": anemia_without_hb,
        "severity_with_hb": severity_with_hb,
        "severity_without_hb": severity_without_hb
    }
