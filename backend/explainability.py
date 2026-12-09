from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no GUI backend on a web server
import matplotlib.pyplot as plt
import pandas as pd
import shap

from backend.preprocessing import FEATURES_WITH_HB
from backend.prediction import MODEL_FEATURES
from backend.cbc_analysis import CBC_PARAMETERS


BACKGROUND_FILE = "shap_background.csv"

# Which class each model's explanation is about.
# None = explain the class the model actually predicted.
# 1 for the anemia models = "what pushed towards ANEMIA",
# the same as in the notebook.
TARGET_CLASS = {
    "anemia_with_hb": 1,
    "anemia_without_hb": 1,
    "severity_with_hb": None,
    "severity_without_hb": None,
}


def load_background(models_dir=None):
    """
    Load the background sample saved from the notebook
    (models/shap_background.csv).
    """

    if models_dir is None:
        models_dir = Path(__file__).resolve().parent.parent / "models"
    else:
        models_dir = Path(models_dir)

    path = models_dir / BACKGROUND_FILE

    if not path.exists():
        raise FileNotFoundError(
            f"SHAP background file not found: {path}. "
            "Run the 'save SHAP background' cell in the notebook "
            "and copy the file into the models folder."
        )

    background = pd.read_csv(path)

    missing = [f for f in FEATURES_WITH_HB if f not in background.columns]
    if missing:
        raise ValueError(
            f"SHAP background file is missing columns: {missing}"
        )

    return background[FEATURES_WITH_HB]


def _display_value(feature, value):
    """Readable value for the chart and text, e.g. 'Female', '10.5 g/dL'."""

    if feature == "Gender":
        return "Male" if int(value) == 1 else "Female"

    if feature == "Age_years":
        return f"{value:g} years"

    unit = CBC_PARAMETERS.get(feature, {}).get("unit", "")
    return f"{value:g} {unit}".strip()


def explain_prediction(model, cleaned_data, feature_names, background,
                       target_class, max_evals=500):
    """
    SHAP explanation for ONE patient and ONE class.

    Returns a shap.Explanation for that patient (one row).
    """

    patient = pd.DataFrame(
        [{f: cleaned_data[f] for f in feature_names}],
        columns=feature_names
    )

    class_index = list(model.classes_).index(target_class)

    def predict_class_proba(data):
        data = pd.DataFrame(data, columns=feature_names)
        return model.predict_proba(data)[:, class_index]

    explainer = shap.Explainer(
        predict_class_proba,
        background[feature_names],
        algorithm="permutation",
        feature_names=feature_names,
        seed=42,  # same patient -> same explanation every time
    )

    explanation = explainer(patient, max_evals=max_evals)[0]

    # Show "Female" instead of 0 and add units on the chart
    explanation.display_data = [
        _display_value(f, v) for f, v in zip(feature_names, explanation.data)
    ]

    return explanation


def contributions_table(explanation, top=None):
    """List of feature contributions, largest effect first."""

    rows = []

    for name, value, shown, shap_value in zip(
        explanation.feature_names,
        explanation.data,
        explanation.display_data,
        explanation.values,
    ):
        rows.append({
            "feature": name,
            "value": float(value),
            "display_value": shown,
            "shap": float(shap_value),
        })

    rows.sort(key=lambda r: abs(r["shap"]), reverse=True)

    return rows[:top] if top else rows


def explain_in_words(explanation, class_label, top=4):
    """
    Plain-language sentences, like explain_in_words() in the notebook.
    """

    lines = []

    for row in contributions_table(explanation, top=top):
        points = row["shap"] * 100

        if abs(points) < 0.5:
            continue

        direction = "raised" if points > 0 else "lowered"
        name = CBC_PARAMETERS.get(row["feature"], {}).get(
            "name", {"Age_years": "Age"}.get(row["feature"], row["feature"])
        )

        lines.append(
            f"{name} ({row['display_value']}) {direction} the probability "
            f"of '{class_label}' by {abs(points):.1f} percentage points."
        )

    if not lines:
        lines.append(
            "No single value moved this prediction much; "
            "it is close to the model's average output."
        )

    return lines


def waterfall_figure(explanation, title, max_display=12):
    """Matplotlib waterfall chart, ready for st.pyplot()."""

    shap.plots.waterfall(explanation, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 0.45 * min(len(explanation.values), max_display) + 1.8)
    plt.title(title, fontsize=11)
    plt.tight_layout()
    return fig


def explain_all_models(cleaned_data, models, ml_results, background,
                       model_names=None, max_evals=500):
    """
    Explain each model's prediction for this patient.

    ml_results is the output of predict_all_models(), used to know
    which class each severity model predicted and its label.

    Returns {model_name: {...}} with the explanation, words and
    the class that was explained.
    """

    if model_names is None:
        model_names = list(ml_results.keys())

    output = {}

    for name in model_names:
        model = models[name]
        features = MODEL_FEATURES[name]

        target = TARGET_CLASS.get(name)
        if target is None:
            target = ml_results[name]["class"]

        if name.startswith("anemia"):
            class_label = "Anemia"
        else:
            class_label = ml_results[name]["label"]

        explanation = explain_prediction(
            model, cleaned_data, features, background, target,
            max_evals=max_evals,
        )

        output[name] = {
            "explanation": explanation,
            "explained_class": target,
            "class_label": class_label,
            "base_value": float(explanation.base_values),
            "probability": float(
                explanation.base_values + explanation.values.sum()
            ),
            "words": explain_in_words(explanation, class_label),
            "contributions": contributions_table(explanation),
        }

    return output
