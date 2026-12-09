
import time

from backend.preprocessing import prepare_cbc_input
from backend.prediction import load_models, predict_all_models
from backend.explainability import (
    load_background,
    explain_all_models,
    waterfall_figure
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

models = load_models()
background = load_background()
print(f"Background rows: {len(background)}")

cleaned = prepare_cbc_input(sample)
ml_results = predict_all_models(cleaned, models)

start = time.time()
shap_results = explain_all_models(cleaned, models, ml_results, background)
print(f"SHAP time: {time.time() - start:.1f} s")

for name, info in shap_results.items():
    print(f"\n===== {name} =====")
    print(f"Prediction: {ml_results[name]['label']} "
          f"({ml_results[name]['confidence']}%)")
    print(f"Explaining P({info['class_label']}): "
          f"average {info['base_value']:.3f} -> patient {info['probability']:.3f}")

    # SHAP values must add up to the model's own probability
    proba = models[name].predict_proba(
        __import__("pandas").DataFrame(
            [{f: cleaned[f] for f in info["explanation"].feature_names}]
        )
    )[0]
    idx = list(models[name].classes_).index(info["explained_class"])
    assert abs(proba[idx] - info["probability"]) < 1e-6, "SHAP values do not add up"

    for line in info["words"]:
        print("-", line)

    fig = waterfall_figure(info["explanation"], name)
    fig.savefig(f"shap_{name}.png", dpi=100, bbox_inches="tight")

print("\nAll SHAP explanations completed!")
