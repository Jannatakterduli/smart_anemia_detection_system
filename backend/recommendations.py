
def get_recommendations(who_result):
    """
    Generates general guidance based on the WHO-based
    anemia classification. This is not medical advice.
    """

    if not who_result or not who_result.get("available"):
        return {
            "level": "Information Unavailable",
            "messages": [
                "The system cannot classify this result using its current age and gender criteria.",
                "Please consult a qualified healthcare professional for interpretation."
            ]
        }

    severity = who_result.get("severity")

    recommendations = {
        "Normal": {
            "level": "General Health Guidance",
            "messages": [
                "Your hemoglobin level is within the system's expected range for the selected age and gender group.",
                "Maintain a balanced and nutritious diet.",
                "Consult a healthcare professional if you have symptoms or health concerns."
            ]
        },

        "Mild": {
            "level": "Medical Follow-up Recommended",
            "messages": [
                "Your hemoglobin result falls within the mild anemia category.",
                "Discuss your CBC report with a qualified healthcare professional.",
                "Further evaluation may be needed to understand the underlying cause.",
                "Do not start supplements or medication without professional advice."
            ]
        },

        "Moderate": {
            "level": "Medical Evaluation Recommended",
            "messages": [
                "Your hemoglobin result falls within the moderate anemia category.",
                "Arrange a medical evaluation with a qualified healthcare professional.",
                "Additional tests may be needed to identify the underlying cause.",
                "Avoid self-medication."
            ]
        },

        "Severe": {
            "level": "Prompt Medical Attention Recommended",
            "messages": [
                "Your hemoglobin result falls within the severe anemia category.",
                "Seek prompt medical evaluation from a qualified healthcare professional.",
                "Do not delay medical assessment or attempt self-treatment."
            ]
        }
    }

    return recommendations.get(
        severity,
        {
            "level": "Information Unavailable",
            "messages": [
                "No recommendations are available for this classification.",
                "Please consult a healthcare professional."
            ]
        }
    )
