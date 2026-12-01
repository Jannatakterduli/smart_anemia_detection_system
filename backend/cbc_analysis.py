
CBC_PARAMETERS = {
    "Hb": {
        "name": "Hemoglobin",
        "unit": "g/dL",
        "description": "Measures the amount of hemoglobin in the blood."
    },
    "RBC": {
        "name": "Red Blood Cell Count",
        "unit": "×10¹²/L",
        "description": "Measures the number of red blood cells."
    },
    "HCT": {
        "name": "Hematocrit",
        "unit": "%",
        "description": "Measures the proportion of blood volume occupied by red blood cells."
    },
    "MCV": {
        "name": "Mean Corpuscular Volume",
        "unit": "fL",
        "description": "Measures the average size of red blood cells."
    },
    "MCH": {
        "name": "Mean Corpuscular Hemoglobin",
        "unit": "pg",
        "description": "Measures the average amount of hemoglobin in each red blood cell."
    },
    "MCHC": {
        "name": "Mean Corpuscular Hemoglobin Concentration",
        "unit": "g/dL",
        "description": "Measures the average concentration of hemoglobin in red blood cells."
    },
    "RDW": {
        "name": "Red Cell Distribution Width",
        "unit": "%",
        "description": "Indicates variation in red blood cell size."
    },
    "WBC": {
        "name": "White Blood Cell Count",
        "unit": "×10⁹/L",
        "description": "Measures the number of white blood cells."
    },
    "Platelet": {
        "name": "Platelet Count",
        "unit": "×10⁹/L",
        "description": "Measures the number of platelets in the blood."
    }
}


def analyze_cbc(cleaned_data):
    """
    Organizes CBC values for display.
    This function does not diagnose conditions or assign
    clinical normal/abnormal ranges.
    """

    results = []

    for parameter, details in CBC_PARAMETERS.items():

        value = cleaned_data.get(parameter)

        if value is None:
            continue

        results.append({
            "parameter": details["name"],
            "code": parameter,
            "value": round(float(value), 2),
            "unit": details["unit"],
            "description": details["description"]
        })

    return results


def get_patient_summary(cleaned_data):
    """Returns basic patient information."""

    return {
        "age": cleaned_data["Age_years"],
        "gender": "Female" if cleaned_data["Gender"] == 0 else "Male"
    }
