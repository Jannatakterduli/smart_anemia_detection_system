
"""
WHO-based anemia classification.

The system is not intended for pregnant women.
Female adult thresholds below apply to non-pregnant women only.
"""

import math


def get_hb_thresholds(age_years, gender):
    """
    Return Hb thresholds for the supported age and gender group.

    Returns:
        dict: Normal, mild, and moderate Hb thresholds.
        None: If the age or gender is unsupported.
    """

    try:
        age = float(age_years)
        gender = str(gender).strip().lower()
    except (ValueError, TypeError):
        return None

    if not math.isfinite(age) or age < 0.5 or age > 65:
        return None

    if gender not in ("female", "male"):
        return None

    # Children: 6 months to under 2 years
    if 0.5 <= age < 2:
        return {
            "normal": 10.5,
            "mild": 9.5,
            "moderate": 7.0
        }

    # Children: 2 to under 5 years
    elif 2 <= age < 5:
        return {
            "normal": 11.0,
            "mild": 10.0,
            "moderate": 7.0
        }

    # Children: 5 to under 12 years
    elif 5 <= age < 12:
        return {
            "normal": 11.5,
            "mild": 11.0,
            "moderate": 8.0
        }

    # Adolescents: 12 to under 15 years
    elif 12 <= age < 15:
        return {
            "normal": 12.0,
            "mild": 11.0,
            "moderate": 8.0
        }

    # Adult women: 15 to 65 years
    # Non-pregnant women only
    elif gender == "female" and 15 <= age <= 65:
        return {
            "normal": 12.0,
            "mild": 11.0,
            "moderate": 8.0
        }

    # Adult men: 15 to 65 years
    elif gender == "male" and 15 <= age <= 65:
        return {
            "normal": 13.0,
            "mild": 11.0,
            "moderate": 8.0
        }

    return None


def classify_anemia(age_years, gender, hb):
    """
    Classify anemia using age-specific and gender-specific Hb thresholds.

    Returns a dictionary containing status, severity,
    Hb value, thresholds, and explanation.
    """

    try:
        hb = float(hb)
    except (ValueError, TypeError):
        return {
            "available": False,
            "reason": "Invalid hemoglobin value."
        }

    if not math.isfinite(hb) or hb < 0:
        return {
            "available": False,
            "reason": "Hemoglobin must be a valid non-negative number."
        }

    thresholds = get_hb_thresholds(age_years, gender)

    if thresholds is None:
        return {
            "available": False,
            "reason": (
                "WHO-based classification is unavailable for this "
                "age or gender group."
            )
        }

    if hb >= thresholds["normal"]:
        severity = "Normal"
        status = "No Anemia"

    elif hb >= thresholds["mild"]:
        severity = "Mild"
        status = "Anemia Detected"

    elif hb >= thresholds["moderate"]:
        severity = "Moderate"
        status = "Anemia Detected"

    else:
        severity = "Severe"
        status = "Anemia Detected"

    return {
        "available": True,
        "status": status,
        "severity": severity,
        "hb": hb,
        "thresholds": thresholds,
        "reason": None
    }
