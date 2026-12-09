import streamlit as st
import pandas as pd

from backend.preprocessing import prepare_cbc_input
from backend.who_classification import classify_anemia
from backend.prediction import load_models, predict_all_models
from backend.cbc_analysis import analyze_cbc
from backend.recommendations import get_recommendations
from backend.explainability import (
    load_background,
    explain_all_models,
    waterfall_figure
)
import matplotlib.pyplot as plt


# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Smart Anemia Detection",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# -----------------------------------------
# CUSTOM CSS
# -----------------------------------------

st.markdown("""
<style>
   
    section[data-testid="stSidebar"] {
        display: none;
    }

    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        background-color: #F0F8F6;
        padding: 30px;
        border-radius: 16px;
        margin-bottom: 25px;
        border: 1px solid #DCECE8;
    }

    .hero-title {
        color: #126B63;
        font-size: 32px;
        font-weight: 700;
    }

    .hero-description {
        color: #526663;
        font-size: 16px;
    }

    .disclaimer {
        background-color: #FFF8E8;
        border-left: 4px solid #E4A72C;
        padding: 14px;
        border-radius: 6px;
        color: #594A2C;
        margin-top: 15px;
        margin-bottom: 25px;
    }

    div.stButton > button[kind="primary"] {
        background-color: #167D75;
        color: white;
        border-radius: 8px;
        border: none;
        min-height: 45px;
        font-weight: 600;
    }

    div.stButton > button[kind="primary"]:hover {
        background-color: #11665F;
        color: white;
    }

    
    div[data-testid="InputInstructions"] {
        display: none !important;
    }

    [data-testid="stMetric"] {
        background-color: #F4F8F7;
        padding: 15px;
        border-radius: 10px;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------
# LOAD MODELS
# -----------------------------------------

@st.cache_resource
def get_models():
    return load_models()


@st.cache_resource
def get_shap_background():
    return load_background()


# -----------------------------------------
# WEBSITE HEADER
# -----------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-title">Smart Anemia Detection System</div>
    <p class="hero-description">
        An automated analysis system using Complete Blood Count (CBC)
        parameters and machine learning models.
    </p>
</div>
""", unsafe_allow_html=True)


# -----------------------------------------
# CBC INPUT FORM
# -----------------------------------------

st.header("Patient Information")

st.write("Enter the patient's information and CBC report values.")

with st.form("cbc_form"):

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
    "Age (years)",
    min_value=0.0,
    max_value=65.0,
    value=None,
    step=1.0,
    placeholder="Enter age",
)

    with col2:
        gender = st.selectbox(
    "Gender",
    ["Female", "Male"],
    index=None,
    placeholder="Enter Gender",
)

    st.subheader("CBC Parameters")

    col1, col2, col3 = st.columns(3)

    with col1:
        hb = st.number_input(
            "Hemoglobin (g/dL)",
            min_value=0.0,
            max_value=30.0,
            value=None,
            placeholder="Enter value",
        )

        rbc = st.number_input(
            "RBC (×10¹²/L)",
            min_value=0.0,
            max_value=15.0,
            value=None,
            placeholder="Enter value",
        )

        hct = st.number_input(
            "HCT (%)",
            min_value=0.0,
            max_value=100.0,
            value=None,
            placeholder="Enter value",
        )

    with col2:
        mcv = st.number_input(
            "MCV (fL)",
            min_value=0.0,
            max_value=200.0,
            value=None,
            placeholder="Enter value",
        )

        mch = st.number_input(
            "MCH (pg)",
            min_value=0.0,
            max_value=100.0,
            value=None,
            placeholder="Enter value",
        )

        mchc = st.number_input(
            "MCHC (g/dL)",
            min_value=0.0,
            max_value=50.0,
            value=None,
            placeholder="Enter value",
        )

    with col3:
        rdw = st.number_input(
            "RDW (%)",
            min_value=0.0,
            max_value=100.0,
            value=None,
            placeholder="Enter value",
        )

        wbc = st.number_input(
            "WBC (×10⁹/L)",
            min_value=0.0,
            max_value=200.0,
            value=None,
            placeholder="Enter value",
        )

        platelet = st.number_input(
            "Platelet (×10⁹/L)",
            min_value=0.0,
            max_value=2000.0,
            value=None,
            placeholder="Enter value",
            
        )

    submitted = st.form_submit_button(
        "Analyze CBC Report",
        type="primary",
        use_container_width=True
    )


# -----------------------------------------
# PREGNANCY DISCLAIMER
# -----------------------------------------

st.markdown("""
<div class="disclaimer">
    <strong>Important Notice:</strong><br>
    This system is not intended for pregnant women.
    Its classification thresholds and predictions have not been
    validated for pregnancy. Pregnant individuals should consult
    a qualified healthcare professional.
</div>
""", unsafe_allow_html=True)


# -----------------------------------------
# PROCESS SUBMITTED DATA
# -----------------------------------------

if submitted:

    patient_data = {
        "Age_years": age,
        "Gender": gender,
        "Hb": hb,
        "RBC": rbc,
        "HCT": hct,
        "MCV": mcv,
        "MCH": mch,
        "MCHC": mchc,
        "RDW": rdw,
        "WBC": wbc,
        "Platelet": platelet
    }

    try:
        # Validate and prepare input
        cleaned_data = prepare_cbc_input(patient_data)

        # WHO-based classification
        who_result = classify_anemia(
            age,
            gender,
            hb
        )

        # CBC parameter analysis
        cbc_results = analyze_cbc(cleaned_data)

        # Recommendations
        recommendations = get_recommendations(who_result)

        # Load saved ML models
        with st.spinner("Loading machine learning models..."):
            models = get_models()

        # Generate ML predictions
        with st.spinner("Analyzing CBC data..."):
            ml_results = predict_all_models(
                cleaned_data,
                models
            )

        # ---------------------------------
        # RESULTS
        # ---------------------------------

        st.divider()
        st.header("Analysis Results")

        # WHO result
        st.subheader("1. WHO-Based Classification")

        if who_result["available"]:

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Anemia Status",
                    who_result["status"]
                )

            with col2:
                st.metric(
                    "Severity",
                    who_result["severity"]
                )

            st.caption(
                "Classification based on the system's implemented "
                "age- and gender-specific hemoglobin thresholds."
            )

        else:
            st.warning(who_result["reason"])

        # Machine learning results
        st.subheader("2. Machine Learning Predictions")

        prediction_rows = []

        # Models that should not be shown in the results table
        HIDDEN_MODELS = {"severity_with_hb"}

        for model_name, result in ml_results.items():

            # Normalize the key so "Severity With Hb", "severity-with-hb",
            # etc. are all matched
            normalized_name = (
                model_name.strip().lower()
                .replace(" ", "_")
                .replace("-", "_")
            )

            if normalized_name in HIDDEN_MODELS:
                continue

            prediction_rows.append({
                "Model": model_name.replace("_", " ").title(),
                "Prediction": result["label"]
            })

        prediction_df = pd.DataFrame(prediction_rows)

        st.dataframe(
            prediction_df,
            use_container_width=True,
            hide_index=True
        )


        # SHAP explanations
        st.subheader("3. Why Did the Models Predict This? (SHAP)")

        st.caption(
            "Each bar shows how much one value pushed the model's "
            "probability up (red) or down (blue) compared with an "
            "average patient. This explains the model's reasoning, "
            "not the medical cause."
        )

        shown_models = [
            name for name in ml_results
            if name not in HIDDEN_MODELS
        ]

        try:
            with st.spinner("Calculating SHAP explanations..."):
                shap_results = explain_all_models(
                    cleaned_data,
                    models,
                    ml_results,
                    get_shap_background(),
                    model_names=shown_models
                )

            tabs = st.tabs([
                name.replace("_", " ").title()
                for name in shap_results
            ])

            for tab, (model_name, info) in zip(tabs, shap_results.items()):
                with tab:
                    st.write(
                        f"Explaining the probability of "
                        f"**{info['class_label']}**: "
                        f"average patient {info['base_value'] * 100:.1f}% "
                        f"→ this patient {info['probability'] * 100:.1f}%."
                    )

                    fig = waterfall_figure(
                        info["explanation"],
                        f"{model_name.replace('_', ' ').title()} — "
                        f"{info['class_label']}"
                    )
                    st.pyplot(fig)
                    plt.close(fig)

                    for line in info["words"]:
                        st.write("•", line)

        except FileNotFoundError as error:
            st.info(f"SHAP explanations are unavailable: {error}")

        except Exception as error:
            st.warning(f"SHAP explanations could not be calculated: {error}")

        # CBC analysis
        st.subheader("4. CBC Parameter Analysis")

        cbc_df = pd.DataFrame(cbc_results)

        st.dataframe(
            cbc_df,
            use_container_width=True,
            hide_index=True
        )

        # Recommendations
        st.subheader("5. General Recommendations")

        st.info(recommendations["level"])

        for message in recommendations["messages"]:
            st.write("•", message)

        # Final notice
        st.divider()

        st.caption(
            "This system is an academic decision-support prototype. "
            "It does not provide a medical diagnosis. Results should "
            "be interpreted by a qualified healthcare professional."
        )

    except ValueError as error:
        st.error(f"Input error: {error}")

    except FileNotFoundError as error:
        st.error(f"Required model file is missing: {error}")

    except Exception as error:
        st.error(f"An unexpected error occurred: {error}")
        st.exception(error)


# -----------------------------------------
# FOOTER
# -----------------------------------------

st.divider()

st.markdown(
    "<center>Smart Anemia Detection System</center>",
    unsafe_allow_html=True
)