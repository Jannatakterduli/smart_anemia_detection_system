
from backend.preprocessing import prepare_cbc_input
from backend.cbc_analysis import analyze_cbc, get_patient_summary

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

cleaned_data = prepare_cbc_input(sample)

print("\nPATIENT SUMMARY")
print(get_patient_summary(cleaned_data))

print("\nCBC ANALYSIS")
results = analyze_cbc(cleaned_data)

for item in results:
    print(
        f"{item['parameter']} ({item['code']}): "
        f"{item['value']} {item['unit']}"
    )
    print(f"Description: {item['description']}\n")
