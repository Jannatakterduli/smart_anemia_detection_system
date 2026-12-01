
from backend.who_classification import classify_anemia
from backend.recommendations import get_recommendations

# Test with a 25-year-old female with Hb 10.5
who_result = classify_anemia(25, "Female", 10.5)

recommendations = get_recommendations(who_result)

print("\nCLASSIFICATION")
print(who_result)

print("\nRECOMMENDATIONS")
print(recommendations["level"])

for message in recommendations["messages"]:
    print("-", message)
